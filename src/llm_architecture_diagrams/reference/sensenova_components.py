"""SenseNova fixed-count Loop scheduling and source-specific MHC stream routing.

The shared physical layers are invoked sequentially (no reset/message policy).
Every virtual invocation has its own KV or convolution/recurrent state slot.
This file does not implement the complete SenseNova text or multimodal model.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

from .blocks import LoopInvocation, LoopTransformer, loop_plan, loop_execution_plan
from .state import StateSlot


def sensenova_loop_plan(config):
    loop = config.get("loop_settings")
    if not isinstance(loop, dict):
        raise ValueError("Explicit fixed-count loop_settings required")
    text = config["text_config"]
    depth = text["num_hidden_layers"]
    start, end, count = (loop.get(k) for k in ("start", "end", "eval_count"))
    if any(type(n) is not int for n in (depth, start, end, count)) or not (0 <= start < end <= depth and count >= 1):
        raise ValueError("Invalid Loop interval or eval_count")
    if loop.get("counts") != [count]:
        raise ValueError("Only fixed-count checkpoints are supported")
    kinds = text["layer_types"]
    if len(kinds) != depth or not set(kinds) <= {"full_attention", "linear_attention"} or "full_attention" not in kinds:
        raise ValueError("Invalid physical layer schedule")
    mhc = config.get("mhc")
    if mhc is not None:
        _validate_mhc(mhc)
        a, b = mhc.get("start"), mhc.get("end")
        if any(type(n) is not int for n in (a, b)) or not 0 <= a < b <= depth:
            raise ValueError("Invalid MHC interval")
        if not any(l <= a < b <= r for l, r in zip((0, start, end), (start, end, depth))):
            raise ValueError("MHC cannot cross a loop phase boundary")
    # Generic loop_plan carries Inkling's physical-first slot numbering. The
    # SenseNova source explicitly enumerates the *execution* index for cache
    # remapping; coda slots follow the second pass, not the first pass.
    return tuple(LoopInvocation(step.layer, i, step.phase, step.pass_index)
                 for i, step in enumerate(loop_plan(depth, start, end, count)))


def sensenova_execution_plan(config, *, phase="decode", dtype="bfloat16"):
    invocations = sensenova_loop_plan(config)
    text = config["text_config"]
    slots = []
    if phase != "train":
        for step in invocations:
            actor = f"execution.{step.state_slot}"
            if text["layer_types"][step.layer] == "full_attention":
                shape = ("B", text["num_key_value_heads"], "S", text["head_dim"])
                slots.extend(StateSlot(f"{actor}.{part}", actor, shape, dtype, external=phase == "decode")
                             for part in ("key", "value"))
            else:
                hk, hv = text["linear_num_key_heads"], text["linear_num_value_heads"]
                kd, vd, k = text["linear_key_head_dim"], text["linear_value_head_dim"], text["linear_conv_kernel_dim"]
                slots.append(StateSlot(f"{actor}.conv", actor, ("B", 2 * hk * kd + hv * vd, k), dtype, external=phase == "decode"))
                slots.append(StateSlot(f"{actor}.recurrence", actor, ("B", hv, kd, vd), "float32", external=phase == "decode"))
    return loop_execution_plan(invocations, phase=phase, slots=slots)


def _validate_mhc(settings):
    streams, iterations = settings.get("streams"), settings.get("iterations")
    if any(type(n) is not int for n in (streams, iterations)) or streams not in (2, 4) or iterations < 1:
        raise ValueError("Invalid stream count or iterations")
    if type(settings.get("fixed_identity")) is not bool:
        raise ValueError("fixed_identity must be boolean")
    scale = settings.get("pre_scale", 1.0)
    if not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid pre_scale")
    if set(settings) - {"start", "end", "streams", "iterations", "fixed_identity", "pre_scale"}:
        raise ValueError("Unknown MHC configuration field")


def log_sinkhorn(logits, iterations):
    """SenseNova normalizes rows then columns in log-space, always FP32."""
    log_weights = logits.float()
    for _ in range(iterations):
        log_weights = log_weights - torch.logsumexp(log_weights, dim=-1, keepdim=True)
        log_weights = log_weights - torch.logsumexp(log_weights, dim=-2, keepdim=True)
    return log_weights.exp()


class SenseNovaMHCRouter(nn.Module):
    """FP32 flattened stream RMS and biased routing; native-dtype matmul.

    This is intentionally not DeepSeek's HCMixer: learned bias follows RMS,
    there is no learned scalar gate multiplier or epsilon in its probabilities,
    and Sinkhorn/stream contraction have different arithmetic conventions.
    """

    def __init__(self, hidden_size, settings, *, device=None):
        super().__init__()
        _validate_mhc(settings)
        self.streams, self.iterations = settings["streams"], settings["iterations"]
        self.fixed_identity, self.pre_scale = settings["fixed_identity"], settings.get("pre_scale", 1.)
        s = self.streams
        width = 2 * s if self.fixed_identity else 2 * s + s * s
        self.weight = nn.Parameter(torch.zeros(width, s * hidden_size, dtype=torch.float32, device=device))
        self.bias = nn.Parameter(torch.zeros(width, dtype=torch.float32, device=device))
        if self.fixed_identity:
            self.register_buffer("identity", torch.eye(s, device=device, dtype=torch.float32), persistent=False)
        with torch.no_grad():
            initial = {2: (.25, .75), 4: (.0625, .1875, .25, .5)}[s]
            self.bias[:s].copy_(torch.logit(torch.tensor(initial, device=device, dtype=torch.float32)))
            if not self.fixed_identity:
                diagonal = math.log((1 - (s - 1) / 16) * 16)
                self.bias[2 * s:].copy_((torch.eye(s, device=device, dtype=torch.float32) * diagonal).flatten())

    def _apply(self, fn, recurse=True):
        # Preserve original FP32 values under model-wide BF16 casts (as source).
        def keep_fp32(tensor):
            result = fn(tensor)
            if tensor.is_floating_point() and result.dtype != torch.float32:
                if tensor.device.type == "meta" and result.device.type != "meta":
                    return torch.empty_like(result, dtype=torch.float32)
                return tensor.to(device=result.device, dtype=torch.float32)
            return result
        return super()._apply(keep_fp32, recurse=recurse)

    def forward(self, residual):
        # CPU/CUDA autocast must not reduce either routing logits or merge
        # arithmetic. Static device contexts also permit a genuine FX trace.
        with torch.autocast("cpu", enabled=False), torch.autocast("cuda", enabled=False):
            flat = residual.flatten(-2).float()
            normalized = flat * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-6)
            logits = F.linear(normalized, self.weight, self.bias)
            s = self.streams
            pre = logits[..., :s].sigmoid()
            post = 2 * logits[..., s:2 * s].sigmoid()
            if self.fixed_identity:
                mix = self.identity + torch.zeros_like(pre[..., :1].unsqueeze(-1))
            else:
                mix = log_sinkhorn(logits[..., 2 * s:].unflatten(-1, (s, s)), self.iterations)
            branch = (pre.to(residual.dtype).unsqueeze(-2) @ residual).squeeze(-2) * self.pre_scale
        return branch, post, mix

    @staticmethod
    def merge(residual, branch, post, mix):
        with torch.autocast("cpu", enabled=False), torch.autocast("cuda", enabled=False):
            return mix.to(residual.dtype) @ residual + post.to(branch.dtype).unsqueeze(-1) * branch.unsqueeze(-2)


def enter_streams(hidden, physical, settings):
    if physical == settings["start"]:
        return hidden.unsqueeze(-2).expand(*hidden.shape[:-1], settings["streams"], hidden.shape[-1]).contiguous()
    return hidden.unflatten(-1, (settings["streams"], -1))


def leave_streams(residual, physical, settings):
    return residual.mean(-2) if physical == settings["end"] - 1 else residual.flatten(-2)


class SenseNovaMHCSublayer(nn.Module):
    """Source order: route -> chosen norm+branch -> merge streams."""
    def __init__(self, router, branch):
        super().__init__()
        self.router, self.branch = router, branch

    def forward(self, residual):
        x, post, mix = self.router(residual)
        return self.router.merge(residual, self.branch(x), post, mix)


class SenseNovaVisitLoop(LoopTransformer):
    """Generic injected-branch schedule with concrete SenseNova visit IDs."""
    def __init__(self, layers, config):
        loop = config["loop_settings"]
        a, b = loop["start"], loop["end"]
        super().__init__(layers[:a], layers[a:b], layers[b:], loop["eval_count"])
        self.plan = sensenova_loop_plan(config)


class _FixtureBranch(nn.Module):
    """Reduced synthetic stateful branch solely to illustrate loop scheduling."""
    def __init__(self, hidden):
        super().__init__()
        self.projection = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x, state):
        updated = self.projection(x) + state
        return x + updated, updated


def mhc_example():
    settings = {"streams": 2, "iterations": 20, "fixed_identity": False, "pre_scale": 1.}
    # Inject only the branch projection; routing/merge are actual standard MHC.
    router = SenseNovaMHCRouter(8, settings)
    module = SenseNovaMHCSublayer(router, nn.Linear(8, 8, bias=False))
    return module, (torch.randn(1, 3, 2, 8),)


def _fixture_config():
    return {"text_config": {"num_hidden_layers": 4, "layer_types": ["full_attention", "linear_attention", "full_attention", "linear_attention"]},
            "loop_settings": {"start": 1, "end": 3, "eval_count": 2, "counts": [2]}}


class _ScheduleExample(nn.Module):
    def __init__(self, loop):
        super().__init__()
        self.loop = loop

    def forward(self, hidden, states):
        return self.loop(hidden, states)


def loop_example():
    loop = SenseNovaVisitLoop([_FixtureBranch(8) for _ in range(4)], _fixture_config())
    x = torch.randn(1, 2, 8)
    return _ScheduleExample(loop), (x, tuple(torch.zeros_like(x) for _ in loop.plan))
