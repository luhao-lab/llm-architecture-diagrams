"""Reduced source-parity fixtures for full recurrent mixers.

Oracle classes/functions are compiled, unchanged apart from external dispatch
decorators, from the model's hash-verified local upstream snapshot. No
standard-reference function participates in their arithmetic. A small cache
fixture implements the source Cache interface for contiguous, unpadded state
continuation; production cache storage/rollback are not exercised.
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from . import recurrent
from .validation import read_model


QWEN_CLASSES = {
    "qwen3_8_max": "Qwen3_5Moe",
    "qwen3_5_397b": "Qwen3_5Moe",
    "qwen3_6_35b": "Qwen3_5Moe",
    "qwen3_8_27b": "Qwen3_5",
    "qwen3_8_flash_next": "Qwen4ExpText",
    "qwen4_35b_a3b": "Qwen4MoeText",
}
GLM_MODELS = ("glm_5_3_flash",)
MAMBA_MODELS = ("nemotron_3_5_lightning", "nemotron_3_ultra", "nemotron_3_nano", "nemotron_3_5_super_vl")
OLMICRO_MODELS = ("olmicro_2_7b",)
COMMON = {"causal_conv1d_fn", "causal_conv1d_update", "causal_conv1d_forward", "apply_mask_to_padding_states"}


class _Cache:
    """Logical source-call adapter (no speculative rollback or packed inputs)."""

    def __init__(self):
        self.conv, self.state = None, None

    def get_conv_state(self, *args, **kwargs):
        return self.conv

    def update_conv_state(self, samples, *args, conv_kernel_size, **kwargs):
        if self.conv is None:
            history = F.pad(samples, (max(0, conv_kernel_size - samples.shape[-1]), 0))
        else:
            history = torch.cat((self.conv, samples), dim=-1)
        self.conv = history[..., -conv_kernel_size:].clone()
        return history

    def increase_count(self, *args, **kwargs):
        pass

    def is_recording_past(self, *args, **kwargs):
        return False

    def get_recurrent_state(self, *args, **kwargs):
        return self.state

    def get_recurrent_states_to_keep(self, *args, **kwargs):
        return 0

    def update_recurrent_state(self, state, *args, **kwargs):
        self.state = state


class _OlmicroCache:
    """Original source uses three distinct convolution state lists."""
    def __init__(self):
        self.conv_states_q, self.conv_states_k, self.conv_states_v = [None], [None], [None]
        self.recurrent_states = [None]

    def has_previous_state(self):
        return self.conv_states_q[0] is not None

    @property
    def conv(self):
        return self.conv_states_q[0], self.conv_states_k[0], self.conv_states_v[0]

    @property
    def state(self):
        return self.recurrent_states[0]


def load_oracle(model):
    record, cfg, source = read_model(model)
    names = set(COMMON)
    cfg = dict(cfg.get("text_config", cfg.get("llm_config", cfg)))
    if model in QWEN_CLASSES:
        prefix = QWEN_CLASSES[model]
        owner = prefix + "GatedDeltaNet"
        names |= {owner, prefix + "RMSNormGated", "l2norm", "torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"}
    elif model in GLM_MODELS:
        owner = "Glm5NextTextLinearAttention"
        names |= {owner, "Glm5NextTextForgetGate", "Glm5NextTextRMSNormGated", "l2norm",
                  "chunk_kimi_delta_attention", "recurrent_kimi_delta_attention"}
    elif model in MAMBA_MODELS:
        owner = "NemotronHMamba2Mixer"
        names |= {owner, "NemotronHRMSNormGated", "pad_tensor_by_size", "reshape_into_chunks", "segment_sum",
                  "mamba2_selective_state_update", "mamba2_chunk_scan", "mamba2_scan_forward",
                  "mamba2_split_conv1d_scan_combined"}
    elif model in OLMICRO_MODELS:
        owner = "OlmicroGatedDeltaNet"
        names = {owner, "OlmicroRMSNormGated", "OlmicroShortConvolution", "apply_mask_to_padding_states",
                 "l2norm", "torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"}
    else:
        raise ValueError(f"No mixer oracle defined for {model}")

    nodes = [node for node in ast.parse(source.read_text()).body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
             and node.name in names]
    if {node.name for node in nodes} != names:
        raise ValueError(f"Pinned source omits {names - {node.name for node in nodes}}")
    for node in nodes:
        for subnode in ast.walk(node):
            if isinstance(subnode, (ast.FunctionDef, ast.ClassDef)):
                subnode.decorator_list = []
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    tree = ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[]))
    ns = {"torch": torch, "nn": nn, "F": F, "ACT2FN": {"silu": F.silu, "swish": F.silu, "sigmoid": torch.sigmoid},
          "math": math, "is_torchdynamo_exporting": lambda: False, "logger": SimpleNamespace(warning_once=lambda *args: None),
          "ShortConvolution": None, "FusedRMSNormGated": None, "chunk_gated_delta_rule": None,
          "fused_recurrent_gated_delta_rule": None, "is_fast_path_available": False}
    exec(compile(tree, str(source), "exec"), ns)
    return ns[owner], cfg, record


def reduced_fixture(model, dtype):
    source_class, cfg, record = load_oracle(model)
    # Keep family-specific gates and projection/state topology, shrink only geometry.
    if model in QWEN_CLASSES:
        cfg.update(hidden_size=10, linear_num_key_heads=2, linear_num_value_heads=4,
                   linear_key_head_dim=3, linear_value_head_dim=5, linear_conv_kernel_dim=4,
                   hidden_act="silu", rms_norm_eps=cfg.get("rms_norm_eps", 1e-6), layer_types=["linear_attention"])
        cfg.setdefault("output_gate_type", None)
        standard = recurrent.build_gdn(cfg, dtype=dtype)
        original = source_class(SimpleNamespace(**cfg), 0).to(dtype=dtype)
    elif model in GLM_MODELS:
        lower = cfg["linear_attn_config"]["gate_lower_bound"]
        cfg.update(hidden_size=10, linear_num_heads=3, linear_head_dim=4, linear_conv_kernel_dim=3,
                   linear_lower_bound=lower, layer_types=["linear_attention"])
        standard = recurrent.build_glm_kda(cfg, dtype=dtype)
        original = source_class(SimpleNamespace(**cfg), 0).to(dtype=dtype)
        original.conv1d.float()
        original.forget_gate.A_log.data = original.forget_gate.A_log.data.float()
        original.forget_gate.dt_bias.data = original.forget_gate.dt_bias.data.float()
    elif model in OLMICRO_MODELS:
        cfg.update(hidden_size=10, linear_num_key_heads=2, linear_num_value_heads=4,
                   linear_key_head_dim=3, linear_value_head_dim=5, linear_conv_kernel_dim=4)
        standard = recurrent.build_olmicro_gdn(cfg, dtype=dtype)
        original = source_class(SimpleNamespace(**cfg), 0).to(dtype=dtype)
    else:
        cfg.update(hidden_size=10, mamba_num_heads=4, mamba_head_dim=3, n_groups=2,
                   ssm_state_size=3, conv_kernel=4, mamba_hidden_act="silu", layer_types=["mamba"], chunk_size=4,
                   time_step_limit=(0., float("inf")), use_mamba_kernels=True, use_bias=cfg["use_bias"])
        standard = recurrent.build_mamba2(cfg, dtype=dtype)
        original = source_class(SimpleNamespace(**cfg), 0, initialize_mixer_weights=False).to(dtype=dtype)
    # Nontrivial same synthetic weights, including gates and norms; don't exercise
    # checkpoint publication or source-specific initialization code.
    with torch.no_grad():
        for name, parameter in standard.named_parameters():
            if name.endswith("A_log"):
                parameter.copy_(torch.linspace(-.5, .5, parameter.numel()).reshape_as(parameter))
            elif name.endswith("dt_bias"):
                parameter.copy_(torch.linspace(-1., .6, parameter.numel()).reshape_as(parameter))
            elif name.endswith("norm.weight"):
                parameter.copy_(torch.linspace(.7, 1.2, parameter.numel()).reshape_as(parameter))
    original.load_state_dict(standard.state_dict())
    return standard, original, record


def error(a, b, *, low_precision=False):
    if isinstance(a, tuple):
        if not isinstance(b, tuple) or len(a) != len(b):
            raise AssertionError("Mismatched state trees")
        return max(error(x, y, low_precision=low_precision) for x, y in zip(a, b))
    tol = 2e-2 if low_precision else 1e-4
    torch.testing.assert_close(a, b, rtol=tol, atol=tol)
    return float((a.float() - b.float()).abs().max())


def check_mixer(model, *, phase, dtype=torch.float32):
    torch.manual_seed(836)
    standard, source, record = reduced_fixture(model, dtype)
    x = torch.randn((2, 7, 10), dtype=dtype)
    low_precision = dtype != torch.float32
    checks = []
    if phase == "train":
        standard.train()
        source.train()
        actual_x = x.clone().requires_grad_()
        expected_x = x.clone().requires_grad_()
        # Left padding as in each pinned wrapper's masking contract.
        mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1]])
        actual, _, _ = standard(actual_x, padding_mask=mask)
        expected = source(expected_x, attention_mask=mask)
        checks.append(error(actual, expected, low_precision=low_precision))
        if not low_precision:
            actual.square().mean().backward()
            expected.square().mean().backward()
            checks.append(error(actual_x.grad, expected_x.grad))
            for name, p in standard.named_parameters():
                q = dict(source.named_parameters())[name]
                checks.append(error(p.grad, q.grad))
    elif phase == "cached":
        standard.eval()
        source.eval()
        conv, recurrent_state = None, None
        is_olmicro = model in OLMICRO_MODELS
        cache = _OlmicroCache() if is_olmicro else _Cache()
        outputs = []
        with torch.no_grad():
            full, full_conv, full_state = standard(x)
            for start, stop in ((0, 2), (2, 6), (6, 7)):
                current = x[:, start:stop]
                actual, conv, recurrent_state = standard(current, conv, recurrent_state)
                expected = source(current, **{"cache_params" if is_olmicro else "cache": cache})
                checks.extend((error(actual, expected, low_precision=low_precision),
                               error(conv, cache.conv, low_precision=low_precision),
                               error(recurrent_state, cache.state, low_precision=low_precision)))
                outputs.append(actual)
            checks.extend((error(torch.cat(outputs, dim=1), full, low_precision=low_precision),
                           error(conv, full_conv, low_precision=low_precision),
                           error(recurrent_state, full_state, low_precision=low_precision)))
    else:
        raise ValueError(phase)
    return {"model": model, "case": phase, "dtype": str(dtype).replace("torch.", ""),
            "passed": True, "checks": len(checks), "max_abs_error": max(checks),
            "source_path": record["source_file"], "source_sha256": record["source_sha256"]}


def run():
    """All source-backed wrappers: FP32 train+cache, BF16 forward/cache subset."""
    cases = [check_mixer(model, phase=phase) for model in (*QWEN_CLASSES, *GLM_MODELS, *MAMBA_MODELS, *OLMICRO_MODELS)
             for phase in ("train", "cached")]
    for model in ("qwen3_8_27b", "qwen4_35b_a3b", "glm_5_3_flash", "nemotron_3_5_lightning", *OLMICRO_MODELS):
        cases.append(check_mixer(model, phase="train", dtype=torch.bfloat16))
    for model in ("qwen3_8_27b", "glm_5_3_flash", *OLMICRO_MODELS):
        cases.append(check_mixer(model, phase="cached", dtype=torch.bfloat16))
    return {"description": "Reduced CPU synthetic weights; source AST fallback forward; cache fixture; FP32 gradients; BF16 forward and selected state checks. No checkpoint/production kernel test.",
            "cases": cases}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = run()
    if args.output is not None:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    else:
        print(json.dumps(report, indent=2))
