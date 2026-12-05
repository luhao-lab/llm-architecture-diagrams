"""Additional model-specific bindings to the shared dense FFN arithmetic.

A binding covers only the stated dense/shared/expert branch, not its MoE
routing, enclosing residual block, or model. Fused source projection weights
are represented by independent gate/up matrices, with the exact split used
in source parity tests. Positive Ling expert limits clamp *after* SiLU.
"""
from __future__ import annotations

import copy
import json
from collections import defaultdict
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from llm_architecture_diagrams.benchmarks.blind import source_functions
from llm_architecture_diagrams.paths import ROOT
from .decoder import SwiGLU
from .ffn import ClippedSwiGLU, ReLU2FFN
from .validation import digest, read_model


class PostActivationClippedSwiGLU(SwiGLU):
    """Ling routed MLP: clamp the SiLU result (not the gate preactivation)."""

    def __init__(self, hidden_size, intermediate_size, *, limit, **kwargs):
        super().__init__(hidden_size, intermediate_size, **kwargs)
        if limit <= 0:
            raise ValueError("Expected positive configured clipping limit")
        self.limit = limit

    def forward(self, x):
        gate = F.silu(self.gate_proj(x)).clamp(max=self.limit)
        up = self.up_proj(x).clamp(min=-self.limit, max=self.limit)
        return self.down_proj(gate * up)


# model ID, exact source class, branch, width field and source naming/layout
# Only the chosen branch is claimed, even when another branch shares arithmetic.
BINDINGS = (
    ("mistral_large_4", "MistralLarge4TextMLP", "initial dense layer", "intermediate_size", "separate"),
    ("mistral_small_4", "Mistral4MLP", "shared expert", "shared_moe", "separate"),
    ("kimi_linear", "KimiMLP", "initial dense layer", "intermediate_size", "separate"),
    ("mimo_v2_6_pro", "MiMoV2MLP", "individual routed expert", "moe_intermediate_size", "separate"),
    ("mimo_v2_6_flash", "MiMoV2MLP", "individual routed expert", "moe_intermediate_size", "separate"),
    ("muse_glimmer", "MuseGlimmerTextMLP", "dense text MLP", "intermediate_size", "separate"),
    ("llama_4_maverick", "Llama4TextMLP", "shared expert", "intermediate_size", "separate"),
    ("llama_4_maverick", "Llama4TextMLP", "dense text MLP", "intermediate_size_mlp", "separate"),
    ("lfm3_1_7b", "Lfm3MLP", "dense text MLP", "intermediate_size", "w123"),
    ("command_a_plus", "Cohere2MoeMLP", "shared expert", "shared_cohere", "separate"),
    ("trinity_large", "AfmoeMLP", "initial dense layer", "intermediate_size", "separate"),
    ("phi_4", "Phi3MLP", "dense text MLP", "intermediate_size", "packed"),
    ("phi_4_multimodal", "Phi4MMMLP", "dense text MLP", "intermediate_size", "packed"),
    ("minimax_m3", "MiniMaxM3VLDenseMLP", "shared expert", "shared_intermediate_size", "affine"),
    ("minimax_m3_1_flash", "MiniMaxM3VLDenseMLP", "shared expert", "shared_intermediate_size", "affine"),
    ("ling_3_1_flash", "BailingMoeV3MLP", "individual clipped routed expert", "moe_intermediate_size", "post"),
    ("ling_3_2_air", "BailingMoeV3MLP", "individual clipped routed expert", "moe_intermediate_size", "post"),
    ("nemotron_3_5_bolt", "NemotronHMLP", "shared expert (not latent)", "moe_shared_expert_intermediate_size", "relu2"),
    ("sensenova_loop_9b", "Qwen3_5MLP", "inherited dense text MLP (shared physical weights)", "intermediate_size", "separate"),
)


def resolved_bindings():
    """Resolve branch-specific dimensions from the pinned normalized config."""
    for model, owner, branch, field, layout in BINDINGS:
        record, raw, source = read_model(model)
        config = raw.get("text_config", raw.get("llm_config", raw))
        if field == "shared_moe":
            width = config["moe_intermediate_size"] * config["n_shared_experts"]
        elif field == "shared_cohere":
            width = config["intermediate_size"] * config["num_shared_experts"]
        else:
            width = config[field]
        activation = config.get("hidden_act", config.get("hidden_activation"))
        supplementary = []
        if model == "sensenova_loop_9b":
            # The loop wrapper imports its Qwen text backbone; the model's
            # own dense claim binds the exact supplemental source hash.
            primary = source.relative_to(ROOT).as_posix()
            evidence = json.loads((ROOT / "data/models" / model / "evidence.json").read_text())
            claim = next(c for c in evidence["claims"]["dense"] if c["evidence"]["ref"] == "Qwen3_5MLP.forward")
            src = next(s for s in evidence["supplemental_snapshots"] if s["sha256"] == claim["evidence"]["sha256"])
            source = ROOT / src["path"]
            assert digest(source) == src["sha256"]
            record = {**record, "source_sha256": src["sha256"]}
            supplementary.append(primary)
        if model == "ling_3_2_air" and activation is None:
            # The source config default is hidden_act="silu". Record the
            # pinned configuration file as supplementary source evidence.
            supplementary.append("data/upstream/sources/7a0d4c326a7ee01b/configuration_bailing_moe_v3_vl.py")
            activation = "silu"
        if model == "lfm3_1_7b":
            # Source explicitly calls F.silu, independent of config.
            activation = "silu"
        if layout == "relu2":
            activation = config["mlp_hidden_act"]
            assert config["mlp_bias"] is False
            assert config["n_shared_experts"] == 1
            # The Bolt puzzle configuration overrides routed MoE width and
            # count but not shared expert width/activation or hidden size.
            assert set(config["blockwise_members"]) == {"num_experts_per_tok", "n_routed_experts", "moe_intermediate_size", "block_type"}
            supplementary.append("data/upstream/sources/0fc818c10506c91b/configuration_nemotron_h.py")
        expected_activation = {"affine": "swigluoai", "relu2": "relu2"}.get(layout, "silu")
        if activation != expected_activation:
            raise ValueError(f"Unsupported activation for {model}: {activation}")
        kwargs = {}
        layers = None
        if layout == "affine":
            kwargs = {"limit": config["swiglu_limit"], "alpha": config["swiglu_alpha"], "up_offset": 1.0}
        elif layout == "post":
            # _get_swiglu_limit in the pinned source converts 0 to None.
            levels = config["expert_swiglu_limit_list"]
            for limit in sorted({value for value in levels if value > 0}):
                yield dict(model=model, owner=owner, branch=branch, hidden=config["hidden_size"],
                           width=width, layout=layout, kwargs={"limit": limit},
                           layers=[i for i, value in enumerate(levels) if value == limit],
                           source=source, record=record, supplementary=supplementary)
            continue
        yield dict(model=model, owner=owner, branch=branch, hidden=config["hidden_size"],
                   width=width, layout=layout, kwargs=kwargs, layers=layers,
                   source=source, record=record, supplementary=supplementary)


def build_binding(binding, *, hidden=None, width=None, device=None, dtype=None):
    cls = {"affine": ClippedSwiGLU, "post": PostActivationClippedSwiGLU, "relu2": ReLU2FFN}.get(binding["layout"], SwiGLU)
    return cls(hidden or binding["hidden"], width or binding["width"],
               device=device, dtype=dtype, bias=False, **binding["kwargs"])


def check_source(binding, dtype):
    """Original AST source Forward with a distinct set of synthetic parameters."""
    torch.manual_seed(417)
    ref = build_binding(binding, hidden=12, width=16, dtype=dtype)
    original = copy.deepcopy(ref)
    namespace = source_functions(binding["source"].name, set(),
        {(binding["owner"], "forward"): "source_forward"},
        sha256=binding["record"]["source_sha256"])
    if binding["layout"] == "relu2":
        view = SimpleNamespace(up_proj=original.up_proj, down_proj=original.down_proj,
                               act_fn=lambda y: F.relu(y).square())
    else:
        view = SimpleNamespace(gate_proj=original.gate_proj, up_proj=original.up_proj,
                               down_proj=original.down_proj, act_fn=F.silu,
                               activation_fn=F.silu, w1=original.gate_proj,
                               w3=original.up_proj, w2=original.down_proj)
    if binding["layout"] in {"packed", "affine"}:
        # Concatenated (not interleaved) checkpoint projection in pinned source.
        view.gate_up_proj = lambda x: F.linear(x, torch.cat((original.gate_proj.weight, original.up_proj.weight), dim=0))
    if binding["layout"] in {"affine", "post"}:
        view.swiglu_limit = binding["kwargs"]["limit"]
    if binding["layout"] == "affine":
        view.swiglu_alpha = binding["kwargs"]["alpha"]
    # Large inputs ensure that clipped gate and up branches are exercised.
    x = (torch.randn(2, 3, 12, dtype=dtype) * (40 if binding["kwargs"] else 1)).requires_grad_()
    source_x = x.detach().clone().requires_grad_()
    actual, expected = ref(x), namespace["source_forward"](view, source_x)
    atol, rtol = (0.03, 0.02) if dtype == torch.bfloat16 else (2e-5, 2e-5)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    errors = [(actual.float() - expected.float()).abs().max().item()]
    if dtype == torch.float32:
        actual.square().mean().backward()
        expected.square().mean().backward()
        for a, b in [(x.grad, source_x.grad), *[(a.grad, b.grad) for a, b in zip(ref.parameters(), original.parameters())]]:
            torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
            errors.append((a - b).abs().max().item())
    return max(errors)


def generate():
    """Group identical mathematical parameterizations; retain per-model proof."""
    groups = defaultdict(list)
    for binding in resolved_bindings():
        math_kind = binding["layout"] if binding["layout"] in {"affine", "post", "relu2"} else "swiglu"
        key = (math_kind, binding["hidden"], binding["width"], tuple(sorted(binding["kwargs"].items())))
        groups[key].append(binding)
    variants = []
    for (kind, hidden, width, options), bindings in sorted(groups.items()):
        kwargs = dict(options)
        module, cls = {"swiglu": ("decoder", "SwiGLU"), "affine": ("ffn", "ClippedSwiGLU"),
                       "post": ("additional_ffn", "PostActivationClippedSwiGLU"), "relu2": ("ffn", "ReLU2FFN")}[kind]
        param_count = (2 if kind == "relu2" else 3) * hidden * width
        suffix = "_" + str(kwargs["limit"]).replace(".", "_") if kwargs else ""
        cases, paths = [], []
        for binding in bindings:
            model = binding["model"]
            paths.append(binding["source"].relative_to(ROOT).as_posix())
            paths.extend(binding["supplementary"])
            paths.append(f"data/models/{model}/config.json")
            raw_path = ROOT / "data/models" / model / "config.raw.json"
            if raw_path.is_file():
                paths.append(raw_path.relative_to(ROOT).as_posix())
            meta = build_binding(binding, device="meta")
            assert sum(p.numel() for p in meta.parameters()) == param_count
            cases.append({"model": model, "source_class": binding["owner"],
                          "branch": binding["branch"], "source_layout": binding["layout"],
                          "layers_with_limit": binding["layers"],
                          "fp32_forward_input_parameter_grad_max_abs": check_source(binding, torch.float32),
                          "bf16_forward_max_abs": check_source(binding, torch.bfloat16),
                          "real_config_meta_parameter_count": param_count})
        models = sorted({b["model"] for b in bindings})
        math = {"swiglu": "g=W_gate x; u=W_up x; y=W_down(SiLU(g) ⊙ u)",
                "post": "g=min(SiLU(W_gate x), L); u=clip(W_up x, -L, L); y=W_down(g ⊙ u)",
                "affine": "g=min(W_gate x, L); u=clip(W_up x, -L, L); y=W_down((g ⊙ sigmoid(αg)) ⊙ (u+1))",
                "relu2": "u=W_up x; y=W_down(ReLU(u)^2)"}[kind]
        variants.append({"id": f"additional_{kind}_{hidden}_{width}{suffix}", "family": "ffn",
                         "title": f"{cls} · {hidden} → {width} → {hidden}",
                         "module": module + ".py", "symbols": [cls], "models": models,
                         "math": math,
                         "parameters": {"hidden_size": hidden, "intermediate_size": width,
                                        "bias": False, "parameter_count": param_count, **kwargs},
                         "source_paths": sorted(set(paths)), "test_paths": ["tests/test_reference_additional_ffn.py"],
                         "scope": "Only the named dense/shared/routed-expert MLP branch; packed projections are split into gate/up weights.",
                         "limitations": "No router, expert aggregation, residual, full-model, actual checkpoint or production kernel parity. Ling bindings cover only listed positive-clipping layers.",
                         "validation": {"scope": "Pinned source AST Forward; reduced FP32 forward, input and all parameter gradients, BF16 forward; actual configuration Meta parameter construction.", "cases": cases},
                         "example": {"target": f"{module}:{cls}", "args": [12, 16], "kwargs": kwargs,
                                     "inputs": [{"name": "x", "shape": [2, 3, 12]}]}})
    return {"version": 1, "scope": "Additional source-backed FFN component bindings; no complete model claim.", "variants": variants}


if __name__ == "__main__":
    report = generate()
    target = ROOT / "data/reference/additional_ffn_extended.json"
    target.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(report['variants'])} grouped variants; {sum(len(v['validation']['cases']) for v in report['variants'])} source binding checks")
