"""Deterministic recurrent mechanism bindings, cost/state contracts and FX fixtures."""
from __future__ import annotations

import json
import math

import torch
from torch import nn

from llm_architecture_diagrams.paths import ROOT
from . import recurrent as r
from .recurrent_validation import QWEN_CLASSES, GLM_MODELS, MAMBA_MODELS, OLMICRO_MODELS
from .validation import read_model


REPORT = "data/reference/recurrent_validation.json"
META = "data/reference/recurrent_extended.json"
SILU_MODELS = ("qwen3_8_max", "qwen3_5_397b", "qwen3_6_35b", "qwen3_8_27b")
SIGMOID_MODELS = ("qwen3_8_flash_next", "qwen4_35b_a3b")
ALL_MODELS = (*QWEN_CLASSES, *GLM_MODELS, *MAMBA_MODELS, *OLMICRO_MODELS)


def model_spec(model):
    record, config, _ = read_model(model)
    if model in QWEN_CLASSES:
        module = r.build_gdn(config, device="meta", dtype=torch.bfloat16)
        dims = {"hidden_size": module.hidden, "heads_k": module.heads_k, "heads_v": module.heads_v,
                "key_dim": module.key_dim, "value_dim": module.value_dim,
                "output_gate": module.norm.activation}
        recurrence_cost = 7 * module.heads_v * module.key_dim * module.value_dim
    elif model in OLMICRO_MODELS:
        module = r.build_olmicro_gdn(config, device="meta", dtype=torch.bfloat16)
        dims = {"hidden_size": module.hidden, "heads_k": module.heads_k, "heads_v": module.heads_v,
                "key_dim": module.key_dim, "value_dim": module.value_dim,
                "output_gate": module.o_norm.activation, "allow_neg_eigval": module.allow_neg_eigval}
        recurrence_cost = 7 * module.heads_v * module.key_dim * module.value_dim
    elif model in GLM_MODELS:
        module = r.build_glm_kda(config, device="meta", dtype=torch.bfloat16)
        dims = {"hidden_size": module.hidden, "heads": module.heads, "head_dim": module.head_dim,
                "lower_bound": module.forget_gate.lower_bound, "output_gate": module.o_norm.activation}
        recurrence_cost = 7 * module.heads * module.head_dim * module.head_dim
    elif model in MAMBA_MODELS:
        module = r.build_mamba2(config, device="meta", dtype=torch.bfloat16)
        dims = {"hidden_size": module.hidden, "heads": module.heads, "head_dim": module.head_dim,
                "groups": module.groups, "state_dim": module.state_dim,
                "dt_limit": [x if math.isfinite(x) else "inf" for x in module.scan.dt_limit]}
        recurrence_cost = 6 * module.heads * module.head_dim * module.state_dim + module.heads * module.head_dim
    else:
        raise ValueError(model)
    cfg = config.get("text_config", config.get("llm_config", config))
    kinds = cfg.get("layer_types", cfg.get("layers_block_type", []))
    layer_count = sum(kind in ("linear_attention", "mamba") for kind in kinds)
    if layer_count == 0 and "linear_attn_config" in cfg:
        layer_count = len(cfg["linear_attn_config"].get("kda_layers", []))
    if layer_count == 0 and "hybrid_override_pattern" in cfg:
        # Pinned NemotronHConfig._pattern_to_list maps the M marker to Mamba.
        layer_count = cfg["hybrid_override_pattern"].count("M")
    if not layer_count:
        raise ValueError(f"No reviewed recurrent layer count for {model}")
    state = r.state_contract(module, model_dtype="bfloat16")
    for tensor in state:
        tensor["bytes"] = math.prod(tensor["shape"]) * (4 if tensor["dtype"] == "float32" else 2)
    state_bytes = sum(tensor["bytes"] for tensor in state)
    # Real geometry: Meta forward on an entire 2-token call followed by 1-token
    # stateful decode. No materialized large parameter or state storage.
    x = torch.empty((1, 2, dims["hidden_size"]), device="meta", dtype=torch.bfloat16)
    y, conv, rec = module(x)
    y2, conv2, rec2 = module(x[:, :1], conv, rec)
    conv_list = conv if isinstance(conv, tuple) else (conv,)
    conv2_list = conv2 if isinstance(conv2, tuple) else (conv2,)
    outputs = (*conv_list, rec)
    outputs2 = (*conv2_list, rec2)
    if (y.shape != x.shape or y2.shape != x[:, :1].shape or len(outputs) != len(state)
            or any(t.shape != t2.shape or list(t.shape) != s["shape"] or str(t.dtype).removeprefix("torch.") != s["dtype"]
                   for t, t2, s in zip(outputs, outputs2, state))):
        raise ValueError(f"Real-config shape contract failed for {model}")
    projection_cost = sum(2 * child.weight.numel() for child in module.modules() if isinstance(child, nn.Linear))
    conv_modules = [child for child in module.modules() if isinstance(child, r.CausalDepthwiseConv1d)]
    conv_cost = sum(2 * child.in_channels * child.kernel_size[0] for child in conv_modules)
    source = json.loads((ROOT / "data/models" / model / "evidence.json").read_text())["source_snapshot"]
    return {**dims, "conv_kernel": conv_modules[0].kernel_size[0], "recurrent_layers": layer_count,
            "parameters_per_layer": sum(p.numel() for p in module.parameters()),
            "state_per_layer": state, "state_bytes_per_layer_batch1_bf16_conv_fp32_recurrence": state_bytes,
            "state_bytes_all_layers_batch1_bf16_conv_fp32_recurrence": layer_count * state_bytes,
            "linear_conv_flops_per_token_per_layer": projection_cost + conv_cost,
            "recurrence_arithmetic_estimate_per_token_per_layer": recurrence_cost,
            "shape_check": "real configuration, Meta BF16 x[B=1,T=2,D] and cached T=1; state FP32",
            "source_path": record["source_file"], "source_sha256": record["source_sha256"],
            "source_url": source.get("url"), "source_revision": record.get("source_revision"),
            "config_path": f"data/models/{model}/config.json", "config_revision": record.get("config_revision")}


def inp(name, shape, fill="randn"):
    return {"name": name, "shape": shape, "fill": fill}


def _mixer_inputs(channels, kernel, rec_shape):
    return [inp("x", [2, 3, 10]), inp("conv_state", [2, channels, kernel]),
            inp("recurrent_state", rec_shape), inp("padding_mask", [2, 3], "ones")]


def _delta_inputs(keywise):
    return [inp("q", [2, 4, 3]), inp("k", [2, 4, 3]), inp("v", [2, 4, 5]),
            inp("g", [2, 4, 3] if keywise else [2, 4], "negatives"), inp("beta", [2, 4], "positive"),
            inp("state", [2, 4, 3, 5])]


def make_catalog(report):
    specs = {name: model_spec(name) for name in ALL_MODELS}
    test_paths = ["src/llm_architecture_diagrams/reference/recurrent_validation.py",
                  "tests/test_reference_recurrent.py"]
    limitations = ("Sequential reference on reduced contiguous CPU inputs and real-config Meta shape checks; "
                   "no checkpoint load, fused kernel parity/performance, speculative rollback, packed or ragged batch.")
    rows = []

    def add(slug, family, title, symbols, models, parameters, example, scope, gaps=limitations):
        cases = [case for case in report["cases"] if case["model"] in models]
        sources = sorted({specs[m]["source_path"] for m in models} | {specs[m]["config_path"] for m in models})
        rows.append({"id": slug, "family": family, "title": title, "module": "recurrent.py", "symbols": symbols,
                     "models": list(models), "parameters": parameters, "source_paths": sources,
                     "test_paths": test_paths, "scope": scope, "limitations": gaps, "validation": {
                         "status": "source-parity-reduced",
                         "cases": len(cases), "passed": sum(case["passed"] for case in cases),
                         "max_abs_error": max(case["max_abs_error"] for case in cases),
                         "report": REPORT,
                         "details": "Original source fallback class forward, output/state and FP32 parameter/input gradients; selected BF16 cases."
                     }, "example": example})

    common = {"state_layout": "layer-owned convolution state(s) and one FP32 recurrent state; no growth with sequence length",
              "flop_scope": "2 FLOPs/MAC; linear+conv count excludes gates, norm, exp, padding and kernels; recurrence count is elementary arithmetic estimate"}
    for keywise, model_ids, slug, title in ((False, (*QWEN_CLASSES, *OLMICRO_MODELS), "delta_rule_scalar_step", "Gated DeltaNet · scalar-decay write/read"),
                                           (True, GLM_MODELS, "delta_rule_keywise_step", "KDA · key-channel-decay write/read")):
        add(slug, "delta-rule-step", title, ["DeltaRuleStep", "GatedDeltaRule"], model_ids,
            {"log_decay_shape": "[B,H,K]" if keywise else "[B,H]", "state_shape": "[B,H,K,V]", "dtype": "float32"},
            {"target": "recurrent:DeltaRuleStep", "kwargs": {"keywise": keywise}, "inputs": _delta_inputs(keywise),
             "leaf_operations": ["recurrent:forget_delta_state", "recurrent:delta_correction", "recurrent:delta_write", "recurrent:delta_read"],
             "state_names": ["state", "output.1"]},
            "One token after Q/K L2 normalization and Q scale; shared recurrence used by real mixer. Corrects the decayed memory before writing.")

    add("recurrent_causal_conv", "causal-conv", "Causal depthwise convolution · fixed state", ["CausalDepthwiseConv1d"], ALL_MODELS,
        {"kernel": 4, "state": "[B,C,K] projected sample history (Olmicro K−1 per projection)", "output": "[B,T,C]", **common},
        {"target": "recurrent:CausalDepthwiseConv1d", "args": [6, 4], "kwargs": {"bias": True},
         "inputs": [inp("x", [2, 3, 6]), inp("state", [2, 6, 4])],
         "leaf_operations": ["recurrent:append_conv_history", "recurrent:keep_conv_history", "recurrent:convolve_history"],
         "state_names": ["state", "output.1"]},
        "Depthwise causal FIR; retain the last kernel-width raw projected samples, not activated outputs.")

    for mode, model_ids in (("silu", SILU_MODELS), ("sigmoid", SIGMOID_MODELS)):
        add(f"gdn_{mode}", "gdn", f"Gated DeltaNet · {mode} output gate", ["GatedDeltaNet", "GatedDeltaRule", "GatedRMSNorm"], model_ids,
            {**common, "output_gate": mode, "grouped_value_attention": "Each KV head serves Hv/Hk consecutive value heads",
             "model_specs": {m: specs[m] for m in model_ids}},
            {"target": "recurrent:GatedDeltaNet", "args": [10, 2, 4, 3, 5, 4, 1e-6], "kwargs": {"output_gate": mode},
             "inputs": _mixer_inputs(32, 4, [2, 4, 3, 5]),
             "leaf_types": ["recurrent:CausalDepthwiseConv1d", "recurrent:GatedDeltaRule", "recurrent:GatedRMSNorm"],
             "state_names": ["conv_state", "recurrent_state", "output.1", "output.2"]},
            "Qwen packed QKV, group-wise value heads, scalar exp-decay, beta correction, norm-then-output gate. Real-config projection/state geometry in model_specs.")

    add("olmicro_split_gdn", "gdn", "Olmicro · separate Q/K/V convolution GDN", ["OlmicroDeltaNet", "GatedDeltaRule", "CausalDepthwiseConv1d"], OLMICRO_MODELS,
        {**common, "beta": "2*sigmoid(b) when allow_neg_eigval", "normalization": "Input-dtype Q/K normalization before FP32 recurrence",
         "model_specs": {m: specs[m] for m in OLMICRO_MODELS}},
        {"target": "recurrent:OlmicroDeltaNet", "args": [10, 2, 4, 3, 5, 4], "kwargs": {"allow_neg_eigval": True},
         "inputs": [inp("x", [2, 3, 10]), {"name": "conv_state", "items": [inp("q", [2, 6, 3]), inp("k", [2, 6, 3]), inp("v", [2, 20, 3])]},
                    inp("recurrent_state", [2, 4, 3, 5]), inp("padding_mask", [2, 3], "ones")],
         "leaf_types": ["recurrent:CausalDepthwiseConv1d", "recurrent:GatedDeltaRule", "recurrent:GatedRMSNorm"],
         "leaf_operations": ["recurrent:mask_olmicro_padding"], "state_names": ["conv_state", "recurrent_state", "output.1", "output.2"]},
        "Pinned native PyTorch fallback differs from packed Qwen: separate projected conv state, K−1 history, doubled beta, norm epsilon 1e-5.")

    add("glm_keywise_kda", "kda", "GLM 5.3 Flash · Kimi Delta Attention", ["KimiDeltaAttention", "KeywiseForgetGate", "GatedDeltaRule"], GLM_MODELS,
        {**common, "log_decay": "lower_bound * sigmoid(exp(A_log) * projected_gate)", "model_specs": {m: specs[m] for m in GLM_MODELS}},
        {"target": "recurrent:KimiDeltaAttention", "args": [10, 3, 4, 3, 1e-5], "kwargs": {"lower_bound": -5.0},
         "inputs": _mixer_inputs(36, 3, [2, 3, 4, 4]),
         "leaf_types": ["recurrent:CausalDepthwiseConv1d", "recurrent:GatedDeltaRule", "recurrent:GatedRMSNorm"],
         "state_names": ["conv_state", "recurrent_state", "output.1", "output.2"]},
        "GLM's source-backed KDA wrapper: key-channel safe decay, packed convolution, two low-rank gate projections and sigmoid gated norm.",
        limitations + " Kimi-Linear uses separate ShortConvolution and external FLA fused_kda_gate/chunk/recurrent kernels; its wrapper is not yet source-parity bound.")

    add("mamba2_state_step", "mamba2", "Mamba2 · selective state step", ["Mamba2StateStep", "Mamba2SelectiveScan"], MAMBA_MODELS,
        {"state_layout": "[B,H,P,N]", "dt": "positive; bias/softplus/clamp applied upstream", "A": "negative scalar per head"},
        {"target": "recurrent:Mamba2StateStep", "inputs": [inp("x", [2, 4, 3]), inp("dt", [2, 4], "positive"),
            inp("A", [4], "negatives"), inp("B", [2, 4, 3]), inp("C", [2, 4, 3]), inp("D", [4]),
            inp("state", [2, 4, 3, 3])], "leaf_operations": ["recurrent:mamba2_forget", "recurrent:mamba2_write", "recurrent:mamba2_read"],
         "state_names": ["state", "output.1"]},
        "One selective SSM update after grouped B/C expansion; exp(dt*A) decay, dt*B*x write, C read, D skip.")

    add("nemotron_mamba2_mixer", "mamba2", "Nemotron-H · selective SSM mixer", ["Mamba2Mixer", "Mamba2SelectiveScan", "Mamba2StateStep"], MAMBA_MODELS,
        {**common, "normalization": "SiLU gate before grouped RMSNorm", "model_specs": {m: specs[m] for m in MAMBA_MODELS}},
        {"target": "recurrent:Mamba2Mixer", "args": [10, 4, 3, 2, 3, 4, 1e-5],
         "inputs": _mixer_inputs(24, 4, [2, 4, 3, 3]),
         "leaf_types": ["recurrent:CausalDepthwiseConv1d", "recurrent:Mamba2SelectiveScan", "recurrent:GatedRMSNorm"],
         "leaf_operations": ["recurrent:cast_mamba_decode"],
         "state_names": ["conv_state", "recurrent_state", "output.1", "output.2"]},
        "Nemotron-H text mixer: projected gate/x/B/C/dt; depthwise conv; selective SSM and D skip; gated grouped norm.",
        limitations + " Default unbounded positive dt tested. Pinned one-token selective fallback omits finite dt clamp; no finite-bound cached decode equivalence claim. Older Bolt external path not verified.")
    return {"schema_version": 1, "variants": rows}


if __name__ == "__main__":
    report = json.loads((ROOT / REPORT).read_text())
    catalog = make_catalog(report)
    (ROOT / META).write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n")
