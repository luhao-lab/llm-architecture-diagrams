"""Independent pinned-source checks for MoE and compressed MLA arithmetic."""
from __future__ import annotations

import ast
import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from llm_architecture_diagrams.benchmarks.blind import source_functions
from llm_architecture_diagrams.paths import ROOT
from . import attention, decoder, mla, moe, primitives, sparse_catalog
from .sparse_catalog import MOE_MODELS, MLA_MODELS
from .validation import LogicalCache, compare, digest, mask_for, read_model

REVISION = "c7dbc44b01662fbf53f9e39bd0ab1902f3e4a20c"
CONFIG_SOURCE = ROOT / "data/reference/sources/configuration_deepseek_v3.py"
CONFIG_SHA = "2fac92bbd0e5f6a4cc54c96af9558373b01bbc84ba801d3ba93f00bba36b4603"
ROPE_SOURCE = ROOT / "data/reference/sources/modeling_rope_utils.py"
ROPE_SHA = "5b3fbc516d1448db9d8b4bc0539377e07729b4c9c2fd58a1a7dde2a54284bcca"


def source_binding(name):
    record, config, source = read_model(name)
    evidence = json.loads((ROOT / "data/models" / name / "evidence.json").read_text())
    return {
        "model": name, "source_sha256": digest(source),
        "config_sha256": digest(ROOT / "data/models" / name / "config.json"),
        "source_url": record.get("source_url") or evidence["source_snapshot"]["url"],
        "configuration_status": evidence["configuration"]["status"],
    }


def load_moe_oracle(name):
    record, config, source = read_model(name)
    kind = config["model_type"]
    prefix = {"qwen3_moe": "Qwen3Moe", "deepseek_v3": "DeepseekV3",
              "deepseek_v32": "DeepseekV32", "glm4_moe": "Glm4Moe",
              "glm_moe_dsa": "GlmMoeDsa"}[kind]
    router = prefix + ("TopKRouter" if kind == "qwen3_moe" else "TopkRouter")
    block = prefix + ("SparseMoeBlock" if kind == "qwen3_moe" else "MoE")
    methods = {(router, "forward"): "source_router", (block, "forward"): "source_moe",
               (prefix + "Experts", "forward"): "source_experts",
               (prefix + "MLP", "forward"): "source_mlp"}
    return source_functions(source.name, set(), methods, sha256=record["source_sha256"]), config


def oracle_router(oracle, router):
    expert_count, hidden = router.projection.weight.shape
    view = SimpleNamespace(weight=router.projection.weight, top_k=router.top_k,
                           num_experts=expert_count, hidden_dim=hidden, norm_topk_prob=router.normalize)
    if isinstance(router, moe.GroupedSigmoidRouter):
        view.e_score_correction_bias = router.correction_bias
        view.num_group = router.groups
        view.topk_group = router.selected_groups
        view.routed_scaling_factor = router.scaling
    return lambda x: oracle["source_router"](view, x)


def oracle_experts(oracle, experts):
    # Convert independent reference experts to the upstream packed parameters.
    gate_up = torch.stack([torch.cat((e.gate_proj.weight, e.up_proj.weight), dim=0)
                           for e in experts.experts])
    down = torch.stack([e.down_proj.weight for e in experts.experts])
    view = SimpleNamespace(num_experts=len(experts.experts), gate_up_proj=gate_up,
                           down_proj=down, act_fn=F.silu)
    return lambda x, i, w: oracle["source_experts"](view, x, i, w)


def oracle_moe(oracle, ref, x):
    view = SimpleNamespace(gate=oracle_router(oracle, ref.router),
                           experts=oracle_experts(oracle, ref.experts))
    if ref.shared is not None:
        e = ref.shared
        shared = SimpleNamespace(gate_proj=e.gate_proj, up_proj=e.up_proj,
                                 down_proj=e.down_proj, act_fn=F.silu)
        view.shared_experts = lambda x: oracle["source_mlp"](shared, x)
    return oracle["source_moe"](view, x)


def gradients(ref, src):
    actual, expected = dict(ref.named_parameters()), dict(src.named_parameters())
    if actual.keys() != expected.keys():
        raise AssertionError("Different parameter maps")
    errors = []
    for name, param in actual.items():
        a = param.grad if param.grad is not None else torch.zeros_like(param)
        b = expected[name].grad if expected[name].grad is not None else torch.zeros_like(param)
        errors.append(compare(a, b))
    return errors


def check_moe(model, normalize=True, dtype=torch.float32):
    oracle, config = load_moe_oracle(model)
    # Preserve source routing policy while shrinking dimensions and expert count.
    group_count = 2 if config.get("n_group", 1) > 1 else 1
    config = {**config, "hidden_size": 12, "moe_intermediate_size": 9, "num_experts": 8,
              "n_routed_experts": 8, "num_experts_per_tok": 2, "n_group": group_count,
              "topk_group": 1, "norm_topk_prob": normalize}
    torch.manual_seed(748 + int(normalize))
    ref = moe.build_moe(config, dtype=dtype)
    if isinstance(ref.router, moe.GroupedSigmoidRouter):
        ref.router.correction_bias.copy_(torch.linspace(-.35, .35, 8))
    src = copy.deepcopy(ref)
    x = torch.randn(2, 5, 12, dtype=dtype, requires_grad=True)
    x_src = x.detach().clone().requires_grad_()
    flat = moe.flatten_tokens(x)
    actual_route = ref.router(flat)
    expected_route = oracle_router(oracle, src.router)(flat)
    errors = [compare(a, b) for a, b in zip(actual_route, expected_route)]
    actual, expected = ref(x), oracle_moe(oracle, src, x_src)
    errors.append(compare(actual, expected))
    if dtype == torch.float32:
        actual.square().mean().backward()
        expected.square().mean().backward()
        errors.extend([compare(x.grad, x_src.grad), *gradients(ref, src)])
    return max(errors)


def pinned_yarn_scale(config, dim):
    if digest(ROPE_SOURCE) != ROPE_SHA or digest(CONFIG_SOURCE) != CONFIG_SHA:
        raise ValueError("Pinned configuration/rope evidence changed")
    tree = ast.parse(ROPE_SOURCE.read_text())
    names = {"yarn_apply_mscale", "yarn_get_mscale"}
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    namespace = {"math": math}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(ROPE_SOURCE), "exec"), namespace)
    cfg = dict(config.get("rope_scaling") or {})
    if "type" in cfg:
        cfg["rope_type"] = cfg["type"]
    return namespace["yarn_apply_mscale"](cfg, dim ** -0.5)


def load_mla_oracle(name):
    record, config, source = read_model(name)
    methods = {("DeepseekV3Attention", "forward"): "source_forward",
               ("DeepseekV3Attention", "expand_kv"): "source_expand",
               ("DeepseekV3RMSNorm", "forward"): "source_norm"}
    namespace = source_functions(source.name,
        {"repeat_kv", "eager_attention_forward", "rotate_half",
         "apply_rotary_pos_emb", "apply_rotary_pos_emb_interleave"},
        methods, sha256=record["source_sha256"])
    namespace["ALL_ATTENTION_FUNCTIONS"] = SimpleNamespace(get_interface=lambda _, eager: eager)
    return namespace, config


def run_mla_source(oracle, ref, x, factors, mask, cache):
    query, compression, core = ref.query, ref.compression, ref.core

    def norm(module):
        view = SimpleNamespace(weight=module.weight, variance_epsilon=module.eps)
        return lambda x: oracle["source_norm"](view, x)

    q_rank = None if query.direct is not None else query.down.out_features
    view = SimpleNamespace(
        q_lora_rank=q_rank, q_proj=query.direct, num_heads=core.heads,
        qk_head_dim=core.nope_dim + compression.rope_dim,
        qk_nope_head_dim=core.nope_dim, qk_rope_head_dim=compression.rope_dim,
        v_head_dim=core.value_dim, kv_lora_rank=core.kv_rank,
        kv_a_proj_with_mqa=compression.projection, kv_a_layernorm=norm(compression.norm),
        kv_b_proj=core.projection, o_proj=ref.output, num_key_value_groups=1,
        training=ref.training, attention_dropout=core.dropout, scaling=core.scale, layer_idx=0,
        config=SimpleNamespace(rope_interleave=ref.rope_interleave, _attn_implementation="eager"))
    if q_rank is not None:
        view.q_a_proj, view.q_b_proj, view.q_a_layernorm = query.down, query.up, norm(query.norm)
    view.expand_kv = lambda c, k: oracle["source_expand"](view, c, k)
    return oracle["source_forward"](view, x, factors, mask, cache)


def check_mla(name, past, query_tokens, *, interleaved=True, direct=False, absorbed=False, dtype=torch.float32):
    oracle, raw = load_mla_oracle(name)
    config = {**raw, "hidden_size": 14, "num_attention_heads": 3, "num_key_value_heads": 3,
              "q_lora_rank": None if direct else 7, "kv_lora_rank": 5,
              "qk_nope_head_dim": 4, "qk_rope_head_dim": 4, "v_head_dim": 3,
              "rope_interleave": interleaved}
    torch.manual_seed(438 + past)
    ref = mla.build_mla(config, mode="absorbed" if absorbed else "expanded", dtype=dtype).eval()
    src = copy.deepcopy(ref)
    expected_scale = pinned_yarn_scale(raw, 8)
    if not math.isclose(ref.core.scale, expected_scale, rel_tol=1e-12):
        raise AssertionError("YaRN softmax scaling differs")
    batch = 2
    x = torch.randn(batch, query_tokens, 14, dtype=dtype, requires_grad=True)
    x_src = x.detach().clone().requires_grad_()
    angles = torch.randn(batch, query_tokens, 2)
    angles = torch.cat((angles, angles), dim=-1)
    cos, sin = angles.cos().to(dtype), angles.sin().to(dtype)
    old_latent = torch.randn(batch, 1, past, 5, dtype=dtype)
    old_rope = torch.randn(batch, 1, past, 4, dtype=dtype)
    cache = LogicalCache(old_latent, old_rope)
    mask = mask_for(batch, query_tokens, past).to(dtype)
    expected, expected_weights = run_mla_source(oracle, src, x_src, (cos, sin), mask, cache)
    actual, weights, latent, rope = ref(x, cos, sin, mask, old_latent, old_rope)
    errors = [compare(a, b) for a, b in ((actual, expected), (weights, expected_weights),
                                        (latent, cache.k), (rope, cache.v))]
    if dtype == torch.float32:
        (actual.square().mean() + weights.square().mean()).backward()
        (expected.square().mean() + expected_weights.square().mean()).backward()
        errors.extend([compare(x.grad, x_src.grad), *gradients(ref, src)])
    return max(errors)


def run():
    cases = []
    for name in MOE_MODELS:
        for label, params in (("normalized_fp32", {}), ("unnormalized_fp32", {"normalize": False}),
                              ("normalized_bf16", {"dtype": torch.bfloat16})):
            cases.append({"model": name, "mechanism": "moe", "case": label, "passed": True,
                          "max_abs_error": check_moe(name, **params)})
    for name in MLA_MODELS:
        checks = [
            ("prefill_expanded", 0, 4, {}), ("decode_expanded", 3, 1, {}),
            ("chunk_expanded", 3, 2, {}),
            ("direct_q_split_rope", 2, 2, {"direct": True, "interleaved": False}),
            ("prefill_absorbed", 0, 4, {"absorbed": True}),
            ("decode_absorbed", 3, 1, {"absorbed": True}),
            ("expanded_bf16", 3, 1, {"dtype": torch.bfloat16}),
        ]
        for label, past, tokens, args in checks:
            cases.append({"model": name, "mechanism": "mla", "case": label, "passed": True,
                          "max_abs_error": check_mla(name, past, tokens, **args)})
    return {
        "scope": "Pinned upstream eager router/expert/MoE and DeepSeek full MLA forward, synthetic reduced weights and inputs; FP32 output and gradients, BF16 forward, prepared RoPE factors and mask, logical compressed cache. Absorbed MLA is mathematical FP32 parity against expanded source, not a production kernel.",
        "bindings": {"moe": [source_binding(n) for n in MOE_MODELS],
                     "mla": [source_binding(n) for n in MLA_MODELS]},
        "source_files": {Path(m.__file__).name: digest(m.__file__)
                         for m in (attention, decoder, mla, moe, primitives, sparse_catalog)},
        "validator_sha256": digest(__file__),
        "oracle_helper_sha256": digest(ROOT / "src/llm_architecture_diagrams/benchmarks/blind.py"),
        "evidence": [
            {"path": str(CONFIG_SOURCE.relative_to(ROOT)), "sha256": CONFIG_SHA,
             "url": f"https://github.com/huggingface/transformers/blob/{REVISION}/src/transformers/models/deepseek_v3/configuration_deepseek_v3.py"},
            {"path": str(ROPE_SOURCE.relative_to(ROOT)), "sha256": ROPE_SHA,
             "url": f"https://github.com/huggingface/transformers/blob/{REVISION}/src/transformers/modeling_rope_utils.py"},
        ],
        "torch_version": torch.__version__, "cases": cases,
    }


if __name__ == "__main__":
    report = run()
    path = ROOT / "data/reference/sparse_validation.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(report['cases'])}/{len(report['cases'])} sparse mechanism checks passed")
