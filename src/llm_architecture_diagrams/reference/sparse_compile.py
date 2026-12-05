"""Compile reviewed sparse-mechanism variants from executable references."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import torch

from llm_architecture_diagrams.core.semantic_graph import canonical_graph
from llm_architecture_diagrams.paths import ROOT
from . import attention, decoder, fx_ir, mla, moe, primitives, sparse_catalog
from .decoder_compile import styles, empty
from .sparse_catalog import MOE_MODELS, MLA_MODELS
from .validation import digest, read_model


def outputs_view(graph, indexes):
    prefixes = tuple(f"output_{i}_" for i in indexes)
    ancestors = {n["id"] for n in graph["nodes"] if n["id"].startswith(prefixes)}
    while True:
        prior = len(ancestors)
        ancestors.update(e["from"] for e in graph["edges"] if e["to"] in ancestors)
        if len(ancestors) == prior:
            break
    return canonical_graph({"nodes": [copy.deepcopy(n) for n in graph["nodes"] if n["id"] in ancestors],
                            "edges": [copy.deepcopy(e) for e in graph["edges"]
                                      if e["from"] in ancestors and e["to"] in ancestors]})


def align_ranks(graph, code, ranks):
    """Visual alignment of independent branches while retaining all FX edges."""
    for node in graph["nodes"]:
        if node["id"] in ranks:
            node["rank"] = ranks[node["id"]]
    actual = {n["id"]: n["rank"] for n in graph["nodes"]}
    if any(actual[e["from"]] >= actual[e["to"]] for e in graph["edges"]):
        raise ValueError("Visual rank adjustment violates a traced dependency")
    return canonical_graph(graph), code


LEFT = {"route": "left", "from_port": "left", "to_port": "left"}
RIGHT = {"route": "right", "from_port": "right", "to_port": "right"}


def expert_shape(module, tokens, indices, weights):
    """Data-dependent sparse dispatch is a leaf: preserve its reviewed tensor contract."""
    if tokens.device.type != "meta" or indices.shape != weights.shape or indices.shape[0] != tokens.shape[0]:
        raise ValueError("Invalid meta-only expert dispatch shape contract")
    return torch.empty_like(tokens)


def router_graph(module, hidden):
    ops = (moe.normalize_selected, moe.grouped_choice, moe.fp32_router_projection,
           moe.cast_weights, moe.select_indices)
    if isinstance(module, moe.SoftmaxRouter):
        display = styles([
            ("x", "Flattened tokens", .35, .58), ("projection", "Router linear", .35, .50),
            ("softmax", "Softmax (FP32)", .35, .50), ("topk", "Top-K probabilities", .35, .50),
            ("getitem", "Selected weights", .28, .38), ("getitem_1", "Expert IDs", .76, .36),
            ("normalize_selected", "Renormalize", .28, .38), ("cast_weights", "Cast weights", .28, .38),
        ])
        return fx_ir.compile_fx(module, (empty((2, hidden)),), leaf_operations=ops, display=display,
            edge_display={("projection", "cast_weights"): {**LEFT, "kind": "control", "label": "dtype"}},
            output_display=({"label": "Router logits", "lane": .15, "width": .28},
                            {"label": "Routing weights", "lane": .28, "width": .40},
                            {"label": "Top-K IDs", "lane": .76, "width": .36}))
    display = styles([
        ("x", "Flattened tokens", .28, .43), ("projection_weight", "Router weight", .75, .37),
        ("fp32_router_projection", "FP32 linear", .33, .48), ("sigmoid", "Raw sigmoid scores", .33, .48),
        ("correction_bias", "Choice correction bias", .79, .31), ("add", "Corrected scores", .57, .40),
        ("grouped_choice", f"Group top-2 → top-{module.selected_groups}/{module.groups}", .57, .51),
        ("select_indices", f"Top-{module.top_k} expert IDs", .57, .46),
        ("gather", "Gather raw scores", .27, .42), ("normalize_selected", "Renormalize", .27, .42),
        ("mul", f"Scale × {module.scaling:g}", .27, .42),
    ])
    graph, code = fx_ir.compile_fx(module, (empty((2, hidden)),), leaf_operations=ops, display=display,
        edge_display={("sigmoid", "gather"): LEFT,
                      ("select_indices", "output_2_select_indices"): RIGHT},
        output_display=({"label": "Router logits", "lane": .15, "width": .28},
                        {"label": "Routing weights", "lane": .27, "width": .42},
                        {"label": "Top-K IDs", "lane": .76, "width": .36}))

    return align_ranks(graph, code, {"correction_bias": 2})


def moe_graph(module, hidden):
    display = styles([
        ("x", "Hidden states", .43, .75), ("flatten_tokens", "Flatten tokens", .17, .27),
        ("router", "Router", .50, .40), ("getitem_1", "Routing weights", .42, .26),
        ("getitem_2", "Expert IDs", .71, .25), ("experts", "Routed SwiGLU expert bank", .35, .61),
        ("restore_tokens", "Restore token shape", .35, .52), ("shared", "Shared SwiGLU", .82, .27),
        ("add", "Routed + shared", .42, .55),
    ])
    return fx_ir.compile_fx(module, (empty((1, 2, hidden)),),
        leaf_operations=(moe.flatten_tokens, moe.restore_tokens),
        leaf_modules=(moe.SoftmaxRouter, moe.GroupedSigmoidRouter, moe.ExpertBank, decoder.SwiGLU),
        shape_rules={moe.ExpertBank: expert_shape}, display=display,
        edge_display={("x", "restore_tokens"): {**LEFT, "kind": "control", "label": "shape"},
                      ("shared", "add"): RIGHT,
                      ("flatten_tokens", "experts"): {"from_frac": .50, "to_frac": .20}},
        output_display=({"label": "MoE output", "lane": .42, "width": .55},))


def mla_full_graph(module, inputs):
    display = styles([
        ("x", "Hidden states", .44, .74), ("query", "Q down → RMSNorm → up", .17, .33),
        ("compression", "KV down projection + norm", .75, .42),
        ("getitem", "Q content", .06, .11), ("getitem_1", "Q rotary", .20, .13),
        ("cos", "cos", .34, .12), ("sin", "sin", .48, .12),
        ("getitem_3", "K rotary", .62, .12), ("getitem_2", "KV latent", .76, .12),
        ("past_latent", "Past latent", .91, .14), ("interleaved_rope", "Interleaved RoPE", .42, .52),
        ("append_cache", "Append latent cache", .81, .25),
        ("getitem_4", "Rotated Q", .27, .23), ("getitem_5", "Rotated K", .55, .23),
        ("past_rope", "Past rotary K", .82, .21), ("append_cache_1", "Append rotary cache", .55, .28),
        ("mask", "Mask", .83, .22), ("core", "LatentKVAttention", .43, .57),
        ("getitem_6", "Context", .43, .37), ("getitem_7", "Attention weights", .78, .26),
        ("merge_heads", "Merge heads", .43, .40), ("output", "Output projection", .43, .40),
    ])
    return fx_ir.compile_fx(module, inputs,
        leaf_modules=(mla.MLAQuery, mla.MLACompression, mla.LatentKVAttention),
        leaf_operations=(mla.interleaved_rope, primitives.apply_rotary_pair, attention.append_cache, attention.merge_heads),
        display=display, pin_inputs={"cos": "interleaved_rope", "sin": "interleaved_rope",
                                    "past_latent": "append_cache", "past_rope": "append_cache_1", "mask": "core"},
        edge_display={("getitem", "core"): LEFT, ("append_cache", "core"): RIGHT,
                      ("getitem_4", "core"): LEFT},
        output_display=({"label": "MLA output", "lane": .43, "width": .40},
                        {"label": "Attention weights", "lane": .1, "width": .20},
                        {"label": "Latent cache", "lane": .68, "width": .17},
                        {"label": "Rotary cache", "lane": .87, "width": .17}))


def mla_core_graph(module, inputs):
    ops = (mla.expand_latent_kv, mla.split_kv_weights, mla.absorb_query, mla.project_latent_context,
           attention.qk_scores, attention.apply_mask, attention.attention_probabilities, attention.weighted_values)
    if module.mode == "expanded":
        display = styles([
            ("q_nope", "Q content", .09, .17), ("q_rope", "Q rotary", .28, .17),
            ("latent", "KV latent cache", .48, .18), ("k_rope", "Rotary cache", .68, .18),
            ("projection_weight", "KV up weights", .90, .19), ("cat", "Concat Q", .19, .35),
            ("expand_latent_kv", "Expand K and V", .70, .54), ("getitem", "Expanded K", .52, .27),
            ("getitem_1", "Expanded V", .86, .24), ("qk_scores", "Scaled QK scores", .36, .46),
            ("mask", "Mask", .73, .22), ("apply_mask", "Add mask", .36, .44),
            ("attention_probabilities", "FP32 softmax", .36, .44), ("weighted_values", "Weighted V", .36, .44),
        ])
        return fx_ir.compile_fx(module, inputs, leaf_operations=ops, display=display,
                pin_inputs={"mask": "apply_mask"},
                edge_display={("cat", "attention_probabilities"): {**LEFT, "kind": "control", "label": "dtype"},
                              ("getitem_1", "weighted_values"): RIGHT},
                output_display=({"label": "Context", "lane": .36, "width": .44},
                                {"label": "Weights", "lane": .85, "width": .25}))
    display = styles([
        ("projection_weight", "KV up weights", .56, .50), ("split_kv_weights", "Split W_K and W_V", .56, .50),
        ("q_nope", "Q content", .10, .18), ("getitem", "W_K", .34, .24), ("getitem_1", "W_V", .76, .18),
        ("absorb_query", "Q content × W_K", .19, .30), ("latent", "KV latent cache", .89, .18),
        ("q_rope", "Q rotary", .44, .15), ("k_rope", "Rotary cache", .61, .15),
        ("qk_scores", "Content score in latent space", .20, .36), ("qk_scores_1", "Rotary score", .56, .31),
        ("add", "Content + rotary", .30, .50), ("mul", "Softmax scale", .30, .46),
        ("mask", "Mask", .64, .16), ("apply_mask", "Add mask", .30, .46),
        ("attention_probabilities", "FP32 softmax", .30, .46), ("weighted_values", "Sum latent values", .30, .46),
        ("project_latent_context", "Apply W_V after sum", .65, .57),
    ])
    graph, code = fx_ir.compile_fx(module, inputs, leaf_operations=ops, display=display,
        pin_inputs={"mask": "apply_mask"},
        edge_display={("q_nope", "attention_probabilities"): {**LEFT, "kind": "control", "label": "dtype"},
                      ("latent", "weighted_values"): RIGHT,
                      ("latent", "qk_scores"): {"route": "direct"},
                      ("getitem_1", "project_latent_context"): {"from_frac": .50, "to_frac": .69}},
        output_display=({"label": "Context", "lane": .65, "width": .56},
                        {"label": "Weights", "lane": .10, "width": .19}))
    return align_ranks(graph, code, {"q_nope": 2, "q_rope": 3, "k_rope": 3, "latent": 3, "qk_scores_1": 4})


def moe_dimensions(config):
    grouped = config["model_type"] != "qwen3_moe"
    return {"hidden": config["hidden_size"], "width": config["moe_intermediate_size"],
            "experts": config["n_routed_experts"] if grouped else config["num_experts"],
            "top_k": config["num_experts_per_tok"], "policy": "grouped-sigmoid" if grouped else "softmax",
            "groups": config.get("n_group", 1), "selected_groups": config.get("topk_group", 1),
            "normalize": config["norm_topk_prob"], "scaling": config.get("routed_scaling_factor", 1.0),
            "shared": config.get("n_shared_experts", 0)}


def packed_view(graph, code, indexes):
    return {"graph": graph, "display_graph": outputs_view(graph, indexes), "fx_code": code}


def generate():
    variants, bindings = {}, []
    for name in MOE_MODELS:
        _, config, _ = read_model(name)
        dims = moe_dimensions(config)
        key = hashlib.sha256(json.dumps(dims, sort_keys=True).encode()).hexdigest()[:12]
        if key not in variants:
            module = moe.build_moe(config, device="meta").eval()
            router = router_graph(module.router, dims["hidden"])
            full = moe_graph(module, dims["hidden"])
            variants[key] = {"id": key, "dimensions": dims,
                             "views": {"router": packed_view(*router, (1, 2)), "moe": packed_view(*full, (0,))}}
        bindings.append({"model": name, "variant": key,
                         "config_sha256": digest(ROOT / "data/models" / name / "config.json")})

    mla_models = []
    for name in MLA_MODELS:
        _, c, _ = read_model(name)
        hidden, heads, q_rank, kv_rank, dn, dr, dv = (c[k] for k in
            ("hidden_size", "num_attention_heads", "q_lora_rank", "kv_lora_rank",
             "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim"))
        inputs = (empty((1, 2, hidden)), empty((1, 2, dr)), empty((1, 2, dr)),
                  empty((1, 1, 2, 5)), empty((1, 1, 3, kv_rank)), empty((1, 1, 3, dr)))
        core_inputs = (empty((1, heads, 2, dn)), empty((1, heads, 2, dr)),
                       empty((1, 1, 5, kv_rank)), empty((1, 1, 5, dr)), empty((1, 1, 2, 5)))
        expanded = mla.build_mla(c, device="meta").eval()
        absorbed = mla.build_mla(c, mode="absorbed", device="meta").eval()
        mla_models.append({"model": name, "config_sha256": digest(ROOT / "data/models" / name / "config.json"),
                           "dimensions": {"hidden": hidden, "heads": heads, "q_rank": q_rank, "kv_rank": kv_rank,
                                          "nope_dim": dn, "rope_dim": dr, "value_dim": dv,
                                          "scale": expanded.core.scale,
                                          "cache_elements_per_token": kv_rank + dr,
                                          "expanded_kv_elements_per_token": heads * (dn + dr + dv)},
                           "views": {
                               "mla": packed_view(*mla_full_graph(expanded, inputs), (0,)),
                               "expanded": packed_view(*mla_core_graph(expanded.core, core_inputs), (0,)),
                               "absorbed": packed_view(*mla_core_graph(absorbed.core, core_inputs), (0,)),
                           }})
    return {"schema_version": 1, "scenario": {"batch": 1, "query_tokens": 2, "past_tokens": 3},
            "source_files": {Path(m.__file__).name: digest(m.__file__)
                             for m in (attention, decoder, fx_ir, mla, moe, primitives, sparse_catalog)},
            "compiler_sha256": digest(__file__), "moe_variants": list(variants.values()),
            "moe_bindings": bindings, "mla_models": mla_models}


if __name__ == "__main__":
    path = ROOT / "data/reference/sparse.json"
    path.write_text(json.dumps(generate(), indent=2) + "\n")
    print(path)
