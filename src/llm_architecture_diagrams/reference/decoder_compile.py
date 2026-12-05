"""Compile real dense-decoder configurations from the shared executable modules."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import torch

from llm_architecture_diagrams.core.semantic_graph import canonical_graph
from llm_architecture_diagrams.paths import ROOT
from . import attention, catalog, decoder, fx_ir, primitives
from .catalog import DENSE_MODELS
from .validation import digest, read_model


def primary_output_view(graph):
    """Keep the traced computation of output zero; the complete graph keeps state outputs."""
    output = next(n["id"] for n in graph["nodes"] if n["id"].startswith("output_0_"))
    ancestors = {output}
    while True:
        prior = len(ancestors)
        ancestors.update(e["from"] for e in graph["edges"] if e["to"] in ancestors)
        if len(ancestors) == prior:
            break
    nodes = [copy.deepcopy(n) for n in graph["nodes"] if n["id"] in ancestors]
    edges = [copy.deepcopy(e) for e in graph["edges"] if e["from"] in ancestors and e["to"] in ancestors]
    return canonical_graph({"nodes": nodes, "edges": edges})


def styles(entries):
    return {name: {"label": label, "lane": lane, "width": width}
            for name, label, lane, width in entries}


def empty(shape, dtype=torch.float32):
    return torch.empty(*shape, device="meta", dtype=dtype)


def attention_graph(module, inputs):
    display = styles([
        ("x", "Hidden states", .44, .68),
        ("q_proj", "Q projection", .16, .19), ("k_proj", "K projection", .40, .19),
        ("v_proj", "V projection", .82, .14),
        ("split_heads", "Split Q heads", .16, .19), ("split_heads_1", "Split K heads", .40, .19),
        ("split_heads_2", "Split V heads", .82, .14),
        ("q_norm", "Q RMSNorm", .16, .18), ("k_norm", "K RMSNorm", .40, .18),
        ("cos", "cos", .55, .10), ("sin", "sin", .68, .10),
        ("apply_rotary_pair", "RoPE Q and K", .28, .43),
        ("getitem", "Rotated Q", .16, .19), ("getitem_1", "Rotated K", .40, .19),
        ("past_key", "Past K", .57, .14), ("past_value", "Past V", .96, .10),
        ("append_cache", "Append K cache", .40, .19), ("append_cache_1", "Append V cache", .82, .14),
        ("attention_mask", "Additive mask", .67, .17),
        ("core", "Shared AttentionCore", .44, .42),
        ("getitem_2", "Context", .44, .32), ("getitem_3", "Weights", .79, .18),
        ("merge_heads", "Merge heads", .44, .32), ("o_proj", "Output projection", .44, .32),
    ])
    # Place cache/position inputs at their actual consumer, rather than implying
    # additional computational dependencies. State outputs remain in complete IR.
    opts = dict(
        leaf_modules=(primitives.RMSNorm, attention.AttentionCore),
        leaf_operations=(attention.split_heads, primitives.apply_rotary_pair, attention.append_cache, attention.merge_heads),
        display=display,
        pin_inputs={"cos": "apply_rotary_pair", "sin": "apply_rotary_pair",
                    "past_key": "append_cache", "past_value": "append_cache_1",
                    "attention_mask": "core"},
        edge_display={("append_cache_1", "core"): {"route": "right", "from_port": "right", "to_port": "right"},
                      ("getitem", "core"): {"route": "left", "from_port": "left", "to_port": "left"}},
        output_display=({"label": "Attention output", "lane": .44, "width": .35},
                        {"label": "Attention weights", "lane": .15, "width": .20},
                        {"label": "Updated K", "lane": .70, "width": .16},
                        {"label": "Updated V", "lane": .88, "width": .16}),
    )
    return fx_ir.compile_fx(module, inputs, **opts)


def ffn_graph(module, x):
    return fx_ir.compile_fx(module, (x,), display=styles([
        ("x", "Hidden states", .5, .60),
        ("gate_proj", "Gate projection", .25, .38), ("up_proj", "Up projection", .75, .38),
        ("silu", "SiLU", .25, .38), ("mul", "Elementwise multiply", .50, .40),
        ("down_proj", "Down projection", .50, .45),
    ]), output_display=({"label": "FFN output", "lane": .50, "width": .45},))


def block_graph(module, inputs):
    display = styles([
        ("x", "Hidden states", .24, .40), ("attention_norm", "RMSNorm", .24, .38),
        ("cos", "cos", .49, .11), ("sin", "sin", .60, .10), ("attention_mask", "Mask", .71, .10),
        ("past_key", "Past K", .82, .10), ("past_value", "Past V", .93, .10),
        ("attention", "Shared GQA", .32, .53), ("getitem", "Attention output", .24, .38),
        ("getitem_2", "Updated K", .63, .18), ("getitem_3", "Updated V", .85, .18),
        ("add", "Residual add", .24, .38), ("ffn_norm", "RMSNorm", .24, .38),
        ("ffn", "SwiGLU", .24, .38), ("add_1", "Residual add", .24, .38),
    ])
    return fx_ir.compile_fx(module, inputs,
        leaf_modules=(primitives.RMSNorm, attention.GQA, decoder.SwiGLU), display=display,
        pin_inputs={name: "attention" for name in ("cos", "sin", "attention_mask", "past_key", "past_value")},
        edge_display={("x", "add"): {"kind": "residual", "route": "left"},
                      ("add", "add_1"): {"kind": "residual", "route": "left"}},
        output_display=({"label": "Decoder output", "lane": .24, "width": .40},
                        {"label": "Updated K", "lane": .63, "width": .18},
                        {"label": "Updated V", "lane": .85, "width": .18}))


def model_graph(module, inputs, config):
    display = styles([
        ("input_ids", "Token IDs", .22, .35), ("position_ids", "Position IDs", .83, .29),
        ("embedding", "Token embedding", .22, .35), ("rope", "RoPE factors", .83, .30),
        ("getitem", "cos", .75, .13), ("getitem_1", "sin", .91, .13),
        ("attention_mask", "Causal mask", .44, .16),
        ("caches", "Past layer KV", .60, .15),
        ("stack", f"DecoderStack × {config['num_hidden_layers']}", .22, .38),
        ("getitem_2", "Final hidden states", .22, .38), ("getitem_3", "Updated layer KV", .78, .34),
        ("final_norm", "Final RMSNorm", .22, .38), ("lm_head", "LM Head", .22, .38),
    ])
    if module.lm_head.weight is module.embedding.weight:
        display["lm_head"]["suffix"] = " · tied weights"
    return fx_ir.compile_fx(module, inputs,
        leaf_modules=(primitives.RotaryEmbedding, decoder.DecoderStack, primitives.RMSNorm), display=display,
        pin_inputs={"attention_mask": "stack", "caches": "stack"},
        edge_display={("embedding", "rope"): {"kind": "control", "label": "dtype"}},
        output_display=({"label": "Logits", "lane": .22, "width": .38},
                        {"label": "Updated layer KV", "lane": .78, "width": .34}))


def generate():
    models = []
    for name in DENSE_MODELS:
        _, config, _ = read_model(name)
        model = decoder.build_dense_decoder(config, device="meta").eval()
        layer = model.stack.layers[0]
        batch, tokens, past = 1, 2, 3
        hidden, heads, kv, dim = (config[k] for k in ("hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim"))
        x = empty((batch, tokens, hidden))
        factors = (empty((batch, tokens, dim)), empty((batch, tokens, dim)))
        mask = empty((batch, 1, tokens, past + tokens))
        pair = (empty((batch, kv, past, dim)), empty((batch, kv, past, dim)))
        inputs = (x, *factors, mask, *pair)
        ids = empty((batch, tokens), torch.long)
        positions = empty((batch, tokens), torch.long)
        compiled = {
            "gqa": attention_graph(layer.attention, inputs),
            "swiglu": ffn_graph(layer.ffn, x),
            "decoder_layer": block_graph(layer, inputs),
            "model": model_graph(model, (ids, positions, mask, tuple(pair for _ in model.stack.layers)), config),
        }
        views = {}
        for kind, (graph, code) in compiled.items():
            views[kind] = {"graph": graph, "display_graph": primary_output_view(graph), "fx_code": code}
        models.append({"model": name, "config_sha256": digest(ROOT / "data/models" / name / "config.json"),
                       "parameter_layers": len(model.stack.layers),
                       "tied_embeddings": model.embedding.weight is model.lm_head.weight,
                       "dimensions": {"hidden": hidden, "heads": heads, "kv_heads": kv, "head_dim": dim,
                                      "intermediate": config["intermediate_size"], "vocab": config["vocab_size"]},
                       "views": views})
    return {"schema_version": 1, "scenario": {"batch": 1, "query_tokens": 2, "past_tokens": 3},
            "source_files": {Path(module.__file__).name: digest(module.__file__)
                             for module in (attention, primitives, decoder, fx_ir, catalog)},
            "compiler_sha256": digest(__file__), "models": models}


if __name__ == "__main__":
    path = ROOT / "data/reference/decoder.json"
    path.write_text(json.dumps(generate(), indent=2) + "\n")
    print(path)
