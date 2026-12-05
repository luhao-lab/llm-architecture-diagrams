"""Reduced complete-model source parity, executing upstream Forward bodies.

The fixture adapters map the standard parameters to upstream's named or packed
parameters and supply the HF cache/output wrappers. No standard arithmetic is
called by the source Forward oracle.
"""
from __future__ import annotations

import ast
import copy
import math
from types import SimpleNamespace

import torch

from llm_architecture_diagrams.benchmarks.blind import source_functions
from . import model_zoo, sparse_validation
from .decoder_validation import all_logits, norm_callable, mlp_callable, SourceCache
from .moe import SparseMoE
from .validation import read_model, digest, mask_for


def reduced_config(raw):
    config = {**raw, "hidden_size": 24, "num_attention_heads": 4, "num_key_value_heads": 2,
              "head_dim": 8, "intermediate_size": 40, "moe_intermediate_size": 12,
              "num_hidden_layers": 3, "vocab_size": 40, "pad_token_id": None}
    if raw["model_type"] == "qwen3_moe":
        config.update(num_experts=4, num_experts_per_tok=2)
    else:
        config.update(n_routed_experts=4, num_experts_per_tok=2, first_k_dense_replace=1)
        if raw["model_type"] == "deepseek_v3":
            config.update(num_key_value_heads=4, n_group=2, topk_group=1,
                          q_lora_rank=12, kv_lora_rank=5, qk_nope_head_dim=6,
                          qk_rope_head_dim=8, v_head_dim=5)
    return config


def load_oracle(model):
    record, config, src = read_model(model)
    prefix = {"qwen3_moe": "Qwen3Moe", "deepseek_v3": "DeepseekV3", "glm4_moe": "Glm4Moe"}[config["model_type"]]
    methods = {(prefix + "Attention", "forward"): "source_attention",
               (prefix + "RMSNorm", "forward"): "source_norm",
               (prefix + "MLP", "forward"): "source_mlp",
               (prefix + "DecoderLayer", "forward"): "source_layer",
               (prefix + "Model", "forward"): "source_model",
               (prefix + "ForCausalLM", "forward"): "source_lm",
               (prefix + "RotaryEmbedding", "forward"): "source_rope",
               (prefix + "RotaryEmbedding", "compute_default_rope_parameters"): "source_default_rope"}
    oracle = source_functions(src.name, {"repeat_kv", "eager_attention_forward", "rotate_half", "apply_rotary_pos_emb"},
                              methods, sha256=record["source_sha256"])
    oracle.update(
        ALL_ATTENTION_FUNCTIONS=SimpleNamespace(get_interface=lambda _, eager: eager),
        MoeModelOutputWithPast=lambda **kw: SimpleNamespace(**kw, hidden_states=None, attentions=None, router_logits=None),
        MoeCausalLMOutputWithPast=SimpleNamespace, create_causal_mask=lambda **kw: kw["attention_mask"],
        slice_logits_to_keep=all_logits,
    )
    moe_oracle, _ = sparse_validation.load_moe_oracle(model)
    mla_oracle = None
    if config["model_type"] == "deepseek_v3":
        mla_oracle, _ = sparse_validation.load_mla_oracle(model)
    return oracle, moe_oracle, mla_oracle, config


def upstream_rope(oracle, config):
    parameters = {"rope_theta": config["rope_theta"], **(config.get("rope_scaling") or {})}
    kind = config["model_type"]
    if kind == "glm4_moe":
        parameters["partial_rotary_factor"] = config["partial_rotary_factor"]
    d = config.get("qk_rope_head_dim", config["head_dim"]) if kind == "deepseek_v3" else config["head_dim"]
    # DeepSeek config sets head_dim=qk_rope_head_dim in its post-init.
    view = SimpleNamespace(rope_parameters=parameters, head_dim=d,
                           hidden_size=config["hidden_size"], num_attention_heads=config["num_attention_heads"],
                           standardize_rope_params=lambda: None)
    if kind == "deepseek_v3":
        path = sparse_validation.ROPE_SOURCE
        if digest(path) != sparse_validation.ROPE_SHA:
            raise ValueError("Pinned YaRN source digest mismatch")
        tree = ast.parse(path.read_text())
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name in {"_compute_yarn_parameters", "yarn_get_mscale"}]
        for function in functions:
            function.returns = None
            for arg in ast.walk(function.args):
                if isinstance(arg, ast.arg):
                    arg.annotation = None
        ns = {"torch": torch, "math": math}
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), ns)
        freq, scale = ns["_compute_yarn_parameters"](view)
    else:
        freq, scale = oracle["source_default_rope"](view)
    return SimpleNamespace(inv_freq=freq, attention_scaling=scale)


class LayerCache:
    def __init__(self, global_cache, slot):
        self.cache, self.slot = global_cache, slot

    def update(self, key, value, layer_idx, **kwargs):
        return self.cache.update(key, value, self.slot, **kwargs)


def source_layer(oracle, moe_oracle, mla_oracle, layer, index, kind):
    a = layer.attention
    if kind == "deepseek_v3":
        def call_attention(*, hidden_states, position_embeddings, attention_mask, cache, **kwargs):
            return sparse_validation.run_mla_source(mla_oracle, a, hidden_states,
                                                   position_embeddings, attention_mask, LayerCache(cache, index))
    else:
        attention_view = SimpleNamespace(q_proj=a.q_proj, k_proj=a.k_proj, v_proj=a.v_proj, o_proj=a.o_proj,
                               head_dim=a.head_dim, num_key_value_groups=a.core.groups,
                               scaling=a.core.scale, attention_dropout=a.core.dropout, training=a.training,
                               layer_idx=index, sliding_window=None, config=SimpleNamespace(_attn_implementation="eager"),
                               use_qk_norm=a.q_norm is not None)
        if a.q_norm is not None:
            attention_view.q_norm = norm_callable(oracle, a.q_norm)
            attention_view.k_norm = norm_callable(oracle, a.k_norm)
        def call_attention(**kwargs):
            return oracle["source_attention"](attention_view, **kwargs)
    ffn = layer.ffn
    ffn_call = ((lambda x: sparse_validation.oracle_moe(moe_oracle, ffn, x))
                if isinstance(ffn, SparseMoE) else mlp_callable(oracle, ffn))
    view = SimpleNamespace(self_attn=call_attention,
                           input_layernorm=norm_callable(oracle, layer.attention_norm),
                           post_attention_layernorm=norm_callable(oracle, layer.ffn_norm), mlp=ffn_call)
    return lambda *args, **kwargs: oracle["source_layer"](view, *args, **kwargs)


def source_run(oracle, moe_oracle, mla_oracle, source, config, ids, mask, cache):
    rope = upstream_rope(oracle, config)
    layers = [source_layer(oracle, moe_oracle, mla_oracle, layer, i, config["model_type"])
              for i, layer in enumerate(source.stack.layers)]
    view = SimpleNamespace(embed_tokens=source.embedding, layers=layers, norm=norm_callable(oracle, source.final_norm),
                           rotary_emb=lambda *a, **kw: oracle["source_rope"](rope, *a, **kw),
                           config=SimpleNamespace(num_hidden_layers=len(layers), sliding_window=None))
    lm = SimpleNamespace(model=lambda **kw: oracle["source_model"](view, **kw), lm_head=source.lm_head,
                         config=SimpleNamespace(output_router_logits=False))
    return oracle["source_lm"](lm, input_ids=ids, attention_mask=mask, cache=cache, use_cache=True).logits


def compare(x, y, *, bf16=False):
    assert x.shape == y.shape
    torch.testing.assert_close(x, y, rtol=.016 if bf16 else 3e-5, atol=.015 if bf16 else 3e-5)
    return float((x.float() - y.float()).abs().max())


def check_model(model, dtype=torch.float32, mode="expanded", *, mixed_schedule=False):
    oracle, mo, ml, raw = load_oracle(model)
    config = reduced_config(raw)
    if mixed_schedule:
        config.update(mlp_only_layers=[1], decoder_sparse_step=1)
    torch.manual_seed(657)
    actual = model_zoo.build_source_decoder(config, dtype=dtype, mla_mode=mode).eval()
    source = copy.deepcopy(actual)
    bf16 = dtype == torch.bfloat16
    ids = torch.randint(config["vocab_size"], (2, 5))
    source_rope = upstream_rope(oracle, config)
    errors = [compare(actual.rope.inv_freq, source_rope.inv_freq)]
    owner = actual.state_owners
    if raw["model_type"] == "deepseek_v3":
        errors.extend(abs(layer.attention.core.scale - sparse_validation.pinned_yarn_scale(
            config, config["qk_nope_head_dim"] + config["qk_rope_head_dim"])) for layer in actual.stack.layers)
    else:
        errors.extend(abs(layer.attention.core.scale - config["head_dim"] ** -.5)
                      for layer in actual.stack.layers)
    expected_moe = ([True, False, True] if mixed_schedule else [True] * 3) if raw["model_type"] == "qwen3_moe" else [False, True, True]
    assert [isinstance(layer.ffn, SparseMoE) for layer in actual.stack.layers] == expected_moe
    old = tuple(tuple(torch.empty(*s, dtype=dtype) for s in entry.shapes(ids.shape[0], 0))
                for entry in owner)
    cache = SourceCache(old)
    theirs = source_run(oracle, mo, ml, source, config, ids, mask_for(ids.shape[0], ids.shape[1], 0).to(dtype), cache)
    ours, state = actual.forward_tokens(ids)
    errors.append(compare(ours, theirs, bf16=bf16))
    errors.extend(compare(a, b, bf16=bf16) for pair, expected in zip(state, cache.pairs)
                  for a, b in zip(pair, expected))
    if not bf16:
        ours.square().mean().backward()
        theirs.square().mean().backward()
        for (n, a), (m, b) in zip(actual.named_parameters(), source.named_parameters()):
            if n != m:
                raise ValueError("Source/reference parameter maps differ")
            errors.append(compare(a.grad if a.grad is not None else torch.zeros_like(a),
                                  b.grad if b.grad is not None else torch.zeros_like(b)))
    with torch.no_grad():
        source_cache = SourceCache(old)
        ours_chunks, source_chunks = [], []
        state = None
        past = 0
        for chunk in (ids[:, :2], ids[:, 2:4], ids[:, 4:]):
            ref, state = actual.forward_tokens(chunk, state)
            out = source_run(oracle, mo, ml, source, config, chunk, mask_for(chunk.shape[0], chunk.shape[1], past).to(dtype), source_cache)
            past += chunk.shape[-1]
            errors.append(compare(ref, out, bf16=bf16))
            errors.extend(compare(a, b, bf16=bf16) for pair, expected in zip(state, source_cache.pairs)
                          for a, b in zip(pair, expected))
            ours_chunks.append(ref)
            source_chunks.append(out)
        errors.extend([compare(torch.cat(ours_chunks, 1), ours.detach(), bf16=bf16),
                       compare(torch.cat(source_chunks, 1), theirs.detach(), bf16=bf16)])
    return max(errors)
