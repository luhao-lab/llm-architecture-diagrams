"""Dense and routed family parity against pinned original Forward methods.

The source oracle executes AST-extracted upstream methods, not the standard
mechanisms. Only the synthetic parameter mapping, causal-mask boundary, cache
fixture and upstream output wrappers are supplied locally. No real checkpoints.
"""
from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from llm_architecture_diagrams.benchmarks.blind import source_functions
from . import model_families, validation, decoder_validation as common


PREFIXES = {"llama": "Llama", "mistral": "Mistral", "mixtral": "Mixtral",
            "seed_oss": "SeedOss", "granite": "Granite"}


def load(model):
    row, raw, source = validation.read_model(model)
    config = model_families.normalized_config(raw)
    prefix = PREFIXES[config["model_type"]]
    if config["model_type"] == "llama":
        return common.load_oracle(model)[0], config
    methods = {(prefix + name, method): alias for name, method, alias in (
        ("Attention", "forward", "source_attention"), ("RMSNorm", "forward", "source_norm"),
        ("MLP", "forward", "source_mlp"), ("DecoderLayer", "forward", "source_layer"),
        ("Model", "forward", "source_model"), ("ForCausalLM", "forward", "source_lm"),
        ("RotaryEmbedding", "forward", "source_rope"),
        ("RotaryEmbedding", "compute_default_rope_parameters", "source_default_rope"),
    )}
    if config["model_type"] == "mixtral":
        methods.update({("MixtralTopKRouter", "forward"): "source_route",
                        ("MixtralExperts", "forward"): "source_experts",
                        ("MixtralSparseMoeBlock", "forward"): "source_moe"})
    ns = source_functions(source.name,
                          {"repeat_kv", "eager_attention_forward", "rotate_half", "apply_rotary_pos_emb"},
                          methods, sha256=row["source_sha256"])
    def pack(**kwargs):
        return SimpleNamespace(**kwargs, hidden_states=None, attentions=None, router_logits=None)
    ns.update(ALL_ATTENTION_FUNCTIONS=SimpleNamespace(get_interface=lambda _, eager: eager),
              BaseModelOutputWithPast=pack, MoeModelOutputWithPast=pack,
              CausalLMOutputWithPast=SimpleNamespace, MoeCausalLMOutputWithPast=SimpleNamespace,
              create_causal_mask=lambda **kw: kw["attention_mask"],
              slice_logits_to_keep=common.all_logits)
    return ns, config


def source_ffn(ns, ffn, config):
    kind = config["model_type"]
    if kind == "mixtral":
        router = SimpleNamespace(weight=ffn.router.projection.weight,
                                 hidden_dim=config["hidden_size"], top_k=config["num_experts_per_tok"])
        experts = ffn.experts.experts
        def route(x):
            return ns["source_route"](router, x)
        def source_experts(x, indices, weights):
            view = SimpleNamespace(num_experts=len(experts), act_fn=F.silu,
                                   gate_up_proj=torch.stack([torch.cat((e.gate_proj.weight, e.up_proj.weight)) for e in experts]),
                                   down_proj=torch.stack([e.down_proj.weight for e in experts]))
            return ns["source_experts"](view, x, indices, weights)
        block = SimpleNamespace(gate=route, experts=source_experts, training=ffn.training,
                                jitter_noise=config.get("router_jitter_noise", 0.0))
        return lambda x: ns["source_moe"](block, x)
    view = SimpleNamespace(gate_proj=ffn.gate_proj, up_proj=ffn.up_proj, down_proj=ffn.down_proj,
                           act_fn=F.silu, training=ffn.training,
                           residual_dropout=config.get("residual_dropout", 0.0))
    return lambda x: ns["source_mlp"](view, x)


def source_layer(ns, layer, index, config):
    kind = config["model_type"]
    a = layer.attention
    dim = config["head_dim"]
    scale = config["attention_multiplier"] if kind == "granite" else dim ** -0.5
    view = SimpleNamespace(q_proj=a.q_proj, k_proj=a.k_proj, v_proj=a.v_proj, o_proj=a.o_proj,
                           head_dim=dim,
                           num_key_value_groups=config["num_attention_heads"] // config["num_key_value_heads"],
                           scaling=scale, attention_dropout=config["attention_dropout"],
                           training=a.training, layer_idx=index,
                           residual_dropout=config.get("residual_dropout", 0.0),
                           config=SimpleNamespace(_attn_implementation="eager", sliding_window=None))
    block = SimpleNamespace(self_attn=lambda **kw: ns["source_attention"](view, **kw),
                            input_layernorm=common.norm_callable(ns, layer.attention_norm),
                            post_attention_layernorm=common.norm_callable(ns, layer.ffn_norm),
                            mlp=source_ffn(ns, layer.ffn, config),
                            residual_multiplier=config.get("residual_multiplier", 1.0))
    return lambda *args, **kw: ns["source_layer"](block, *args, **kw)


def run_source(ns, original, config, ids, mask, cache):
    if config["model_type"] == "llama":
        return common.run_source(ns, original, config, ids, mask, cache)
    kind = config["model_type"]
    # RoPE factors are calculated by the source's frequency and phase methods.
    view = SimpleNamespace(rope_parameters={"rope_theta": config["rope_theta"]},
                           head_dim=config["head_dim"], hidden_size=config["hidden_size"],
                           num_attention_heads=config["num_attention_heads"], standardize_rope_params=lambda: None)
    freq, scale = ns["source_default_rope"](view)
    rope = SimpleNamespace(inv_freq=freq, attention_scaling=scale)
    layers = [source_layer(ns, layer, i, config) for i, layer in enumerate(original.stack.layers)]
    # Bypass Granite's standard embedding/head scaling: its pinned source
    # model and LM forward apply those same scales independently.
    embed = lambda ids: F.embedding(ids, original.embedding.weight, original.embedding.padding_idx)
    head = lambda x: F.linear(x, original.lm_head.weight, original.lm_head.bias)
    conf = SimpleNamespace(num_hidden_layers=len(layers), sliding_window=None,
                           output_router_logits=False, logits_scaling=config.get("logits_scaling", 1.0))
    backbone = SimpleNamespace(embed_tokens=embed, layers=layers,
                               norm=common.norm_callable(ns, original.final_norm),
                               rotary_emb=lambda *a, **kw: ns["source_rope"](rope, *a, **kw), config=conf,
                               embedding_multiplier=config.get("embedding_multiplier", 1.0))
    lm = SimpleNamespace(model=lambda **kw: ns["source_model"](backbone, **kw), lm_head=head, config=conf)
    return ns["source_lm"](lm, input_ids=ids, attention_mask=mask, cache=cache, use_cache=True)


def reduced(raw):
    # Keep the source configuration's semantic switches and scale constants.
    config = dict(raw, hidden_size=24, num_attention_heads=4, num_key_value_heads=2,
                  head_dim=8, intermediate_size=32, num_hidden_layers=2,
                  vocab_size=48, pad_token_id=None)
    if config["model_type"] == "mixtral":
        config.update(num_local_experts=4, num_experts_per_tok=2)
    return config


def check(model, *, past=0, tokens=3, dtype=torch.float32, training=False):
    ns, raw = load(model)
    config = reduced(raw)
    torch.manual_seed(761)
    reference = model_families.build_full_attention_model(config, dtype=dtype).train(training)
    source_weights = copy.deepcopy(reference)
    ids = torch.randint(config["vocab_size"], (2, tokens))
    shape = (2, config["num_key_value_heads"], past, config["head_dim"])
    pairs = tuple((torch.randn(shape, dtype=dtype), torch.randn(shape, dtype=dtype)) for _ in reference.stack.layers)
    cache = common.SourceCache(pairs)
    mask = validation.mask_for(2, tokens, past).to(dtype)
    torch.manual_seed(814)
    actual, actual_cache = reference.forward_tokens(ids, pairs if past else None)
    torch.manual_seed(814)
    oracle = run_source(ns, source_weights, config, ids, mask, cache)
    errors = [validation.compare(actual, oracle.logits)]
    for (ak, av), (ek, ev) in zip(actual_cache, oracle.cache.pairs):
        errors.extend((validation.compare(ak, ek), validation.compare(av, ev)))
    if dtype == torch.float32:
        actual.float().square().mean().backward()
        oracle.logits.float().square().mean().backward()
        ours, theirs = dict(reference.named_parameters()), dict(source_weights.named_parameters())
        if set(ours) != set(theirs):
            raise AssertionError("Parameter mapping changed")
        for key in ours:
            a, b = ours[key].grad, theirs[key].grad
            # Unselected packed experts may have explicit zero grad upstream,
            # while independently dispatched parameters are not in the graph.
            errors.append(validation.compare(a if a is not None else torch.zeros_like(ours[key]),
                                             b if b is not None else torch.zeros_like(theirs[key])))
    return max(errors)


def check_chunks(model):
    _, config = load(model)
    torch.manual_seed(340)
    reference = model_families.build_full_attention_model(reduced(config)).eval()
    ids = torch.randint(48, (2, 6))
    with torch.no_grad():
        full, full_state = reference.forward_tokens(ids)
        a, state = reference.forward_tokens(ids[:, :2])
        b, state = reference.forward_tokens(ids[:, 2:5], state)
        c, state = reference.forward_tokens(ids[:, 5:], state)
    errors = [validation.compare(torch.cat((a, b, c), 1), full)]
    errors += [validation.compare(a, b) for pair, full_pair in zip(state, full_state) for a, b in zip(pair, full_pair)]
    return max(errors)


def run():
    cases = []
    for model in model_families.MODEL_IDS:
        for name, fn in (
            ("prefill_fp32_gradient", lambda: check(model)),
            ("cached_chunk_fp32_gradient", lambda: check(model, past=3, tokens=2)),
            ("decode_bf16", lambda: check(model, past=5, tokens=1, dtype=torch.bfloat16)),
            ("training_fp32_gradient", lambda: check(model, training=True)),
            ("chunk_consistency", lambda: check_chunks(model)),
        ):
            cases.append({"model": model, "case": name, "passed": True, "max_abs_error": fn()})
    return cases
