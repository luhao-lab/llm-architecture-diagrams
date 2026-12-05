"""Execute pinned Qwen hybrid layer/model/LM Forward with matched weights."""
from __future__ import annotations

import copy
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from llm_architecture_diagrams.benchmarks.blind import source_functions
from . import hybrid_model, recurrent_validation, sparse_validation
from .decoder_validation import all_logits
from .moe import SparseMoE
from .model_validation import compare
from .validation import read_model, mask_for


def reduced_config(raw):
    raw = raw.get("text_config", raw)
    c = {**raw, "hidden_size": 20, "num_hidden_layers": 4, "vocab_size": 40, "pad_token_id": None,
         "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
         "linear_num_key_heads": 2, "linear_num_value_heads": 4,
         "linear_key_head_dim": 3, "linear_value_head_dim": 4,
         "linear_conv_kernel_dim": 4, "layer_types": ["linear_attention"] * 3 + ["full_attention"]}
    if c["model_type"] == "qwen3_5_moe_text":
        c.update(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=12, shared_expert_intermediate_size=10)
    else:
        c["intermediate_size"] = 32
    c.setdefault("output_gate_type", None)
    c.setdefault("tie_word_embeddings", False)
    return c


class HybridCache:
    """One caller-owned cache slot per layer; source cache adapter only."""
    def __init__(self, count):
        self.recurrent = [recurrent_validation._Cache() for _ in range(count)]
        self.kv = [(None, None)] * count

    def update(self, key, value, layer_idx, **kwargs):
        old_k, old_v = self.kv[layer_idx]
        if old_k is not None:
            key, value = torch.cat((old_k, key), dim=2), torch.cat((old_v, value), dim=2)
        self.kv[layer_idx] = (key, value)
        return key, value

    def get_seq_length(self):
        return next((p[0].shape[2] for p in self.kv if p[0] is not None), 0)

    def get_conv_state(self, i, *args, **kwargs):
        return self.recurrent[i].get_conv_state(*args, **kwargs)

    def update_conv_state(self, x, i, *args, **kwargs):
        return self.recurrent[i].update_conv_state(x, *args, **kwargs)

    def increase_count(self, i, *args, **kwargs):
        return self.recurrent[i].increase_count(*args, **kwargs)

    def is_recording_past(self, i, *args, **kwargs):
        return self.recurrent[i].is_recording_past(*args, **kwargs)

    def get_recurrent_state(self, i, *args, **kwargs):
        return self.recurrent[i].get_recurrent_state(*args, **kwargs)

    def get_recurrent_states_to_keep(self, i, *args, **kwargs):
        return self.recurrent[i].get_recurrent_states_to_keep(*args, **kwargs)

    def update_recurrent_state(self, state, i, *args, **kwargs):
        return self.recurrent[i].update_recurrent_state(state, *args, **kwargs)

    def pairs(self, layouts):
        return tuple(self.kv[i] if isinstance(layout, hybrid_model.KVLayout)
                     else (self.recurrent[i].conv, self.recurrent[i].state) for i, layout in enumerate(layouts))


def upstream(model):
    record, raw, source = read_model(model)
    c = reduced_config(raw)
    moe = c["model_type"] == "qwen3_5_moe_text"
    prefix = "Qwen3_5Moe" if moe else "Qwen3_5"
    methods = {
        (prefix + "RMSNorm", "_norm"): "source_unscaled",
        (prefix + "RMSNorm", "forward"): "source_norm",
        (prefix + "Attention", "forward"): "source_attention",
        (prefix + "MLP", "forward"): "source_mlp",
        (prefix + "DecoderLayer", "forward"): "source_block",
        (prefix + "TextModel", "forward"): "source_model",
        (prefix + "ForCausalLM", "forward"): "source_lm",
        (prefix + "TextRotaryEmbedding", "forward"): "source_rope",
        (prefix + "TextRotaryEmbedding", "compute_default_rope_parameters"): "source_freq",
        (prefix + "TextRotaryEmbedding", "recomposition_frequencies"): "source_recompose",
    }
    if moe:
        methods.update({(prefix + "TopKRouter", "forward"): "source_router",
                        (prefix + "Experts", "forward"): "source_experts",
                        (prefix + "SparseMoeBlock", "forward"): "source_moe"})
    ns = source_functions(source.name, {"repeat_kv", "rotate_half", "eager_attention_forward", "apply_rotary_pos_emb"},
                          methods, sha256=record["source_sha256"])
    model_out = lambda **kw: SimpleNamespace(**kw, hidden_states=None, attentions=None, router_logits=None)
    ns.update(ALL_ATTENTION_FUNCTIONS=SimpleNamespace(get_interface=lambda _, eager: eager),
              MoeModelOutputWithPast=model_out, BaseModelOutputWithPast=model_out, MoeCausalLMOutputWithPast=SimpleNamespace,
              CausalLMOutputWithPast=SimpleNamespace, slice_logits_to_keep=all_logits)
    return ns, c


def upstream_norm(ns, ref):
    view = SimpleNamespace(weight=ref.weight, eps=ref.eps)
    view._norm = lambda x: ns["source_unscaled"](view, x)
    return lambda x: ns["source_norm"](view, x)


def upstream_mlp(ns, ref):
    fixture = SimpleNamespace(gate_proj=ref.gate_proj, up_proj=ref.up_proj, down_proj=ref.down_proj, act_fn=F.silu)
    return lambda x: ns["source_mlp"](fixture, x)


def upstream_moe(ns, ref, x):
    router = sparse_validation.oracle_router(ns, ref.router)
    experts = sparse_validation.oracle_experts(ns, ref.experts)
    fixture = SimpleNamespace(gate=router, experts=experts, shared_expert=upstream_mlp(ns, ref.shared.expert),
                              shared_expert_gate=ref.shared.gate)
    return ns["source_moe"](fixture, x)


def source_run(ns, source, config, ids, past, cache=None):
    rope_cfg = config["rope_parameters"]
    freq, scaling = ns["source_freq"](SimpleNamespace(rope_parameters=rope_cfg, head_dim=config["head_dim"],
                                                     hidden_size=config["hidden_size"], num_attention_heads=config["num_attention_heads"]))
    rope = SimpleNamespace(inv_freq=freq, attention_scaling=scaling, mrope_section=rope_cfg["mrope_section"])
    rope.recomposition_frequencies = lambda x: ns["source_recompose"](rope, x)
    layers = []
    for i, layer in enumerate(source.stack.layers):
        kind = config["layer_types"][i]
        ffn, mixer = layer.ffn, layer.attention
        if kind == "linear_attention":
            attn, linear = None, mixer.gdn
        else:
            a = SimpleNamespace(q_proj=mixer.q_proj, k_proj=mixer.k_proj, v_proj=mixer.v_proj, o_proj=mixer.o_proj,
                                q_norm=upstream_norm(ns, mixer.q_norm), k_norm=upstream_norm(ns, mixer.k_norm),
                                head_dim=config["head_dim"], num_key_value_groups=config["num_attention_heads"] // config["num_key_value_heads"],
                                layer_idx=i, attention_dropout=config["attention_dropout"], scaling=config["head_dim"] ** -.5,
                                training=source.training, config=SimpleNamespace(_attn_implementation="eager"))
            attn = lambda a=a, **kw: ns["source_attention"](a, **kw)
            linear = None
        ffn_call = ((lambda x, ffn=ffn: upstream_moe(ns, ffn, x)) if isinstance(ffn, SparseMoE) else upstream_mlp(ns, ffn))
        view = SimpleNamespace(block_type=kind, self_attn=attn, linear_attn=linear,
                               input_layernorm=upstream_norm(ns, layer.attention_norm),
                               post_attention_layernorm=upstream_norm(ns, layer.ffn_norm), mlp=ffn_call)
        layers.append(lambda *args, view=view, **kwargs: ns["source_block"](view, *args, **kwargs))
    model_view = SimpleNamespace(embed_tokens=source.embedding, layers=layers, norm=upstream_norm(ns, source.final_norm),
                                 config=SimpleNamespace(num_hidden_layers=len(layers), layer_types=config["layer_types"]),
                                 rotary_emb=lambda x, p: ns["source_rope"](rope, x, p))
    lm = SimpleNamespace(model=lambda **kw: ns["source_model"](model_view, **kw), lm_head=source.lm_head,
                         config=SimpleNamespace(output_router_logits=False))
    mask = mask_for(ids.shape[0], ids.shape[1], past).to(source.embedding.weight.dtype)
    return ns["source_lm"](lm, input_ids=ids, cache=cache, use_cache=cache is not None,
                           position_ids=torch.arange(past, past + ids.shape[1])[None].expand(ids.shape[0], -1),
                           attention_mask={"full_attention": mask, "linear_attention": None}).logits


def check_hybrid(model, dtype=torch.float32):
    ns, config = upstream(model)
    torch.manual_seed(842)
    reference = hybrid_model.build_hybrid_decoder(config, dtype=dtype).eval()
    source = copy.deepcopy(reference)
    gdn_cls, _, _ = recurrent_validation.load_oracle(model)
    for i, layer in enumerate(source.stack.layers):
        if isinstance(layer.attention, hybrid_model.GDNDecoderMixer):
            original = gdn_cls(SimpleNamespace(**config), i).to(dtype=dtype)
            original.load_state_dict(layer.attention.gdn.state_dict())
            layer.attention.gdn = original
    source.eval()
    ids = torch.randint(config["vocab_size"], (2, 5))
    low_precision = dtype == torch.bfloat16
    errors = []
    ours, _ = reference.forward_tokens(ids)
    theirs = source_run(ns, source, config, ids, 0)
    metric = lambda a, b: recurrent_validation.error(a, b, low_precision=low_precision)
    errors.append(metric(ours, theirs))
    if not low_precision:
        ours.square().mean().backward()
        theirs.square().mean().backward()
        src_parameters = dict(source.named_parameters())
        for name, p in reference.named_parameters():
            q = src_parameters[name]
            errors.append(metric(p.grad if p.grad is not None else torch.zeros_like(p),
                                 q.grad if q.grad is not None else torch.zeros_like(q)))
    with torch.no_grad():
        cache = HybridCache(len(reference.layouts))
        source_full = source_run(ns, source, config, ids, 0, cache)
        actual_full, full_state = reference.forward_tokens(ids)
        errors.append(metric(actual_full, source_full))
        errors.append(metric(full_state, cache.pairs(reference.layouts)))
        cache, state = HybridCache(len(reference.layouts)), None
        outputs, past = [], 0
        for chunk in (ids[:, :2], ids[:, 2:4], ids[:, 4:]):
            actual, state = reference.forward_tokens(chunk, state)
            expected = source_run(ns, source, config, chunk, past, cache)
            past += chunk.shape[-1]
            errors.extend((metric(actual, expected), metric(state, cache.pairs(reference.layouts))))
            outputs.append(actual)
        errors.extend((metric(torch.cat(outputs, 1), actual_full), metric(state, full_state)))
    return max(errors)
