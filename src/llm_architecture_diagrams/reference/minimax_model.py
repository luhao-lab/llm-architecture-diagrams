"""MiniMax-M2/M2.5 complete main text backbone (MTP excluded)."""
from __future__ import annotations

import torch
from torch import nn

from .attention_variants import GQAVariant
from .decoder import DecoderLayer, DecoderStack
from .model_zoo import SourceDecoderLM, KVLayout
from .primitives import RMSNorm, RotaryEmbedding, causal_mask
from .routing import build_routed_ffn


MODEL_IDS = ("minimax_m2", "minimax_m2_5")


class NormalizedProjection(nn.Module):
    """Normalize the entire Q/K projection width before splitting into heads.

    This is not independent per-head QKNorm. Compose with GQA's existing
    projection slots so all subsequent split/RoPE/cache/core math is reused.
    """

    def __init__(self, projection, norm):
        super().__init__()
        self.projection, self.norm = projection, norm

    def forward(self, x):
        return self.norm(self.projection(x))


def build_minimax_model(config, *, device=None, dtype=None):
    config = dict(config)
    if (config["model_type"] != "minimax_m2" or config["qk_norm_type"] != "per_layer"
            or not config["use_qk_norm"] or config["scoring_func"] != "sigmoid"
            or not config["use_routing_bias"] or config["shared_intermediate_size"] != 0
            or config.get("sliding_window") is not None or any(t != 1 for t in config["attn_type_list"])):
        raise ValueError("Only the reviewed full causal per-layer-norm MiniMax M2 main backbone is supported")
    # These omitted fields are pinned MiniMaxM2Config defaults, not guesses.
    config.setdefault("attention_dropout", 0.0)
    config.setdefault("router_jitter_noise", 0.0)
    hidden, depth, vocab = config["hidden_size"], config["num_hidden_layers"], config["vocab_size"]
    heads, kv_heads, dim = (config[k] for k in ("num_attention_heads", "num_key_value_heads", "head_dim"))
    rotary_dim, eps = config["rotary_dim"], config["rms_norm_eps"]
    if depth < 1 or len(config["attn_type_list"]) != depth or not 0 < rotary_dim <= dim or rotary_dim % 2:
        raise ValueError("Invalid layer schedule or partial RoPE dimension")
    if config.get("rope_scaling") is not None:
        raise ValueError("The reviewed M2/M2.5 uses unscaled partial RoPE")
    factory = {"device": device, "dtype": dtype}

    def layer():
        attention = GQAVariant(hidden, heads, kv_heads, dim, bias=False, dropout=config["attention_dropout"], **factory)
        attention.q_proj = NormalizedProjection(attention.q_proj, RMSNorm(heads * dim, eps, **factory))
        attention.k_proj = NormalizedProjection(attention.k_proj, RMSNorm(kv_heads * dim, eps, **factory))
        return DecoderLayer(attention=attention, ffn=build_routed_ffn(config, **factory),
                            attention_norm=RMSNorm(hidden, eps, **factory), ffn_norm=RMSNorm(hidden, eps, **factory))

    embedding = nn.Embedding(vocab, hidden, padding_idx=config.get("pad_token_id"), **factory)
    lm_head = nn.Linear(hidden, vocab, bias=False, **factory)
    if config["tie_word_embeddings"]:
        lm_head.weight = embedding.weight
    return SourceDecoderLM(embedding=embedding, rope=RotaryEmbedding(rotary_dim, config["rope_theta"], device=device),
                           stack=DecoderStack([layer() for _ in range(depth)]), final_norm=RMSNorm(hidden, eps, **factory),
                           lm_head=lm_head, owners=[KVLayout(f"layer.{i}", "kv", kv_heads, (dim, dim)) for i in range(depth)])


def reduced_config(raw, *, training=False):
    return dict(raw, hidden_size=24, num_attention_heads=4, num_key_value_heads=2,
                head_dim=8, rotary_dim=4, intermediate_size=16, num_local_experts=4,
                num_experts_per_tok=2, attn_type_list=[1, 1], num_hidden_layers=2, vocab_size=48,
                pad_token_id=None, attention_dropout=.15 if training else raw.get("attention_dropout", 0.0))


def _example(model):
    from .validation import read_model
    _, raw, _ = read_model(model)
    cfg = reduced_config(raw)
    ref = build_minimax_model(cfg).eval()
    ids = torch.randint(48, (2, 3))
    mask = causal_mask(ids, 2, ref.embedding.weight.dtype)
    pos = torch.arange(2, 5)[None]
    state = tuple(tuple(torch.zeros(s) for s in owner.shapes(2, 2)) for owner in ref.state_owners)
    return ref, (ids, pos, mask, state)


def example_minimax_m2():
    return _example("minimax_m2")


def example_minimax_m2_5():
    return _example("minimax_m2_5")


def example_minimax_attention():
    from .validation import read_model
    _, raw, _ = read_model("minimax_m2")
    ref = build_minimax_model(reduced_config(raw)).eval()
    layer = ref.stack.layers[0].attention
    x = torch.randn(2, 3, 24)
    cos, sin = ref.rope(x, torch.arange(2, 5)[None])
    return layer, (x, cos, sin, causal_mask(torch.zeros(2,3,dtype=torch.long), 2, x.dtype),
                   torch.randn(2, 2, 2, 8), torch.randn(2, 2, 2, 8))
