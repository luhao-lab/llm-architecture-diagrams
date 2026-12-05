"""Complete GPT-OSS text decoder assembled from shared standard mechanisms.

Masks select full attention versus sliding attention by layer. The returned
KV state is logical full-prefix state (including all old keys/values at a
sliding layer), not a serving ring buffer. The reference returns all logits
and omits auxiliary router/language-model losses and MXFP4 fused kernels.
"""
from __future__ import annotations

import torch
from torch import nn

from .attention_variants import (build_gqa_variant, causal_window_mask,
                                 FullPrecisionRMSNorm)
from .decoder import DecoderLayer, DecoderStack
from .model_zoo import KVLayout, SourceDecoderLM, YarnRotaryEmbedding
from .routing import build_routed_ffn


MODEL_IDS = ("gpt_oss_20b", "gpt_oss_120b")


class HalfYarnRotaryEmbedding(YarnRotaryEmbedding):
    """Reuse shared YaRN frequencies, emit one cos/sin factor per pair."""

    def forward(self, x, position_ids):
        phase = position_ids[..., None].float() * self.inv_freq.float()
        return (phase.cos() * self.scale).to(x.dtype), (phase.sin() * self.scale).to(x.dtype)


class WindowDecoderStack(DecoderStack):
    """Independently parameterized blocks with an explicit attention-mask map."""

    def __init__(self, layers, layer_types):
        super().__init__(layers)
        self.layer_types = tuple(layer_types)
        if len(self.layers) != len(self.layer_types) or any(
            kind not in ("sliding_attention", "full_attention") for kind in self.layer_types
        ):
            raise ValueError("Each layer must declare a supported attention type")

    def forward(self, x, cos, sin, attention_mask, caches):
        if len(caches) != len(self.layers):
            raise ValueError("Each layer requires a KV state pair")
        new_caches = []
        for index, layer in enumerate(self.layers):
            past_key, past_value = caches[index]
            mask = attention_mask[self.layer_types[index]]
            x, key, value = layer(x, cos, sin, mask, past_key, past_value)
            new_caches.append((key, value))
        return x, tuple(new_caches)


class GptOssDecoderLM(SourceDecoderLM):
    """All-logits causal convenience path for unpadded contiguous input IDs."""

    def __init__(self, *, window_size, **modules):
        super().__init__(**modules)
        if window_size < 1:
            raise ValueError("Sliding window must be positive")
        self.window_size = window_size

    def forward_tokens(self, input_ids, caches=None):
        batch, tokens = input_ids.shape
        if caches is None:
            caches = tuple((None, None) for _ in self.state_owners)
            past = 0
        else:
            if len(caches) != len(self.state_owners):
                raise ValueError("Incorrect number of state slots")
            lengths = {pair[0].shape[2] for pair in caches}
            if len(lengths) != 1:
                raise ValueError("All logical layers cover the same prefix")
            past = next(iter(lengths))
            for owner, pair in zip(self.state_owners, caches):
                if tuple(tuple(t.shape) for t in pair) != owner.shapes(batch, past):
                    raise ValueError(f"State shape mismatch for {owner.name}")
                if any(t.device != input_ids.device or t.dtype != self.embedding.weight.dtype for t in pair):
                    raise ValueError(f"State dtype/device mismatch for {owner.name}")
        positions = torch.arange(past, past + tokens, device=input_ids.device).unsqueeze(0)
        factory = dict(device=input_ids.device, dtype=self.embedding.weight.dtype)
        masks = {
            "full_attention": causal_window_mask(batch, tokens, past, **factory),
            "sliding_attention": causal_window_mask(batch, tokens, past, window_size=self.window_size, **factory),
        }
        return self(input_ids, positions, masks, caches)


def build_gpt_oss_model(config, *, device=None, dtype=None):
    """Compose the reviewed GPT-OSS dense-weights logical inference graph."""
    if config["model_type"] != "gpt_oss" or config["hidden_act"] != "silu":
        raise ValueError("Expected GPT-OSS text config with SiLU-family expert activation")
    rope_config = config.get("rope_parameters", config.get("rope_scaling")) or {}
    if rope_config.get("rope_type") != "yarn":
        raise ValueError("Only the reviewed YaRN GPT-OSS config is supported")
    hidden, depth, vocab = (config[k] for k in ("hidden_size", "num_hidden_layers", "vocab_size"))
    heads, kv_heads, dim = (config[k] for k in ("num_attention_heads", "num_key_value_heads", "head_dim"))
    layer_types = config["layer_types"]
    if depth < 1 or len(layer_types) != depth or any(
        name not in ("sliding_attention", "full_attention") for name in layer_types
    ):
        raise ValueError("Layer schedule must match depth and contain only sliding or full attention")
    factory = dict(device=device, dtype=dtype)
    eps, window = config["rms_norm_eps"], config["sliding_window"]
    theta = rope_config.get("rope_theta", config.get("rope_theta"))

    def norm():
        # Source explicitly retains these norm gains in FP32 even when branch
        # arithmetic and weights use BF16; cast only after gain multiplication.
        return FullPrecisionRMSNorm(hidden, eps, device=device, dtype=torch.float32)

    layers = [DecoderLayer(attention=build_gqa_variant(config, layer_idx=i, **factory),
                           ffn=build_routed_ffn(config, **factory),
                           attention_norm=norm(), ffn_norm=norm()) for i in range(depth)]
    embedding = nn.Embedding(vocab, hidden, padding_idx=config.get("pad_token_id"), **factory)
    head = nn.Linear(hidden, vocab, bias=False, **factory)
    if config["tie_word_embeddings"]:
        head.weight = embedding.weight
    owners = [KVLayout(f"layer.{i}", "kv", kv_heads, (dim, dim)) for i in range(depth)]
    return GptOssDecoderLM(embedding=embedding, rope=HalfYarnRotaryEmbedding(dim, theta, rope_config, device=device),
                           stack=WindowDecoderStack(layers, layer_types), final_norm=norm(), lm_head=head,
                           owners=owners, window_size=window)


def reduced_config(config, *, training=False):
    """Preserve source policy switches; use small shapes with an active window."""
    config = dict(config, hidden_size=24, vocab_size=48, pad_token_id=None,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                  intermediate_size=13, num_local_experts=4, num_experts_per_tok=2,
                  num_hidden_layers=2, layer_types=["sliding_attention", "full_attention"],
                  sliding_window=3, attention_dropout=0.15 if training else config["attention_dropout"])
    return config


def _example(model):
    from .validation import read_model
    _, raw, _ = read_model(model)
    config = reduced_config(raw)
    reference = build_gpt_oss_model(config).eval()
    ids = torch.randint(config["vocab_size"], (2, 3))
    past = 4
    positions = torch.arange(past, past + ids.shape[1])[None]
    masks = {"full_attention": causal_window_mask(2, 3, past),
             "sliding_attention": causal_window_mask(2, 3, past, window_size=config["sliding_window"])}
    caches = tuple(tuple(torch.zeros(shape) for shape in owner.shapes(2, past)) for owner in reference.state_owners)
    return reference, (ids, positions, masks, caches)


def example_gpt_oss_20b():
    return _example("gpt_oss_20b")


def example_gpt_oss_120b():
    return _example("gpt_oss_120b")
