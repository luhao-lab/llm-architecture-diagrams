"""Composable dense causal decoder reference with explicit per-layer KV state."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .attention import GQA
from .primitives import RMSNorm, RotaryEmbedding, causal_mask


class SwiGLU(nn.Module):
    """One parameterized implementation for the gated dense FFN."""

    def __init__(self, hidden_size, intermediate_size, *, bias=False, device=None, dtype=None):
        super().__init__()
        factory = {"bias": bias, "device": device, "dtype": dtype}
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, **factory)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, **factory)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, **factory)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    """Sequential Pre-Norm attention and FFN with two residual additions."""

    def __init__(self, *, attention, ffn, attention_norm, ffn_norm):
        super().__init__()
        self.attention = attention
        self.ffn = ffn
        self.attention_norm = attention_norm
        self.ffn_norm = ffn_norm

    def forward(self, x, cos, sin, attention_mask, past_key, past_value):
        a, _, key, value = self.attention(self.attention_norm(x), cos, sin,
                                           attention_mask, past_key, past_value)
        x = x + a
        x = x + self.ffn(self.ffn_norm(x))
        return x, key, value


class DecoderStack(nn.Module):
    """Independently parameterized layers with one cache pair per layer."""

    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, x, cos, sin, attention_mask, caches):
        if len(caches) != len(self.layers):
            raise ValueError("Each layer needs a cache pair")
        new_caches = []
        for index, layer in enumerate(self.layers):
            past_key, past_value = caches[index]
            x, key, value = layer(x, cos, sin, attention_mask, past_key, past_value)
            new_caches.append((key, value))
        return x, tuple(new_caches)


class DecoderLM(nn.Module):
    """Token-to-logits reference. Caller-visible state is a tuple of (K, V) pairs."""

    def __init__(self, *, embedding, rope, stack, final_norm, lm_head):
        super().__init__()
        self.embedding = embedding
        self.rope = rope
        self.stack = stack
        self.final_norm = final_norm
        self.lm_head = lm_head

    def forward(self, input_ids, position_ids, attention_mask, caches):
        x = self.embedding(input_ids)
        cos, sin = self.rope(x, position_ids)
        x, caches = self.stack(x, cos, sin, attention_mask, caches)
        logits = self.lm_head(self.final_norm(x))
        return logits, caches

    def forward_tokens(self, input_ids, caches=None):
        """Convenience path for contiguous inputs without padding or custom masks."""
        if caches is None:
            caches = tuple((None, None) for _ in self.stack.layers)
            past = 0
        else:
            if len(caches) != len(self.stack.layers):
                raise ValueError("Each decoder layer needs its own cache pair")
            lengths = {k.shape[2] for k, _ in caches}
            if len(lengths) != 1 or any(k.shape != v.shape for k, v in caches):
                raise ValueError("Cache pairs must have matching shapes and the same sequence length")
            past = next(iter(lengths))
        tokens = input_ids.shape[1]
        position_ids = torch.arange(past, past + tokens, device=input_ids.device).unsqueeze(0)
        mask = causal_mask(input_ids, past, self.embedding.weight.dtype)
        return self(input_ids, position_ids, mask, caches)


def build_dense_decoder(config, *, device=None, dtype=None):
    """Compose the reviewed Llama and Qwen3 full-attention decoder variants.

    A config mapping selects semantic building blocks and their dimensions.
    Weights are arbitrary until explicitly initialized or loaded by a caller.
    """
    kind = config["model_type"]
    if kind not in ("llama", "qwen3"):
        raise ValueError(f"Unreviewed dense-decoder family: {kind}")
    if config["hidden_act"] != "silu" or config.get("use_sliding_window"):
        raise ValueError("Only dense SwiGLU and full causal attention are reviewed")
    if any(layer != "full_attention" for layer in (config.get("layer_types") or ())):
        raise ValueError("Only full-attention layers are reviewed")
    hidden = config["hidden_size"]
    heads, kv_heads = config["num_attention_heads"], config["num_key_value_heads"]
    head_dim = config.get("head_dim", hidden // heads)
    width, vocab, depth = config["intermediate_size"], config["vocab_size"], config["num_hidden_layers"]
    if depth < 1:
        raise ValueError("Decoder must contain at least one layer")
    eps = config["rms_norm_eps"]
    factory = {"device": device, "dtype": dtype}
    layers = [
        DecoderLayer(
            attention=GQA(hidden, heads, kv_heads, head_dim, bias=config["attention_bias"],
                          qk_norm_eps=eps if kind == "qwen3" else None,
                          dropout=config["attention_dropout"], **factory),
            ffn=SwiGLU(hidden, width, bias=kind == "llama" and bool(config.get("mlp_bias")), **factory),
            attention_norm=RMSNorm(hidden, eps, **factory),
            ffn_norm=RMSNorm(hidden, eps, **factory),
        )
        for _ in range(depth)
    ]
    embedding = nn.Embedding(vocab, hidden, padding_idx=config.get("pad_token_id"), **factory)
    head = nn.Linear(hidden, vocab, bias=False, **factory)
    if config["tie_word_embeddings"]:
        head.weight = embedding.weight
    return DecoderLM(
        embedding=embedding,
        rope=RotaryEmbedding(head_dim, config["rope_theta"], scaling=config.get("rope_scaling"), device=device),
        stack=DecoderStack(layers),
        final_norm=RMSNorm(hidden, eps, **factory),
        lm_head=head,
    )
