"""Unfused MLA with a logical compressed KV cache and two exact arithmetic paths."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .attention import (append_cache, split_heads, merge_heads, apply_mask,
                        attention_probabilities, weighted_values, qk_scores)
from .primitives import RMSNorm, apply_rotary_pair


def yarn_attention_scale(qk_dim, rope_parameters):
    scale = qk_dim ** -0.5
    if rope_parameters.get("rope_type", "default") != "default":
        all_dim = rope_parameters.get("mscale_all_dim", 0.0)
        if all_dim and rope_parameters["factor"] > 1:
            m = 0.1 * all_dim * math.log(rope_parameters["factor"]) + 1.0
            scale *= m * m
    return scale


def interleaved_rope(q, k, cos, sin):
    # Input weights store even/odd coordinate pairs; output is split-half.
    cos, sin = cos[..., :cos.shape[-1] // 2].unsqueeze(1), sin[..., :sin.shape[-1] // 2].unsqueeze(1)

    def rotate(x):
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.cat((even * cos - odd * sin, odd * cos + even * sin), dim=-1)

    return rotate(q), rotate(k)


class MLAQuery(nn.Module):
    def __init__(self, hidden, heads, nope_dim, rope_dim, q_rank, *, bias, eps, device=None, dtype=None):
        super().__init__()
        self.heads, self.nope_dim, self.rope_dim = heads, nope_dim, rope_dim
        factory = {"device": device, "dtype": dtype}
        q_width = heads * (nope_dim + rope_dim)
        if q_rank is None:
            self.direct = nn.Linear(hidden, q_width, bias=False, **factory)
        else:
            self.direct = None
            self.down = nn.Linear(hidden, q_rank, bias=bias, **factory)
            self.norm = RMSNorm(q_rank, eps, **factory)
            self.up = nn.Linear(q_rank, q_width, bias=False, **factory)

    def forward(self, x):
        q = self.direct(x) if self.direct is not None else self.up(self.norm(self.down(x)))
        return split_heads(q, self.heads, self.nope_dim + self.rope_dim).split(
            (self.nope_dim, self.rope_dim), dim=-1)


class MLACompression(nn.Module):
    def __init__(self, hidden, kv_rank, rope_dim, *, bias, eps, device=None, dtype=None):
        super().__init__()
        self.kv_rank, self.rope_dim = kv_rank, rope_dim
        self.projection = nn.Linear(hidden, kv_rank + rope_dim, bias=bias, device=device, dtype=dtype)
        self.norm = RMSNorm(kv_rank, eps, device=device, dtype=dtype)

    def forward(self, x):
        latent, k_rope = self.projection(x).split((self.kv_rank, self.rope_dim), dim=-1)
        return self.norm(latent).unsqueeze(1), k_rope.unsqueeze(1)


def expand_latent_kv(latent, k_rope, weight, heads, nope_dim, value_dim):
    expanded = split_heads(F.linear(latent.squeeze(1), weight), heads, nope_dim + value_dim)
    key_content, value = expanded.split((nope_dim, value_dim), dim=-1)
    key = torch.cat((key_content, k_rope.expand(-1, heads, -1, -1)), dim=-1)
    return key, value


def split_kv_weights(weight, heads, nope_dim, value_dim, kv_rank):
    return weight.reshape(heads, nope_dim + value_dim, kv_rank).split((nope_dim, value_dim), dim=1)


def absorb_query(q_nope, w_k):
    return torch.einsum("bhtd,hdr->bhtr", q_nope, w_k)


def project_latent_context(context, w_v):
    return torch.einsum("bhtr,hvr->bhtv", context, w_v)


class LatentKVAttention(nn.Module):
    """Expanded K/V eager path or associative projection absorption.

    Both branches share one kv_b projection. Only the normalized latent and
    rotated shared key are stored. The absorbed branch is not a fused kernel.
    """

    def __init__(self, heads, nope_dim, value_dim, kv_rank, *, scale, dropout, mode,
                 device=None, dtype=None):
        super().__init__()
        if mode not in ("expanded", "absorbed"):
            raise ValueError("Unknown MLA computation path")
        self.heads, self.nope_dim, self.value_dim, self.kv_rank = heads, nope_dim, value_dim, kv_rank
        self.scale, self.dropout, self.mode = scale, dropout, mode
        self.projection = nn.Linear(kv_rank, heads * (nope_dim + value_dim),
                                    bias=False, device=device, dtype=dtype)

    def expand_kv(self, latent, k_rope):
        return expand_latent_kv(latent, k_rope, self.projection.weight, self.heads, self.nope_dim, self.value_dim)

    def forward(self, q_nope, q_rope, latent, k_rope, mask):
        if self.mode == "expanded":
            key, value = self.expand_kv(latent, k_rope)
            q = torch.cat((q_nope, q_rope), dim=-1)
            scores = qk_scores(q, key, self.scale)
            weights = attention_probabilities(apply_mask(scores, mask), q, self.dropout, self.training)
            return weighted_values(weights, value), weights

        w_k, w_v = split_kv_weights(self.projection.weight, self.heads, self.nope_dim, self.value_dim, self.kv_rank)
        q_latent = absorb_query(q_nope, w_k)
        content_scores = qk_scores(q_latent, latent, 1.0)
        rotary_scores = qk_scores(q_rope, k_rope, 1.0)
        scores = (content_scores + rotary_scores) * self.scale
        weights = attention_probabilities(apply_mask(scores, mask), q_nope, self.dropout, self.training)
        context_latent = weighted_values(weights, latent)
        context = project_latent_context(context_latent, w_v)
        return context, weights


class MLA(nn.Module):
    """MLA projections, position transform, compressed cache, core and output."""

    def __init__(self, hidden, heads, q_rank, kv_rank, nope_dim, rope_dim, value_dim, *,
                 scale, bias=False, eps=1e-6, dropout=0.0, rope_interleave=True,
                 mode="expanded", device=None, dtype=None):
        super().__init__()
        self.rope_interleave = rope_interleave
        self.query = MLAQuery(hidden, heads, nope_dim, rope_dim, q_rank, bias=bias,
                              eps=eps, device=device, dtype=dtype)
        self.compression = MLACompression(hidden, kv_rank, rope_dim, bias=bias,
                                          eps=eps, device=device, dtype=dtype)
        self.core = LatentKVAttention(heads, nope_dim, value_dim, kv_rank, scale=scale,
                                     dropout=dropout, mode=mode, device=device, dtype=dtype)
        self.output = nn.Linear(heads * value_dim, hidden, bias=bias, device=device, dtype=dtype)

    def forward(self, x, cos, sin, mask, past_latent=None, past_rope=None):
        q_nope, q_rope = self.query(x)
        latent, k_rope = self.compression(x)
        if self.rope_interleave:
            q_rope, k_rope = interleaved_rope(q_rope, k_rope, cos, sin)
        else:
            q_rope, k_rope = apply_rotary_pair(q_rope, k_rope, cos, sin)
        latent = append_cache(past_latent, latent)
        k_rope = append_cache(past_rope, k_rope)
        context, weights = self.core(q_nope, q_rope, latent, k_rope, mask)
        return self.output(merge_heads(context)), weights, latent, k_rope


def build_mla(config, *, mode="expanded", device=None, dtype=None):
    if config["model_type"] != "deepseek_v3":
        raise ValueError("Only the full-attention DeepSeek V3 source is reviewed here")
    dims = config["qk_nope_head_dim"], config["qk_rope_head_dim"]
    rope = dict(config.get("rope_scaling") or {})
    if "type" in rope:
        rope["rope_type"] = rope["type"]
    return MLA(config["hidden_size"], config["num_attention_heads"], config["q_lora_rank"],
               config["kv_lora_rank"], *dims, config["v_head_dim"],
               scale=yarn_attention_scale(sum(dims), rope), bias=config.get("attention_bias", False),
               dropout=config.get("attention_dropout", 0.0), rope_interleave=config.get("rope_interleave", True),
               mode=mode, device=device, dtype=dtype)
