"""Unfused reference implementation of grouped-query attention.

Shapes use [B, heads, T, head_dim] inside attention. The caller supplies
position embeddings and an additive attention mask, including causality.
Past K is already rotary-encoded. The cache is logical, grown by concatenation.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .primitives import RMSNorm, apply_rotary_pair


def repeat_kv(x, groups):
    return x.repeat_interleave(groups, dim=1)


def qk_scores(q, k, scale):
    return (q @ k.transpose(-2, -1)) * scale


def apply_mask(scores, attention_mask):
    return scores if attention_mask is None else scores + attention_mask


def attention_probabilities(scores, q, dropout, training):
    weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    return F.dropout(weights, p=dropout, training=training)


def weighted_values(weights, v):
    return weights @ v


class AttentionCore(nn.Module):
    """The same dense attention arithmetic covers MHA, GQA and MQA."""

    def __init__(self, num_attention_heads, num_key_value_heads, head_dim, dropout=0.0):
        super().__init__()
        if min(num_attention_heads, num_key_value_heads, head_dim) <= 0:
            raise ValueError("Head counts and head dimension must be positive")
        if num_attention_heads % num_key_value_heads:
            raise ValueError("Q heads must be divisible by KV heads")
        self.groups = num_attention_heads // num_key_value_heads
        self.scale = head_dim ** -0.5
        self.dropout = dropout

    def forward(self, q, k, v, attention_mask):
        k = repeat_kv(k, self.groups)
        v = repeat_kv(v, self.groups)
        scores = qk_scores(q, k, self.scale)
        scores = apply_mask(scores, attention_mask)
        weights = attention_probabilities(scores, q, self.dropout, self.training)
        context = weighted_values(weights, v)
        return context, weights


def split_heads(x, heads, dim):
    return x.reshape(x.shape[0], x.shape[1], heads, dim).transpose(1, 2)


def append_cache(past, current):
    return current if past is None else torch.cat((past, current), dim=2)


def merge_heads(x):
    return x.transpose(1, 2).reshape(x.shape[0], x.shape[2], -1).contiguous()


class GQA(nn.Module):
    """Standard projection / full RoPE / cache / attention / output.

    Q/K RMSNorm is a compositional option used by Qwen3. Bias, head counts
    and normalization epsilon are configuration; separate model-specific
    position-embedding policies and mask preparation are supplied by callers.
    """

    def __init__(self, hidden_size, num_attention_heads, num_key_value_heads,
                 head_dim, *, bias=False, qk_norm_eps=None, dropout=0.0,
                 device=None, dtype=None):
        super().__init__()
        self.heads = num_attention_heads
        self.kv_heads = num_key_value_heads
        self.head_dim = head_dim
        factory = {"device": device, "dtype": dtype}
        self.core = AttentionCore(num_attention_heads, num_key_value_heads, head_dim, dropout)
        self.q_proj = nn.Linear(hidden_size, self.heads * head_dim, bias=bias, **factory)
        self.k_proj = nn.Linear(hidden_size, self.kv_heads * head_dim, bias=bias, **factory)
        self.v_proj = nn.Linear(hidden_size, self.kv_heads * head_dim, bias=bias, **factory)
        self.o_proj = nn.Linear(self.heads * head_dim, hidden_size, bias=bias, **factory)
        self.q_norm = RMSNorm(head_dim, qk_norm_eps, **factory) if qk_norm_eps is not None else None
        self.k_norm = RMSNorm(head_dim, qk_norm_eps, **factory) if qk_norm_eps is not None else None

    def forward(self, x, cos, sin, attention_mask, past_key=None, past_value=None):
        q = split_heads(self.q_proj(x), self.heads, self.head_dim)
        k = split_heads(self.k_proj(x), self.kv_heads, self.head_dim)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        v = split_heads(self.v_proj(x), self.kv_heads, self.head_dim)
        q, k = apply_rotary_pair(q, k, cos, sin)
        k = append_cache(past_key, k)
        v = append_cache(past_value, v)
        context, weights = self.core(q, k, v, attention_mask)
        out = self.o_proj(merge_heads(context))
        return out, weights, k, v
