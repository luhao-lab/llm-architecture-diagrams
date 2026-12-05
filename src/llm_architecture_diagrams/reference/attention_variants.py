"""Composable GQA variants with explicit logical state, from pinned eager sources.

Hidden tensors use [B,T,D]; Q/K/V and the logical cache use [B,H,T,d].
RoPE factors contain only the rotated prefix and masks are additive.  A
consumer accepts an owner's *already rotated, current* K/V, not its own past.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .attention import (AttentionCore, append_cache, apply_mask, attention_probabilities,
                        merge_heads, qk_scores, repeat_kv, split_heads, weighted_values)
from .primitives import RMSNorm, apply_rotary


class FullPrecisionRMSNorm(nn.Module):
    """Multiply the learned gain in FP32 before casting (Qwen3.5/Gemma4).

    Qwen3.5 stores a zero-initialized delta to 1; Gemma4 stores the gain
    directly and omits it entirely for value normalization.
    """
    def __init__(self, dim, eps, *, offset=False, with_scale=True, device=None, dtype=None):
        super().__init__()
        self.eps, self.offset = eps, offset
        self.weight = (nn.Parameter(torch.full((dim,), 0. if offset else 1.,
                                               device=device, dtype=dtype))
                       if with_scale else None)

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + self.eps)
        if self.weight is not None:
            y = y * (self.weight.float() + 1. if self.offset else self.weight.float())
        return y.to(x.dtype)


def partial_rotary(x, cos, sin):
    """Rotate just the leading rotary_dim coordinates in half-split layout."""
    rd = cos.shape[-1]
    return torch.cat((apply_rotary(x[..., :rd], cos, sin), x[..., rd:]), dim=-1)


def interleaved_rotary_tail(x, cos, sin, inverse=False):
    """Complex-number rotation of the trailing dimensions; retain interleaving.

    x is [B,H,T,d], factors are [B,T,rotary_dim] (two repeated halves).
    DeepSeek-V4 uses this layout for both input RoPE and inverse output RoPE.
    """
    rd = cos.shape[-1]
    tail = x[..., -rd:].float()
    c = cos[..., :rd // 2].float().unsqueeze(1)
    s = sin[..., :rd // 2].float().unsqueeze(1)
    s = -s if inverse else s
    even, odd = tail[..., 0::2], tail[..., 1::2]
    rotated = torch.stack((even * c - odd * s, odd * c + even * s), dim=-1).flatten(-2)
    return torch.cat((x[..., :-rd], rotated.to(x.dtype)), dim=-1)


def causal_window_mask(batch, query_tokens, past_length, *, window_size=None, device=None, dtype=torch.float32):
    """Logical additive mask; the window includes the current token itself.

    Does *not* truncate the logical cache. A ring buffer or cache eviction is
    a separate physical storage optimization and must not be inferred here.
    """
    if window_size is not None and window_size <= 0:
        raise ValueError("Sliding window must be positive")
    q = past_length + torch.arange(query_tokens, device=device)
    k = torch.arange(past_length + query_tokens, device=device)
    invalid = k[None, :] > q[:, None]
    if window_size is not None:
        invalid = invalid | (k[None, :] <= q[:, None] - window_size)
    return torch.zeros(batch, 1, query_tokens, past_length + query_tokens,
                       dtype=dtype, device=device).masked_fill(invalid, -torch.inf)


def sink_probabilities(scores, sink, dropout, training):
    """A learned zero-value virtual token adds to the softmax denominator."""
    sinks = sink.reshape(1, -1, 1, 1).expand(scores.shape[0], -1, scores.shape[-2], -1)
    combined = torch.cat((scores, sinks), dim=-1)
    stable = combined - combined.amax(dim=-1, keepdim=True)
    weights = stable.softmax(dim=-1)[..., :-1]
    return F.dropout(weights, p=dropout, training=training)


class ScoreAttentionCore(AttentionCore):
    """Reuse GQA arithmetic, with optional logit soft-cap and learned sink.

    GPT-OSS uses the input logit dtype for softmax, then casts to value dtype.
    The ordinary non-sink path uses FP32 softmax as in standard AttentionCore.
    """
    def __init__(self, heads, kv_heads, head_dim, *, scale=None, softcap=None,
                 sink=False, dropout=0., device=None, dtype=None):
        super().__init__(heads, kv_heads, head_dim, dropout)
        self.scale = self.scale if scale is None else scale
        if softcap is not None and softcap <= 0:
            raise ValueError("Logit softcap must be positive")
        self.softcap = softcap
        self.sinks = nn.Parameter(torch.zeros(heads, device=device, dtype=dtype)) if sink else None

    def forward(self, q, k, v, attention_mask):
        if self.sinks is None and self.softcap is None:
            return super().forward(q, k, v, attention_mask)
        k, v = repeat_kv(k, self.groups), repeat_kv(v, self.groups)
        scores = qk_scores(q, k, self.scale)
        if self.softcap is not None:
            scores = (scores / self.softcap).tanh() * self.softcap
        scores = apply_mask(scores, attention_mask)
        weights = (attention_probabilities(scores, q, self.dropout, self.training) if self.sinks is None
                   else sink_probabilities(scores, self.sinks, self.dropout, self.training).to(v.dtype))
        return weighted_values(weights, v), weights


class GQAVariant(nn.Module):
    """Explicit projection/norm/position/output options around the shared core.

    output_gate is the Qwen3.5 head-interleaved Q/gate projection.  Gate is
    sigmoid'd *after* weighted values, before the output projection.
    kv_reader creates no K/V weights and reads the writer's current full KV.
    key_equals_value ties the raw K/V activation, not the two post-norm states.
    """
    def __init__(self, hidden_size, num_attention_heads, num_key_value_heads, head_dim,
                 *, bias=False, output_bias=None, qk_norm_eps=None, norm_style="standard",
                 output_gate=False, sink=False, scale=None, softcap=None,
                 key_equals_value=False, value_norm=False, kv_reader=False, dropout=0.,
                 rope_factors_half=False,
                 device=None, dtype=None):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = num_attention_heads, num_key_value_heads, head_dim
        self.output_gate, self.kv_reader = output_gate, kv_reader
        self.rope_factors_half = rope_factors_half
        if norm_style not in ("standard", "offset", "full_precision"):
            raise ValueError("Unknown Q/K normalization policy")
        if value_norm and qk_norm_eps is None:
            raise ValueError("Value norm requires an epsilon")
        if kv_reader and (key_equals_value or value_norm):
            raise ValueError("KV consumer has no value projection/norm")
        factory = {"device": device, "dtype": dtype}

        def qk_norm():
            if qk_norm_eps is None:
                return None
            if norm_style == "standard":
                return RMSNorm(head_dim, qk_norm_eps, **factory)
            return FullPrecisionRMSNorm(head_dim, qk_norm_eps, offset=norm_style == "offset", **factory)

        width = self.heads * head_dim
        self.q_proj = nn.Linear(hidden_size, width * (2 if output_gate else 1), bias=bias, **factory)
        self.q_norm = qk_norm()
        self.k_proj = self.v_proj = self.k_norm = self.v_norm = None
        if not kv_reader:
            self.k_proj = nn.Linear(hidden_size, self.kv_heads * head_dim, bias=bias, **factory)
            if not key_equals_value:
                self.v_proj = nn.Linear(hidden_size, self.kv_heads * head_dim, bias=bias, **factory)
            self.k_norm = qk_norm()
            if value_norm:
                self.v_norm = FullPrecisionRMSNorm(head_dim, qk_norm_eps, with_scale=False, **factory)
        self.o_proj = nn.Linear(width, hidden_size, bias=bias if output_bias is None else output_bias, **factory)
        self.core = ScoreAttentionCore(self.heads, self.kv_heads, head_dim, scale=scale,
                                       softcap=softcap, sink=sink, dropout=dropout, **factory)

    def forward(self, x, cos, sin, attention_mask, past_key=None, past_value=None):
        if self.rope_factors_half:
            # GPT-OSS supplies one factor per pair instead of repeated halves.
            cos, sin = torch.cat((cos, cos), dim=-1), torch.cat((sin, sin), dim=-1)
        gate = None
        if self.output_gate:
            qg = self.q_proj(x).reshape(x.shape[0], x.shape[1], self.heads, 2 * self.head_dim)
            q, gate = qg.chunk(2, dim=-1)
            q = q.transpose(1, 2)
            gate = gate.reshape(x.shape[0], x.shape[1], -1)
        else:
            q = split_heads(self.q_proj(x), self.heads, self.head_dim)
        if self.q_norm is not None:
            q = self.q_norm(q)
        q = partial_rotary(q, cos, sin)

        if self.kv_reader:
            if past_key is None or past_value is None:
                raise ValueError("KV reader requires the owner's current K/V")
            k, v = past_key, past_value
        else:
            raw_k = split_heads(self.k_proj(x), self.kv_heads, self.head_dim)
            v = raw_k if self.v_proj is None else split_heads(self.v_proj(x), self.kv_heads, self.head_dim)
            k = self.k_norm(raw_k) if self.k_norm is not None else raw_k
            v = self.v_norm(v) if self.v_norm is not None else v
            k = append_cache(past_key, partial_rotary(k, cos, sin))
            v = append_cache(past_value, v)

        context, weights = self.core(q, k, v, attention_mask)
        context = merge_heads(context)
        if gate is not None:
            context = context * gate.sigmoid()
        return self.o_proj(context), weights, k, v


def build_gqa_variant(config, *, layer_idx=0, device=None, dtype=None):
    """Bind known heterogeneous eager sources; require reviewed model families."""
    kind = config["model_type"]
    hidden = config["hidden_size"]
    heads, kv_heads = config["num_attention_heads"], config["num_key_value_heads"]
    dim = config.get("head_dim", hidden // heads)
    kwargs = {"bias": config.get("attention_bias", False), "dropout": config.get("attention_dropout", 0.)}
    if kind == "glm4_moe":
        kwargs.update(output_bias=False, qk_norm_eps=config["rms_norm_eps"] if config["use_qk_norm"] else None)
    elif kind in ("qwen3_5", "qwen3_5_moe"):
        kwargs.update(qk_norm_eps=config["rms_norm_eps"], norm_style="offset", output_gate=True)
    elif kind == "gpt_oss":
        kwargs.update(sink=True, rope_factors_half=True)
    else:
        raise ValueError(f"Unreviewed GQA variant: {kind}")
    return GQAVariant(hidden, heads, kv_heads, dim, device=device, dtype=dtype, **kwargs)
