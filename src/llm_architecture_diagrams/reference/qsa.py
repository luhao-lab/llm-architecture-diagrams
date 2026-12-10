"""Qwen4 QSA routing from compressed-group scores to physical KV positions."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .attention import AttentionCore, append_cache, merge_heads, split_heads
from .attention_variants import FullPrecisionRMSNorm, partial_rotary
from .sparse_attention import select_topk, topk_additive_mask


def select_qsa_tokens(scores, cumulative_counts, token_budget, group_size):
    """Select complete groups and append causal tail tokens outside the budget.

    Scores are [B, T, G]. Cumulative counts describe physical KV slots,
    including the prefix before the first slot. Zero increments are padding,
    and jumps encode packed sequence boundaries. Returns int32 physical KV
    positions [B, T, token_budget + group_size - 1], with -1 for unused slots.
    Packed boundaries must be present in the query suffix. The full attention
    layer enforces its cache-free packed and batched dynamic contracts.
    """
    if group_size <= 0 or token_budget < 0:
        raise ValueError("QSA requires a positive group size and nonnegative token budget")

    cumulative_counts = torch.atleast_2d(cumulative_counts)
    counts = cumulative_counts[:, -(scores.shape[-2] + 1):, None]
    increments = counts.diff(dim=1)
    query_counts = counts[:, 1:].masked_fill(increments == 0, 0)
    sequence_start = torch.where(increments > 1, query_counts - 1, 0).cummax(dim=1).values
    complete_groups = query_counts // group_size
    group_ids = torch.arange(scores.shape[-1], device=scores.device)
    visible = (group_ids >= sequence_start // group_size) & (group_ids < complete_groups)

    group_budget = token_budget // group_size
    selected_groups = select_topk(scores, visible, group_budget)
    offsets = torch.arange(group_size, device=scores.device)
    ranks = (selected_groups[..., None] * group_size + offsets).clamp_min(-1).flatten(-2)
    ranks = F.pad(ranks, (0, token_budget % group_size), value=-1)
    tail = complete_groups * group_size + offsets[:-1]
    ranks = torch.cat((ranks, tail.masked_fill(tail >= query_counts, -1)), dim=-1)
    positions = torch.searchsorted(cumulative_counts, ranks.flatten(1), right=True, out_int32=True)
    return positions.reshape_as(ranks) - 1 + cumulative_counts[0, 0]


def qsa_eager_mask(indices, kv_length, dtype):
    """Match the pinned Transformers eager mask, including empty query rows."""
    return topk_additive_mask(indices, kv_length, dtype).clamp_min(torch.finfo(dtype).min)


class QSAState(NamedTuple):
    key: torch.Tensor
    value: torch.Tensor
    index_key: torch.Tensor
    compression_tail: torch.Tensor


def _compression_groups(states, counts, group_size, tail):
    batch, tokens, width = states.shape
    candidates = ((counts.shape[-1] - 1 if counts.ndim == 1 else tokens) + group_size - 1) // group_size
    counts = torch.atleast_2d(counts)[..., -(tokens + 1):]
    past_groups = counts[:, :1] // group_size
    window = (states.new_zeros(batch, (candidates + 1) * group_size, width)
              if tail is None else F.pad(tail, (0, 0, 0, candidates * group_size)))
    slots = (counts[:, 1:] - 1 - past_groups * group_size).clamp_min(0)
    valid = counts.diff(dim=1) > 0
    window = window.scatter_add(1, slots[..., None].expand_as(states), states.masked_fill(~valid[..., None], 0))
    groups = window.unflatten(1, (-1, group_size))
    end_group = (counts[:, -1:] // group_size - past_groups).squeeze(1)
    new_tail = groups[torch.arange(batch, device=states.device), end_group]
    return groups[:, :-1], new_tail


class Qwen4QSAAttention(nn.Module):
    """One Qwen4 text attention layer, with explicit logical dynamic state.

    Caller supplies partial-RoPE factors and compression counts. Batched 2D
    counts describe ordinary padded dynamic KV, including cached positions.
    Packed 1D counts describe an entire cache-free prefill, matching the
    upstream varlen contract. Static cache and fused backends are out of scope.
    """

    def __init__(self, hidden, heads, kv_heads, head_dim, index_heads, index_dim,
                 group_size, token_budget, *, eps=1e-6, bias=False, dropout=0.,
                 device=None, dtype=None):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = heads, kv_heads, head_dim
        self.index_heads, self.index_dim = index_heads, index_dim
        self.group_size, self.token_budget = group_size, token_budget
        if min(group_size, index_heads, index_dim) <= 0 or token_budget < 0:
            raise ValueError("Invalid QSA index configuration")
        factory = {"device": device, "dtype": dtype}
        self.q_proj = nn.Linear(hidden, 2 * heads * head_dim, bias=bias, **factory)
        self.k_proj = nn.Linear(hidden, kv_heads * head_dim, bias=bias, **factory)
        self.v_proj = nn.Linear(hidden, kv_heads * head_dim, bias=bias, **factory)
        self.o_proj = nn.Linear(heads * head_dim, hidden, bias=bias, **factory)
        self.q_norm = FullPrecisionRMSNorm(head_dim, eps, offset=True, **factory)
        self.k_norm = FullPrecisionRMSNorm(head_dim, eps, offset=True, **factory)
        self.index_qk = nn.Linear(hidden, (index_heads + 1) * index_dim, bias=False, **factory)
        self.index_q_norm = FullPrecisionRMSNorm(index_dim, eps, offset=True, **factory)
        self.index_k_norm = FullPrecisionRMSNorm(index_dim, eps, offset=True, **factory)
        self.core = AttentionCore(heads, kv_heads, head_dim, dropout)

    def _index(self, x, cos, sin, counts, state):
        q, k = self.index_qk(x).split((self.index_heads * self.index_dim, self.index_dim), dim=-1)
        q = self.index_q_norm(split_heads(q, self.index_heads, self.index_dim))
        q = partial_rotary(q, cos, sin).transpose(1, 2)
        b, tokens, _ = x.shape
        rotary_dim = cos.shape[-1]
        states = torch.cat((k, cos.expand(b, -1, -1), sin.expand(b, -1, -1)), dim=-1)
        groups, tail = _compression_groups(states, counts, self.group_size,
                                           None if state is None else state.compression_tail)
        raw, group_cos, group_sin = groups.split((self.index_dim, rotary_dim, rotary_dim), dim=-1)
        keys = self.index_k_norm(raw.float().mean(dim=2).to(k.dtype))
        keys = partial_rotary(keys.unsqueeze(1), group_cos[:, :, 0], group_sin[:, :, 0]).squeeze(1)
        if state is not None:
            capacity = (counts.shape[-1] + self.group_size - 2) // self.group_size
            history = F.pad(state.index_key, (0, 0, 0, capacity - state.index_key.shape[1]))
            start = counts[:, -(tokens + 1): -tokens] // self.group_size
            slots = start + torch.arange(keys.shape[1], device=x.device)
            keys = history.scatter(1, slots[..., None].expand_as(keys), keys)
        scores = q.float() @ keys.float().transpose(-1, -2).unsqueeze(1)
        ids = select_qsa_tokens(scores.relu().sum(dim=-2) / self.index_dim**.5,
                                counts, self.token_budget, self.group_size)
        return ids, keys, tail

    def forward(self, x, cos, sin, counts, state=None, *, use_cache=True):
        batch, tokens, _ = x.shape
        if not tokens:
            raise ValueError("QSA requires at least one query")
        if counts.ndim == 1:
            if batch != 1 or use_cache or state is not None:
                raise ValueError("QSA packed counts require a single cache-free prefill")
            if counts.shape[0] <= tokens or counts[-(tokens + 1)] != 0:
                raise ValueError("QSA packed counts must cover the whole prefill")
        else:
            past = 0 if state is None else state.key.shape[2]
            if counts.shape != (batch, past + tokens + 1):
                raise ValueError("QSA dynamic counts must cover the cached and current KV")
            increments = counts.diff(dim=-1)
            if (counts[:, 0] != 0).any() or ((increments < 0) | (increments > 1)).any():
                raise ValueError("QSA dynamic counts must start at zero and advance by zero or one")
        q, gate = self.q_proj(x).reshape(batch, tokens, self.heads, 2 * self.head_dim).chunk(2, dim=-1)
        q = partial_rotary(self.q_norm(q.transpose(1, 2)), cos, sin)
        k = partial_rotary(self.k_norm(split_heads(self.k_proj(x), self.kv_heads, self.head_dim)), cos, sin)
        v = split_heads(self.v_proj(x), self.kv_heads, self.head_dim)
        if state is not None:
            k, v = append_cache(state.key, k), append_cache(state.value, v)
        ids, index_keys, tail = self._index(x, cos, sin, counts, state)
        context, weights = self.core(q, k, v, qsa_eager_mask(ids, k.shape[-2], q.dtype))
        output = self.o_proj(merge_heads(context) * gate.reshape(batch, tokens, -1).sigmoid())
        next_state = QSAState(k, v, index_keys, tail) if use_cache else None
        return output, weights, ids, next_state
