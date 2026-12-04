"""A direct PyTorch reference implementation of the QSA diagram."""

import math

import torch
import torch.nn.functional as F


def _rms_norm(x, weight, eps):
    # The diagram specifies unit-offset weights. Accumulate in FP32 for low
    # precision inputs and retain FP64 when used for a reference calculation.
    values = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    normalized = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + eps)
    return (normalized * (1 + weight.to(values.dtype))).to(x.dtype)


def _partial_rope(x, cos, sin):
    # x: [B, L, H, d]; cos/sin contain the already resolved M-RoPE
    # coefficients for the position of each token or group start.
    rotary_dim = cos.shape[-1]
    rotated, remainder = x.split([rotary_dim, x.shape[-1] - rotary_dim], dim=-1)
    first, second = rotated.chunk(2, dim=-1)
    rotated_half = torch.cat((-second, first), dim=-1)
    rotated = rotated * cos.unsqueeze(-2) + rotated_half * sin.unsqueeze(-2)
    return torch.cat((rotated.to(x.dtype), remainder), dim=-1)


def qsa_forward(
    x,
    weights,
    cos,
    sin,
    q_heads,
    kv_heads,
    index_heads,
    group_size,
    topk_groups,
    eps=1e-6,
):
    """Return projected attention output and selected original token indices.

    The input is one unpadded segment per batch row, without a prior cache.
    Selected complete groups are expanded in descending score order (PyTorch
    topk tie handling), followed by the current incomplete group's valid
    tokens and then -1 padding.
    """
    batch, length, _ = x.shape
    head_dim = weights["q"].shape[0] // (2 * q_heads)
    index_dim = weights["index_qk"].shape[0] // (index_heads + 1)
    index_capacity = topk_groups * group_size + group_size - 1

    # Main attention path. The Q+gate projection is interleaved per head.
    query_gate = F.linear(x, weights["q"]).reshape(
        batch, length, q_heads, 2 * head_dim
    )
    query, gate = query_gate.chunk(2, dim=-1)
    query = _partial_rope(_rms_norm(query, weights["q_norm"], eps), cos, sin)
    gate = gate.sigmoid()

    key = F.linear(x, weights["k"]).reshape(batch, length, kv_heads, head_dim)
    value = F.linear(x, weights["v"]).reshape(batch, length, kv_heads, head_dim)
    key = _partial_rope(_rms_norm(key, weights["k_norm"], eps), cos, sin)

    # An independent index projection yields many query heads and one key head.
    index_projection = F.linear(x, weights["index_qk"])
    index_query, index_key = index_projection.split(
        [index_heads * index_dim, index_dim], dim=-1
    )
    index_query = index_query.reshape(batch, length, index_heads, index_dim)
    index_query = _partial_rope(
        _rms_norm(index_query, weights["index_q_norm"], eps), cos, sin
    )

    # Compress complete groups in the whole input. Causal eligibility is
    # determined separately for each query, before group selection.
    group_count = length // group_size
    group_starts = torch.arange(group_count, device=x.device) * group_size
    group_keys = index_key[:, : group_count * group_size].reshape(
        batch, group_count, group_size, index_dim
    ).mean(dim=2)
    group_keys = _rms_norm(group_keys, weights["index_k_norm"], eps)
    group_keys = _partial_rope(
        group_keys.unsqueeze(-2), cos[:, group_starts], sin[:, group_starts]
    ).squeeze(-2)

    token_indices = torch.full(
        (batch, length, index_capacity), -1, dtype=torch.long, device=x.device
    )
    offsets = torch.arange(group_size, device=x.device)
    repeats = q_heads // kv_heads
    attended_frames = []

    for position in range(length):
        complete = (position + 1) // group_size
        selected_count = min(complete, topk_groups)

        if selected_count:
            group_scores = torch.einsum(
                "bhd,bgd->bhg", index_query[:, position], group_keys[:, :complete]
            )
            group_scores = group_scores.relu().sum(dim=1) / math.sqrt(index_dim)
            selected = group_scores.topk(selected_count, dim=-1).indices
            selected = (selected.unsqueeze(-1) * group_size + offsets).flatten(1)
        else:
            selected = token_indices[:, position, :0]

        tail_start = complete * group_size
        tail = torch.arange(tail_start, position + 1, device=x.device)
        tail = tail.unsqueeze(0).expand(batch, -1)
        selected = torch.cat((selected, tail), dim=-1)
        token_indices[:, position, : selected.shape[-1]] = selected

        if selected.shape[-1] == 0:
            attended_frames.append(torch.zeros_like(query[:, position]))
            continue

        # Gather from the original token K/V bank, not the compressed index
        # keys. Every index result is shared across all main query heads.
        batch_indices = torch.arange(batch, device=x.device).unsqueeze(1)
        selected_key = key[batch_indices, selected].repeat_interleave(repeats, dim=2)
        selected_value = value[batch_indices, selected].repeat_interleave(repeats, dim=2)
        logits = torch.einsum("bhd,bshd->bhs", query[:, position], selected_key)
        logits = logits / math.sqrt(head_dim)
        attention = logits.softmax(dim=-1)
        attended = torch.einsum("bhs,bshd->bhd", attention, selected_value)
        attended_frames.append(attended)

    if length:
        attended = torch.stack(attended_frames, dim=1)
    else:
        attended = query
    output = F.linear(
        (attended * gate).reshape(batch, length, q_heads * head_dim), weights["o"]
    )
    return output, token_indices
