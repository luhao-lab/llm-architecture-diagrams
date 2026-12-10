"""Qwen4 QSA routing from compressed-group scores to physical KV positions."""

import torch
from torch.nn import functional as F

from .sparse_attention import select_topk


def select_qsa_tokens(scores, cumulative_counts, token_budget, group_size):
    """Select complete groups and append causal tail tokens outside the budget.

    Scores are [B, T, G]. Cumulative counts describe physical KV slots,
    including the prefix before the first slot. Zero increments are padding,
    and jumps encode packed sequence boundaries. Returns int32 physical KV
    positions [B, T, token_budget + group_size - 1], with -1 for unused slots.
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
