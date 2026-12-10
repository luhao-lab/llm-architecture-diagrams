"""Executable Full → Reindex → Reuse attention slice for DeepSeek V4.1."""

from typing import NamedTuple

import torch
from torch import nn

from .sparse_attention import (
    CompressedIndexSelector,
    CompressedWindowAttention,
    CompressorState,
    IndexKeyProjection,
    SoftmaxPoolCompressor,
    compressed_visibility,
    rotate_compressed_latent,
    select_candidate_blocks,
)


class V41AttentionState(NamedTuple):
    position: int
    compressor: CompressorState | None
    global_kv: torch.Tensor
    index_key: torch.Tensor
    windows: tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class V41StepSelection(NamedTuple):
    candidates: torch.Tensor | None
    full_ids: torch.Tensor
    reindex_ids: torch.Tensor


class V41AttentionSlice(nn.Module):
    """Floating-point attention chain, with one producer and two consumers.

    Each layer has an independent window. Full produces both compressed
    banks from the same unrotated latent and publishes a candidate mask.
    Reindex applies its own scoring to that mask, then Reuse reads its IDs.
    This slice covers initial prefill and single-token decode; RoPE factors
    for all positions through the current input are provided by the caller.
    """

    def __init__(self, hidden, heads, head_dim, q_rank, o_groups, o_rank,
                 window, ratio, index_heads, index_dim, budget, candidate_blocks,
                 candidate_block_size, *, eps=1e-20):
        super().__init__()
        self.ratio = ratio
        self.candidate_blocks = candidate_blocks
        self.candidate_block_size = candidate_block_size
        self.attention = nn.ModuleList(
            CompressedWindowAttention(hidden, heads, head_dim, q_rank, o_groups, o_rank, window, eps=eps)
            for _ in range(3)
        )
        self.compressor = SoftmaxPoolCompressor(hidden, head_dim, ratio, eps=eps)
        self.index_key = IndexKeyProjection(head_dim, index_dim, eps=eps)
        self.indexers = nn.ModuleList(
            CompressedIndexSelector(hidden, q_rank, index_heads, index_dim, budget=budget, position_order=True)
            for _ in range(2)
        )

    def forward(self, x, cos, sin, state=None):
        start = 0 if state is None else state.position
        if state is not None and x.shape[1] != 1:
            raise ValueError("V4.1 cached continuation requires one token")
        end = start + x.shape[1]
        latent, compressor = self.compressor(x, None if state is None else state.compressor)
        group_start = start // self.ratio * self.ratio
        group_end = group_start + latent.shape[1] * self.ratio
        group_cos = cos[:, group_start:group_end:self.ratio]
        group_sin = sin[:, group_start:group_end:self.ratio]
        index_key = self.index_key(latent, group_cos, group_sin)
        global_kv = rotate_compressed_latent(latent, group_cos, group_sin)
        if state is not None:
            global_kv = torch.cat((state.global_kv, global_kv), dim=1)
            index_key = torch.cat((state.index_key, index_key), dim=1)

        cos, sin = cos[:, start:end], sin[:, start:end]
        positions = torch.arange(start, end, device=x.device)
        visible = compressed_visibility(positions, self.ratio, index_key.shape[1])
        visible = visible.unsqueeze(0).expand(x.shape[0], -1, -1)
        query_resid = self.attention[0].query_residual(x)
        candidates = None
        if index_key.shape[1]:
            full_ids, scores = self.indexers[0](x, query_resid, index_key, cos, sin, visible)
            scores = scores.masked_fill(~visible, -torch.inf)
            candidates = select_candidate_blocks(scores, (positions + 1).unsqueeze(-1) // self.ratio,
                                                 self.candidate_blocks, self.candidate_block_size)
        else:
            full_ids = torch.empty(x.shape[0], x.shape[1], 0, dtype=torch.int32, device=x.device)

        windows = (None, None, None) if state is None else state.windows
        x, _, full_window, _ = self.attention[0](
            x, cos, sin, windows[0], global_kv, full_ids, start, query_resid)
        query_resid = self.attention[1].query_residual(x)
        reindex_ids = full_ids
        if candidates is not None:
            reindex_ids, _ = self.indexers[1](x, query_resid, index_key, cos, sin, visible, candidates)
        x, _, reindex_window, _ = self.attention[1](
            x, cos, sin, windows[1], global_kv, reindex_ids, start, query_resid)
        x, _, reuse_window, _ = self.attention[2](x, cos, sin, windows[2], global_kv, reindex_ids, start)
        next_state = V41AttentionState(end, compressor, global_kv, index_key,
                                       (full_window, reindex_window, reuse_window))
        return x, next_state, V41StepSelection(candidates, full_ids, reindex_ids)
