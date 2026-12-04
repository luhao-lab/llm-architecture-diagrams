"""Diagram-derived discrete DSA indexer core."""

import math

import torch


@torch.no_grad()
def forward(q, k, weights, valid_mask, topk):
    batch_size, query_length, num_heads, head_dim = q.shape
    key_length = k.shape[1]

    # Each query head scores a shared index key independently.
    dots = torch.einsum("bthd,bsd->bths", q, k) / math.sqrt(head_dim)
    head_scores = dots.relu() * (weights / math.sqrt(num_heads)).unsqueeze(-1)
    scores = head_scores.sum(dim=2)

    # The eligibility mask defines the candidates, including causality.
    scores = scores.masked_fill(~valid_mask, -torch.inf)
    candidate_count = min(topk, key_length)
    indices = scores.topk(candidate_count, dim=-1).indices
    indices = indices.masked_fill(~valid_mask.gather(-1, indices), -1)

    if candidate_count < topk:
        padding = indices.new_full(
            (batch_size, query_length, topk - candidate_count), -1
        )
        indices = torch.cat((indices, padding), dim=-1)

    return indices
