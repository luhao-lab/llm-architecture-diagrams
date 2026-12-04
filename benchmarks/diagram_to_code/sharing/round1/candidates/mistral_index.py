import math

import torch


def forward(q, compact_k, head_weights, counts, budget):
    """Compute causal index selections from the diagram's preprocessed inputs."""
    batch, query_length, heads, head_dim = q.shape
    key_length = compact_k.shape[1]
    result = torch.full(
        (batch, query_length, budget), -1, dtype=torch.int32, device=q.device
    )
    if query_length == 0 or key_length == 0 or budget == 0:
        return result

    scores = torch.einsum('bthd,bsd->bths', q, compact_k)
    scores = torch.relu(scores / math.sqrt(head_dim))
    scores = (scores * (head_weights / math.sqrt(heads)).unsqueeze(-1)).sum(dim=2)

    # The cumulative count after each physical slot also defines its rank ceiling.
    slot_counts = counts[:, 1:]
    increments = slot_counts - counts[:, :-1]
    boundaries = torch.where(increments > 1, slot_counts - 1, 0)
    lower_bounds = boundaries.cummax(dim=-1).values[:, -query_length:]
    upper_bounds = slot_counts[:, -query_length:]
    active_queries = increments[:, -query_length:] != 0
    ranks = torch.arange(key_length, device=q.device)
    valid = (
        (ranks >= lower_bounds.unsqueeze(-1))
        & (ranks < upper_bounds.unsqueeze(-1))
        & active_queries.unsqueeze(-1)
    )
    scores = scores.masked_fill(~valid, -torch.inf)

    k = min(key_length, budget)
    top_ranks = torch.topk(scores, k, dim=-1).indices
    top_valid = valid.gather(dim=-1, index=top_ranks)
    physical_ids = (
        torch.searchsorted(counts.contiguous(), top_ranks.reshape(batch, query_length * k), right=True)
        .reshape(batch, query_length, k)
        - 1
        + counts[:, :1].unsqueeze(-1)
    )
    result[:, :, :k] = physical_ids.masked_fill(~top_valid, -1).to(torch.int32)
    return result
