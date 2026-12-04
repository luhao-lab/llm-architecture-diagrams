import math

import torch


@torch.no_grad()
def forward(q, k, gates, ape, w, counts, budget, g, prior_bank, prior_tail):
    """Reference implementation of grouped index-key pooling and token selection."""
    B, T, H, D = q.shape
    counts = counts.to(device=q.device, dtype=torch.long)
    if counts.ndim == 1:
        counts = counts.unsqueeze(0).expand(B, -1)
    current = counts[:, -(T + 1):]
    increments = current[:, 1:] - current[:, :-1]
    valid = increments != 0
    query_count = torch.where(valid, current[:, 1:], 0)
    past_count = current[:, 0]
    end_count = current[:, -1]
    past_complete = past_count // g
    end_complete = end_count // g
    end_groups = (end_count + g - 1) // g

    old_groups = prior_bank.shape[1] if prior_bank is not None else 0
    G = max(old_groups, int(end_groups.max().item()))
    bank = k.new_zeros((B, G, D))
    if prior_bank is not None:
        bank[:, :old_groups] = prior_bank

    raw_tokens = torch.cat((k, gates), dim=-1)
    tail = raw_tokens.new_zeros((B, g, 2 * D))
    pool_dtype = torch.float64 if raw_tokens.dtype == torch.float64 else torch.float32
    for b in range(B):
        first_group = int(past_complete[b].item())
        stop_group = int(end_groups[b].item())
        group_count = stop_group - first_group
        if group_count == 0:
            continue

        # The first group may already contain raw tokens from the previous call.
        raw = raw_tokens.new_zeros((group_count * g, 2 * D))
        old_remainder = int(past_count[b].item()) % g
        if prior_tail is not None and old_remainder:
            raw[:old_remainder] = prior_tail[b, :old_remainder]
        ranks = current[b, 1:][valid[b]] - 1
        raw[ranks - first_group * g] = raw_tokens[b, valid[b]]

        grouped = raw.reshape(group_count, g, 2 * D)
        keys = grouped[..., :D].to(pool_dtype)
        logits = grouped[..., D:].to(pool_dtype) + ape.to(pool_dtype)
        pool_weights = logits.softmax(dim=1)
        bank[b, first_group:stop_group] = (pool_weights * keys).sum(dim=1)

        # Return the unfinished group in its raw key/gate representation.
        if int(end_count[b].item()) % g:
            tail[b] = grouped[-1]

    complete = query_count // g
    starts = torch.where(increments > 1, query_count - 1, 0)
    packed_start = starts.cummax(dim=1).values
    first_group = packed_start // g

    score_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    dot = torch.einsum("bthd,bgd->bthg", q.to(score_dtype), bank.to(score_dtype))
    weighted_scores = (torch.relu(dot / math.sqrt(D)) * (w.to(score_dtype) / math.sqrt(H)).unsqueeze(-1)).sum(dim=2)
    group_id = torch.arange(G, device=q.device)
    selectable = (group_id >= first_group.unsqueeze(-1)) & (group_id < complete.unsqueeze(-1))
    weighted_scores = weighted_scores.masked_fill(~selectable, -torch.inf)

    # Expand selected complete groups into consecutive token ranks.
    actual_topk = min(budget // g, G)
    ranks = torch.full((B, T, budget + g - 1), -1, device=q.device, dtype=torch.long)
    if actual_topk:
        top_scores, top_groups = torch.topk(weighted_scores, actual_topk, dim=-1)
        offsets = torch.arange(g, device=q.device)
        selected = top_groups.unsqueeze(-1) * g + offsets
        selected = selected.masked_fill(torch.isneginf(top_scores).unsqueeze(-1), -1)
        ranks[..., :actual_topk * g] = selected.flatten(-2)

    # The partially collected current group is included independently of top-k.
    tail_ranks = complete.unsqueeze(-1) * g + torch.arange(g - 1, device=q.device)
    ranks[..., budget:] = tail_ranks.masked_fill(tail_ranks >= query_count.unsqueeze(-1), -1)

    # Map valid-token ranks onto physical KV slots using the full counts vector.
    flat_ranks = ranks.reshape(B, T * (budget + g - 1))
    physical = torch.searchsorted(counts.contiguous(), flat_ranks.contiguous(), right=True)
    physical = physical - 1 + counts[0, 0]
    physical = physical.masked_fill(flat_ranks < 0, -1)
    ids = physical.reshape(B, T, budget + g - 1).to(torch.int32)
    return ids, bank, tail
