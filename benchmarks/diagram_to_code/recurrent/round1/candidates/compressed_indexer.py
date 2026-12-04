import math

import torch


def _packed_layout(mask, batch, query_length, device):
    """Interpret a packed 1-D mask as cumulative sequence boundaries.

    Tokenwise segment labels are also accepted when boundaries cannot apply.
    """
    mask = mask.to(device=device, dtype=torch.long)
    values = mask.tolist()
    if not values:
        boundaries = [0, query_length]
    elif values[0] == 0 and values[-1] >= query_length and all(
        a < b for a, b in zip(values, values[1:])
    ):
        boundaries = values
    elif len(values) != query_length and all(v > 0 for v in values) and sum(values) >= query_length:
        boundaries = [0]
        for length in values:
            boundaries.append(boundaries[-1] + length)
    else:
        boundaries = [0]
        boundaries.extend(i for i in range(1, len(values)) if values[i] != values[i - 1])
        boundaries.append(len(values))

    total = boundaries[-1]
    cumulative = torch.arange(total + 1, device=device).expand(batch, -1)
    positions = torch.arange(total - query_length, total, device=device)
    starts = torch.zeros(query_length, dtype=torch.long, device=device)
    for start, end in zip(boundaries, boundaries[1:]):
        starts[(positions >= start) & (positions < end)] = start
    return cumulative, starts.expand(batch, -1)


@torch.no_grad()
def forward(q, k, gates, ape, w, counts, budget, g, prior_bank, prior_tail):
    """Group valid keys, score complete groups, and select original token slots."""
    batch, time, heads, dim = q.shape
    device = q.device
    if counts.ndim == 1:
        cumulative, sequence_starts = _packed_layout(counts, batch, time, device)
    else:
        cumulative = counts.to(device=device, dtype=torch.long)
        sequence_starts = torch.zeros((batch, time), dtype=torch.long, device=device)

    first_query_slot = cumulative.shape[1] - time - 1
    past_counts = cumulative[:, first_query_slot]
    final_counts = cumulative[:, -1]
    query_counts = cumulative[:, first_query_slot + 1 :]
    query_valid = query_counts > cumulative[:, first_query_slot:-1]

    groups = (int(final_counts.max()) + g - 1) // g
    if prior_bank is not None:
        groups = max(groups, prior_bank.shape[1])
    bank = k.new_zeros((batch, groups, dim))
    tail = k.new_zeros((batch, g, 2 * dim))
    ids = torch.full((batch, time, budget + g - 1), -1, dtype=torch.int32, device=device)

    for b in range(batch):
        past = int(past_counts[b])
        end = int(final_counts[b])
        previous_full = past // g
        if prior_bank is not None:
            bank[b, :previous_full] = prior_bank[b, :previous_full]

        # The incomplete group must be recomputed after new keys arrive.
        # Each raw slot stores the normalized key and its projected gate.
        raw = k.new_zeros((groups - previous_full, g, 2 * dim))
        flat = raw.view(-1, 2 * dim)
        if prior_tail is not None and past % g:
            flat[: past % g] = prior_tail[b, : past % g]
        ranks = query_counts[b, query_valid[b]] - 1 - previous_full * g
        flat[ranks] = torch.cat((k[b, query_valid[b]], gates[b, query_valid[b]]), dim=-1)

        if raw.shape[0]:
            group_keys, group_gates = raw.split(dim, dim=-1)
            weights = torch.softmax(group_gates + ape, dim=1)
            bank[b, previous_full:] = (weights * group_keys).sum(dim=1)
        if end % g:
            tail[b] = raw[end // g - previous_full]

        if groups:
            dot = torch.einsum("thd,nd->thn", q[b], bank[b]) / math.sqrt(dim)
            scores = (dot.relu() * (w[b] / math.sqrt(heads)).unsqueeze(-1)).sum(dim=1)
            starts = torch.arange(groups, device=device) * g
            allowed = (starts[None, :] + g <= query_counts[b, :, None]) & (
                starts[None, :] >= sequence_starts[b, :, None]
            )
            scores = scores.masked_fill(~allowed, -torch.inf)
            top_groups = min(budget // g, groups)
            if top_groups:
                selected = torch.topk(scores, top_groups, dim=-1).indices
                selected_valid = allowed.gather(1, selected)
                selected_ranks = selected[:, :, None] * g + torch.arange(g, device=device)
                selected_ranks = selected_ranks.masked_fill(~selected_valid[:, :, None], -1)
                ids[b, :, : top_groups * g] = selected_ranks.reshape(time, -1).to(torch.int32)

        # The raw unfinished group is included independently of the group budget.
        if g > 1:
            unfinished = (query_counts[b] // g * g)[:, None] + torch.arange(g - 1, device=device)
            unfinished_valid = (unfinished < query_counts[b, :, None]) & (
                unfinished >= sequence_starts[b, :, None]
            )
            ids[b, :, budget:] = unfinished.masked_fill(~unfinished_valid, -1).to(torch.int32)

        # Convert logical valid-token ranks back to physical, possibly padded slots.
        ranks = ids[b].to(torch.long)
        prefix = cumulative[b, 0]
        positions = torch.searchsorted(cumulative[b].contiguous(), ranks.contiguous(), right=True) - 1 + prefix
        positions = torch.where(ranks < prefix, ranks, positions)
        ids[b] = positions.masked_fill(ranks < 0, -1).to(torch.int32)

    return ids, bank, tail
