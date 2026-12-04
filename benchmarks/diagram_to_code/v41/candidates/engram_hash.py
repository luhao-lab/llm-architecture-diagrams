import torch


def forward(ids, token_map, mult, primes, offsets, pad, history, start, mask):
    batch, length = ids.shape
    layers, order = mult.shape
    heads = primes.shape[-1]

    # Store only compressed text IDs; image positions act as boundaries.
    compressed = token_map[ids]
    if mask is not None:
        compressed = torch.where(mask, compressed, -1)
    updated_history = history.clone()
    updated_history[:, start : start + length] = compressed

    # Once a lookback encounters a boundary, every earlier ID is padding.
    positions = start + torch.arange(length, device=ids.device)
    active = torch.ones((batch, length), dtype=torch.bool, device=ids.device)
    running_hash = torch.zeros((batch, length, layers), dtype=torch.int64, device=ids.device)
    blocks = []
    for lag in range(order):
        indices = positions - lag
        items = updated_history[:, indices.clamp_min(0)]
        active = active & (indices >= 0) & (items != -1)
        items = torch.where(active, items, pad)
        running_hash = running_hash ^ (items.unsqueeze(-1) * mult[:, lag])
        if lag > 0:
            buckets = torch.remainder(running_hash.unsqueeze(-1), primes[:, lag - 1, :])
            buckets = buckets + offsets[:, (lag - 1) * heads : lag * heads]
            blocks.append(buckets)

    if blocks:
        hash_ids = torch.cat(blocks, dim=-1)
    else:
        hash_ids = torch.empty((batch, length, layers, 0), dtype=torch.int64, device=ids.device)
    return hash_ids, updated_history
