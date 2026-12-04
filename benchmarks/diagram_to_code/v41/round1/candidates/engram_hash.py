import torch


def forward(ids, token_map, mult, primes, offsets, pad, history, start, mask):
    batch, length = ids.shape
    layers, n = mult.shape
    heads = primes.shape[-1]

    # Keep dead positions distinct from the normalized padding token in history.
    # Masked raw IDs need not be valid indices into token_map.
    if mask is None:
        compressed = token_map[ids]
    else:
        compressed = token_map[ids.masked_fill(mask, 0)].masked_fill(mask, -1)

    updated_history = history.clone()
    updated_history[:, start : start + length] = compressed

    positions = torch.arange(start, start + length, device=ids.device)
    live = torch.ones_like(ids, dtype=torch.bool)
    rolling_hash = torch.zeros((batch, length, layers), dtype=torch.int64, device=ids.device)
    output = []

    for lookback in range(n):
        indices = positions - lookback
        previous = updated_history[:, indices.clamp_min(0)]
        # A boundary pads this position and every more distant lookback.
        live = live & (indices >= 0).unsqueeze(0) & (previous >= 0)
        token = torch.where(live, previous, pad)
        rolling_hash = rolling_hash ^ (token.unsqueeze(-1) * mult[:, lookback])
        if lookback > 0:
            buckets = torch.remainder(rolling_hash.unsqueeze(-1), primes[:, lookback - 1, :])
            offset_start = (lookback - 1) * heads
            output.append(buckets + offsets[:, offset_start : offset_start + heads])

    return torch.cat(output, dim=-1), updated_history
