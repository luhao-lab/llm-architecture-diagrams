"""Mathematical PyTorch reference transcribed from the PLE diagram."""

import math

import torch
import torch.nn.functional as F


def _rms_norm(x, weight, eps):
    """Normalize each D-dimensional stream with zero-centered learned scale."""
    compute = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    normalized = compute * torch.rsqrt(compute.square().mean(dim=-1, keepdim=True) + eps)
    return (normalized * (1 + weight.reshape(x.shape[-2:]))).to(x.dtype)


def ple_forward(h, ids, weights, multipliers, primes, offsets, eos_id,
                heads_per_order, dilation, eps=1e-6):
    """Return updated residual streams and the rows retrieved for each hash head.

    The order groups are 2-gram, 3-gram, etc., with each group's heads
    adjacent in primes and offsets. Position zero of multipliers corresponds
    to the current token. The input is unpadded with no preceding cache.
    """
    B, T, N, D = h.shape
    channels = N * D
    num_hash_heads = primes.numel()
    num_orders = num_hash_heads // heads_per_order
    ids = ids.to(dtype=torch.long)
    multipliers = multipliers.to(device=ids.device, dtype=torch.long)
    primes = primes.to(device=ids.device, dtype=torch.long)
    offsets = offsets.to(device=ids.device, dtype=torch.long)

    if T == 0:
        rows = ids.new_empty(B, T, num_hash_heads)
        return h, rows

    # EOS ends its current segment. The figure does not specify a separate
    # padding token ID, so use eos_id for missing or cross-boundary history.
    positions = torch.arange(T, device=ids.device).expand(B, T)
    eos_positions = torch.where(ids == eos_id, positions, -1)
    last_eos = eos_positions.cummax(dim=1).values
    segment_start = torch.cat((torch.zeros_like(last_eos[:, :1]),
                               last_eos[:, :-1] + 1), dim=1)

    mixed = ids * multipliers[0]
    rows_by_order = []
    for order_index in range(num_orders):
        lag = order_index + 1
        source = positions - lag
        history = ids.gather(1, source.clamp_min(0))
        history = torch.where(source >= segment_start, history, eos_id)
        mixed = torch.bitwise_xor(mixed, history * multipliers[lag])

        first_head = order_index * heads_per_order
        last_head = first_head + heads_per_order
        group_primes = primes[first_head:last_head]
        group_offsets = offsets[first_head:last_head]
        rows_by_order.append(mixed.unsqueeze(-1).remainder(group_primes) + group_offsets)

    rows = torch.cat(rows_by_order, dim=-1)
    embeddings = F.embedding(rows, weights["table"]).flatten(start_dim=-2)

    # Query is normalized original h, while key is an independent projection
    # for each residual stream and value is one projection shared by all streams.
    query = _rms_norm(h, weights["norm_query"], eps)
    key = F.linear(embeddings, weights["key"]).reshape(B, T, N, D)
    key = _rms_norm(key, weights["norm_key"], eps)
    value = F.linear(embeddings, weights["value"]).unsqueeze(-2)

    score = (query * key).sum(dim=-1, keepdim=True) / math.sqrt(D)
    signed_root = score.sign() * score.abs().clamp_min(1e-6).sqrt()
    u = signed_root.sigmoid() * value

    # The diagram specifies EOS reset for lexical lookup and padded-u masking
    # before conv. This unpadded reference uses ordinary causal convolution
    # over the whole input, with zero initial state and no convolution bias.
    conv_input = _rms_norm(u, weights["norm_conv"], eps)
    conv_input = conv_input.reshape(B, T, channels).transpose(1, 2)
    conv_weight = weights["conv"]
    left_padding = (conv_weight.shape[-1] - 1) * dilation
    convolution = F.conv1d(F.pad(conv_input, (left_padding, 0)),
                           conv_weight, dilation=dilation, groups=channels)
    convolution = F.silu(convolution).transpose(1, 2).reshape(B, T, N, D)

    return h + u + convolution, rows
