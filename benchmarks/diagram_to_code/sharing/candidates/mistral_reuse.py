import torch
import torch.nn.functional as F


def forward(q, latent, rotated_key, kv_up_weight, nope, value_dim,
            positions, scale, bias):
    batch, heads, query_tokens, head_dim = q.shape
    source_tokens = latent.shape[2]

    # Each consumer expands the producer's cached latent with its own weights.
    expanded = F.linear(latent[:, 0], kv_up_weight)
    expanded = expanded.reshape(batch, source_tokens, heads, nope + value_dim)
    expanded = expanded.transpose(1, 2)
    key_nope, value = expanded.split((nope, value_dim), dim=-1)

    # A rotary producer has one rotated key shared across heads.
    # The NoPE path has a zero-width rotated key.
    key_rope = rotated_key.expand(batch, heads, source_tokens, -1)
    key = torch.cat((key_nope, key_rope), dim=-1)

    # Apply a separate position-dependent query multiplier to every head.
    position_log = torch.log1p(positions.to(dtype=q.dtype))[:, None, :, None]
    multiplier = (
        scale.reshape(1, heads, 1, 1) * position_log
        + bias.reshape(1, heads, 1, 1)
    )
    scaled_q = q * multiplier

    return scaled_q, key, value
