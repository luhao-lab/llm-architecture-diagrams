import torch
import torch.nn.functional as F


def forward(kv_latent, rotated_key, weight, nope, value_dim, positions, beta, base):
    batch_size, _, token_count, _ = kv_latent.shape
    head_dim = nope + value_dim
    num_heads = weight.shape[0] // head_dim

    expanded = F.linear(kv_latent.squeeze(1), weight)
    expanded = expanded.reshape(batch_size, token_count, num_heads, head_dim)
    expanded = expanded.transpose(1, 2)
    nonrotary_key, value = expanded.split((nope, value_dim), dim=-1)
    key = torch.cat((nonrotary_key, rotated_key.expand(-1, num_heads, -1, -1)), dim=-1)

    position_buckets = torch.div(positions, base, rounding_mode='floor')
    qscale = 1 + beta * torch.log1p(position_buckets.float())
    return key, value, qscale[:, None, :, None]
