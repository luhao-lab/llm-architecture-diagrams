import torch
import torch.nn.functional as F


def forward(q, latent, rotated_key, kv_up_weight, nope, value_dim,
            positions, scale, bias):
    batch, heads, query_length, head_dim = q.shape
    source_length = latent.shape[2]

    # The input is the selected source bank, own or shared; expansion uses
    # the consumer layer's projection in either case.
    kv = F.linear(latent.squeeze(1), kv_up_weight)
    kv = kv.reshape(batch, source_length, heads, nope + value_dim)
    kv = kv.transpose(1, 2)
    nonrotary_key, value = kv.split((nope, value_dim), dim=-1)
    key = torch.cat((nonrotary_key,
                     rotated_key.expand(-1, heads, -1, -1)), dim=-1)

    # The diagram gives a distinct affine log-position scale for each head.
    log_positions = torch.log1p(positions.to(dtype=scale.dtype))
    q_factor = (scale[None, :, None] * log_positions[:, None, :]
                + bias[None, :, None])
    scaled_q = q * q_factor.unsqueeze(-1).to(dtype=q.dtype)

    return scaled_q, key, value
