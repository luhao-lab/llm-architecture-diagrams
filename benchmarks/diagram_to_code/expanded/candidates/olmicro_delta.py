import math

import torch


def forward(q, k, v, g, b, initial_state=None):
    """Apply the Gated DeltaNet recurrence to projected Q, K and V."""
    batch_size, sequence_length, num_heads, key_dim = q.shape
    value_dim = v.shape[-1]

    q = q * torch.rsqrt(q.square().sum(dim=-1, keepdim=True) + 1e-6)
    q = q / math.sqrt(key_dim)
    k = k * torch.rsqrt(k.square().sum(dim=-1, keepdim=True) + 1e-6)

    decay = g.exp()
    beta = 2 * b.sigmoid()
    if initial_state is None:
        state = v.new_zeros(batch_size, num_heads, key_dim, value_dim)
    else:
        state = initial_state

    outputs = []
    for t in range(sequence_length):
        key = k[:, t]
        query = q[:, t]
        state = state * decay[:, t, :, None, None]

        prediction = (state * key.unsqueeze(-1)).sum(dim=-2)
        correction = beta[:, t, :, None] * (v[:, t] - prediction)
        state = state + key.unsqueeze(-1) * correction.unsqueeze(-2)

        output = (state * query.unsqueeze(-1)).sum(dim=-2)
        outputs.append(output)

    if outputs:
        output = torch.stack(outputs, dim=1)
    else:
        output = v[:, :0]
    return output, state
