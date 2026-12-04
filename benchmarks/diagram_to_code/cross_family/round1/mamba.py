"""Diagram-derived Mamba-2 scan, gate and grouped RMSNorm."""

import torch
from torch.nn import functional as F


def forward(x, b, c, dt, a_log, skip, dt_bias, z, norm_weight, initial_state, eps):
    """Return the pre-output-projection activations and final recurrent state.

    x, b and c have already passed through causal convolution and SiLU.
    dt and z are the raw input-projection branches.
    """
    batch_size, seq_len, heads, head_dim = x.shape
    groups, state_dim = b.shape[-2:]
    assert heads % groups == 0
    heads_per_group = heads // groups

    delta = F.softplus(dt + dt_bias)
    a = -torch.exp(a_log)
    b_heads = b.repeat_interleave(heads_per_group, dim=2)
    c_heads = c.repeat_interleave(heads_per_group, dim=2)
    state = initial_state
    if state is None:
        state = x.new_zeros(batch_size, heads, head_dim, state_dim)

    scan_outputs = []
    for t in range(seq_len):
        x_t = x[:, t]
        delta_t = delta[:, t]
        decay = torch.exp(delta_t * a)
        update = (
            delta_t[:, :, None, None]
            * x_t[..., None]
            * b_heads[:, t, :, None, :]
        )
        state = decay[:, :, None, None] * state + update
        read = (state * c_heads[:, t, :, None, :]).sum(dim=-1)
        scan_outputs.append(read + skip[None, :, None] * x_t)

    scan = torch.stack(scan_outputs, dim=1) if scan_outputs else x[:, :0]
    gated = scan * F.silu(z)

    # The graph identifies eight RMSNorm groups and eight B/C groups.
    # Use their common generalized group count with contiguous heads in each.
    grouped = gated.reshape(batch_size, seq_len, groups, heads_per_group * head_dim)
    normalized = grouped * torch.rsqrt(grouped.square().mean(dim=-1, keepdim=True) + eps)
    output = normalized.reshape(batch_size, seq_len, heads, head_dim)
    output = output * norm_weight.reshape(heads, head_dim)
    return output, state
