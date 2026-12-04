import math

import torch


def forward(q, k, positions, short, long, original, target, theta, seq_len):
    rotary_dim = 2 * len(short)
    if seq_len is None:
        seq_len = positions.max().item() + 1
    factors = short if seq_len <= original else long
    factors = torch.tensor(factors, dtype=torch.float32, device=q.device)
    exponent = torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=q.device) / rotary_dim
    inv_freq = 1.0 / (factors * theta ** exponent)
    angles = positions.to(device=q.device, dtype=torch.float32).unsqueeze(-1) * inv_freq
    angles = torch.cat((angles, angles), dim=-1)
    amplitude = math.sqrt(1 + math.log(target / original) / math.log(original)) if target > original else 1.0
    cos = (angles.cos() * amplitude).to(q.dtype)
    sin = (angles.sin() * amplitude).to(q.dtype)

    def apply_rotary(x):
        x_rot = x[..., :rotary_dim]
        x_left, x_right = x_rot.chunk(2, dim=-1)
        rotated = torch.cat((-x_right, x_left), dim=-1)
        out_rot = x_rot * cos[:, None].to(x.dtype) + rotated * sin[:, None].to(x.dtype)
        return torch.cat((out_rot, x[..., rotary_dim:]), dim=-1)

    return apply_rotary(q), apply_rotary(k), cos, sin
