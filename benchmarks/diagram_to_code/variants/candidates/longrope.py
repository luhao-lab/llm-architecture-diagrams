import math

import torch


def forward(q, k, positions, short, long, original, target, theta, seq_len):
    if seq_len is None:
        seq_len = int(positions.max().item()) + 1 if positions.numel() else 0

    factors = short if seq_len <= original else long
    rotary_dim = 2 * len(factors)
    factors = torch.tensor(factors, dtype=torch.float32, device=q.device)
    exponent = torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=q.device) / rotary_dim
    inv_freq = 1.0 / (factors * theta ** exponent)

    angles = positions.to(device=q.device, dtype=torch.float32).unsqueeze(-1) * inv_freq
    angles = torch.cat((angles, angles), dim=-1)
    amplitude = 1.0
    if target > original:
        amplitude = math.sqrt(1.0 + math.log(target / original) / math.log(original))
    cos = (angles.cos() * amplitude).to(q.dtype)
    sin = (angles.sin() * amplitude).to(q.dtype)

    def rotate(x):
        rotary = x[..., :rotary_dim]
        first, second = rotary.chunk(2, dim=-1)
        rotated_half = torch.cat((-second, first), dim=-1)
        transformed = rotary * cos.unsqueeze(1) + rotated_half * sin.unsqueeze(1)
        return torch.cat((transformed, x[..., rotary_dim:]), dim=-1)

    return rotate(q), rotate(k), cos, sin
