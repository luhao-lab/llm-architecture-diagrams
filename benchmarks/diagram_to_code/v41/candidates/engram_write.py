import math

import torch
import torch.nn.functional as F


def forward(x, ids, table, w, qg, kg, eps, mask):
    batch, length, streams, width = x.shape
    memory = table[ids].float().flatten(start_dim=-2)
    projected = F.linear(memory, w.float()).reshape(batch, length, streams + 1, width)
    keys = projected[:, :, :streams, :]
    value = projected[:, :, streams, :]
    residual = x.float()

    query_rms = (residual.square().mean(dim=-1) + eps).sqrt()
    key_rms = (keys.square().mean(dim=-1) + eps).sqrt()
    weighted_dot = (residual * keys * qg.float() * kg.float()).sum(dim=-1)
    dot = weighted_dot / (math.sqrt(width) * query_rms * key_rms)
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
    if mask is not None:
        gate = gate.masked_fill(~mask.unsqueeze(-1), 0.0)
    return residual + gate.unsqueeze(-1) * value.unsqueeze(-2)
