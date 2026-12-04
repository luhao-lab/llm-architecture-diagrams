import math

import torch
import torch.nn.functional as F


def forward(x, ids, table, w, qg, kg, eps, mask):
    batch, tokens, streams, dim = x.shape
    residual = x.float()
    embeddings = table[ids].float().flatten(-2)
    projected = F.linear(embeddings, w.float())
    keys = projected[..., : streams * dim].reshape(batch, tokens, streams, dim)
    shared_value = projected[..., streams * dim :]

    query_rms = (residual.square().mean(dim=-1) + eps).sqrt()
    key_rms = (keys.square().mean(dim=-1) + eps).sqrt()
    numerator = (residual * keys * qg.float() * kg.float()).sum(dim=-1)
    dot = numerator / (math.sqrt(dim) * query_rms * key_rms)
    signed_sqrt = torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot)
    gate = signed_sqrt.sigmoid()
    if mask is not None:
        gate = gate.masked_fill(mask.unsqueeze(-1), 0.0)

    return residual + gate.unsqueeze(-1) * shared_value.unsqueeze(-2)
