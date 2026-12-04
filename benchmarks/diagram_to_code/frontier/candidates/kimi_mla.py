import math

import torch
import torch.nn.functional as F


def forward(x, q, kv, kv_up, gain, out, h, nope, shared, vd, eps, mask, prev_k, prev_v):
    batch, steps, _ = x.shape
    key_dim = nope + shared
    latent_rank = gain.numel()

    query = F.linear(x, q).reshape(batch, steps, h, key_dim).transpose(1, 2)
    compressed = F.linear(x, kv)
    latent, shared_key = compressed.split((latent_rank, shared), dim=-1)
    latent = latent * torch.rsqrt(latent.square().mean(dim=-1, keepdim=True) + eps)
    latent = latent * gain

    expanded = F.linear(latent, kv_up).reshape(batch, steps, h, nope + vd)
    expanded = expanded.transpose(1, 2)
    key_prefix, value = expanded.split((nope, vd), dim=-1)
    key_tail = shared_key.unsqueeze(1).expand(batch, h, steps, shared)
    key = torch.cat((key_prefix, key_tail), dim=-1)

    if prev_k is not None:
        key = torch.cat((prev_k, key), dim=2)
    if prev_v is not None:
        value = torch.cat((prev_v, value), dim=2)

    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(key_dim)
    if mask is not None:
        scores = scores + mask
    weights = torch.softmax(scores, dim=-1)
    attended = torch.matmul(weights, value)
    attended = attended.transpose(1, 2).reshape(batch, steps, h * vd)
    y = F.linear(attended, out)
    return y, key, value
