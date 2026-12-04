import math

import torch
import torch.nn.functional as F


def forward(x, proj_weight, input_scale, expert_gain, eps, k):
    d = x.shape[-1]
    flat_x = x.reshape(-1, d)
    norm_input = flat_x.float()
    normalized = norm_input * torch.rsqrt(norm_input.square().mean(dim=-1, keepdim=True) + eps)
    scaled = normalized.to(flat_x.dtype) * (input_scale / math.sqrt(d))
    scores = F.linear(scaled, proj_weight)
    probabilities = F.softmax(scores, dim=-1, dtype=torch.float32)
    selected, ids = torch.topk(probabilities, k, dim=-1, sorted=True)
    weights = (selected / selected.sum(dim=-1, keepdim=True)) * expert_gain[ids]
    return weights, ids
