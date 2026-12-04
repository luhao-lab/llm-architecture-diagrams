import math

import torch
import torch.nn.functional as F


def forward(x, proj_weight, input_scale, expert_gain, eps, k):
    hidden_size = x.shape[-1]
    flat_x = x.reshape(-1, hidden_size)
    norm_x = flat_x.float()
    norm_x = norm_x * torch.rsqrt(norm_x.square().mean(dim=-1, keepdim=True) + eps)
    norm_x = norm_x.to(flat_x.dtype)
    router_input = norm_x * input_scale / math.sqrt(hidden_size)
    scores = F.linear(router_input, proj_weight)
    probabilities = F.softmax(scores, dim=-1, dtype=torch.float32)
    weights, ids = torch.topk(probabilities, k, dim=-1, largest=True, sorted=True)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    weights = weights * expert_gain[ids]
    return weights, ids
