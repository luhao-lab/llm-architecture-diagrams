import torch
import torch.nn.functional as F


def forward(x, w, bias, k, scale):
    scores = torch.sigmoid(F.linear(x.float(), w.float()))
    corrected_scores = scores + bias.float()
    weights, ids = torch.topk(corrected_scores, k, dim=-1)
    if k > 1:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    weights = weights * scale
    return ids, weights
