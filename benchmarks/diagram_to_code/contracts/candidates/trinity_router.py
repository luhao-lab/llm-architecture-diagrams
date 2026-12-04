import torch
import torch.nn.functional as F


def forward(x, gate_weight, expert_bias, topk, scale):
    tokens = x.reshape(-1, x.shape[-1])
    logits = F.linear(tokens, gate_weight)
    scores = torch.sigmoid(logits)
    corrected_scores = scores + expert_bias
    ids = torch.topk(corrected_scores, k=topk, dim=-1, sorted=True).indices
    selected_scores = torch.gather(scores, dim=-1, index=ids)
    weights = scale * selected_scores / (selected_scores.sum(dim=-1, keepdim=True) + 1e-20)
    return weights, ids
