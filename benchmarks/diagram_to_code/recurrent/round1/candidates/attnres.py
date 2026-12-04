import math

import torch


def forward(bank, partial, query, eps):
    states = torch.cat((bank, partial.unsqueeze(-2)), dim=-2)
    states_fp32 = states.float()
    normalized = states_fp32 * torch.rsqrt(
        states_fp32.square().mean(dim=-1, keepdim=True) + eps
    )
    logits = torch.einsum("qd,btkd->btqk", query.float(), normalized)
    logits = logits / math.sqrt(states.shape[-1])
    weights = logits.softmax(dim=-1)
    retrieved = torch.einsum("btqk,btkd->btqd", weights, normalized)
    return retrieved.to(partial.dtype)
