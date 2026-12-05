"""Unfused sparse MoE: router policies, reusable SwiGLU experts and dispatch."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .decoder import SwiGLU


def flatten_tokens(x):
    return x.reshape(-1, x.shape[-1])


def restore_tokens(x, original):
    return x.reshape(original.shape)


def normalize_selected(weights, eps=0.0):
    return weights / (weights.sum(dim=-1, keepdim=True) + eps)


def fp32_router_projection(x, weight):
    return F.linear(x.float(), weight.float())


def cast_weights(weights, logits):
    return weights.to(logits.dtype)


def select_indices(scores, top_k):
    return torch.topk(scores, top_k, dim=-1, sorted=False).indices


def grouped_choice(scores, groups, selected_groups):
    """Choose groups using the sum of the top-two corrected expert scores."""
    grouped = scores.reshape(-1, groups, scores.shape[-1] // groups)
    group_scores = grouped.topk(2, dim=-1).values.sum(dim=-1)
    indices = group_scores.topk(selected_groups, dim=-1, sorted=False).indices
    mask = torch.zeros_like(group_scores).scatter_(1, indices, 1).bool()
    allowed = mask.unsqueeze(-1).expand_as(grouped).reshape_as(scores)
    return scores.masked_fill(~allowed, float("-inf"))


class SoftmaxRouter(nn.Module):
    """Qwen3 MoE: select and optionally normalize softmax probabilities."""

    def __init__(self, hidden, experts, top_k, *, normalize=True, device=None, dtype=None):
        super().__init__()
        if not 0 < top_k <= experts:
            raise ValueError("Top-K must fit the expert bank")
        self.projection = nn.Linear(hidden, experts, bias=False, device=device, dtype=dtype)
        self.top_k, self.normalize = top_k, normalize

    def forward(self, x):
        logits = self.projection(x)
        probabilities = F.softmax(logits, dim=-1, dtype=torch.float32)
        weights, indices = torch.topk(probabilities, self.top_k, dim=-1)
        if self.normalize:
            weights = normalize_selected(weights)
        return logits, cast_weights(weights, logits), indices


class GroupedSigmoidRouter(nn.Module):
    """DeepSeek/GLM: correction bias selects experts, raw sigmoid scores weight them."""

    def __init__(self, hidden, experts, top_k, *, groups, selected_groups,
                 normalize=True, scaling=1.0, device=None):
        super().__init__()
        if (groups < 1 or experts % groups or experts // groups < 2
                or not 0 < selected_groups <= groups
                or not 0 < top_k <= selected_groups * (experts // groups)):
            raise ValueError("Invalid expert group or Top-K configuration")
        self.projection = nn.Linear(hidden, experts, bias=False, device=device, dtype=torch.float32)
        self.register_buffer("correction_bias", torch.zeros(experts, device=device, dtype=torch.float32))
        self.top_k, self.groups, self.selected_groups = top_k, groups, selected_groups
        self.normalize, self.scaling = normalize, scaling

    def forward(self, x):
        logits = fp32_router_projection(x, self.projection.weight)
        scores = logits.sigmoid()
        corrected = scores + self.correction_bias
        eligible = grouped_choice(corrected, self.groups, self.selected_groups)
        indices = select_indices(eligible, self.top_k)
        weights = scores.gather(1, indices)
        if self.normalize:
            weights = normalize_selected(weights, 1e-20)
        return logits, weights * self.scaling, indices


class ExpertBank(nn.Module):
    """Dispatch selected token/slot pairs to independent SwiGLU experts."""

    def __init__(self, hidden, width, experts, *, device=None, dtype=None):
        super().__init__()
        self.experts = nn.ModuleList(
            SwiGLU(hidden, width, device=device, dtype=dtype) for _ in range(experts)
        )

    def forward(self, tokens, indices, weights):
        output = torch.zeros_like(tokens)
        for expert_id, expert in enumerate(self.experts):
            token, slot = torch.where(indices == expert_id)
            if token.numel() == 0:
                continue
            result = expert(tokens[token]) * weights[token, slot, None]
            output = output.index_add(0, token, result.to(output.dtype))
        return output


class SparseMoE(nn.Module):
    """Combine routed experts and an optional always-active shared SwiGLU."""

    def __init__(self, router, experts, shared=None):
        super().__init__()
        self.router = router
        self.experts = experts
        self.shared = shared

    def forward(self, x):
        tokens = flatten_tokens(x)
        _, weights, indices = self.router(tokens)
        output = restore_tokens(self.experts(tokens, indices, weights), x)
        if self.shared is not None:
            output = output + self.shared(x)
        return output


def build_moe(config, *, device=None, dtype=None):
    kind = config["model_type"]
    hidden, width = config["hidden_size"], config["moe_intermediate_size"]
    top_k = config["num_experts_per_tok"]
    if config.get("hidden_act") != "silu":
        raise ValueError("Only SwiGLU experts have been reviewed")
    if kind == "qwen3_moe":
        experts = config["num_experts"]
        router = SoftmaxRouter(hidden, experts, top_k, normalize=config["norm_topk_prob"],
                               device=device, dtype=dtype)
        shared = None
    elif kind in ("deepseek_v3", "deepseek_v32", "glm4_moe", "glm_moe_dsa"):
        experts = config["n_routed_experts"]
        router = GroupedSigmoidRouter(
            hidden, experts, top_k, groups=config["n_group"], selected_groups=config["topk_group"],
            normalize=config["norm_topk_prob"], scaling=config["routed_scaling_factor"], device=device)
        shared = SwiGLU(hidden, config["n_shared_experts"] * width, device=device, dtype=dtype)
    else:
        raise ValueError(f"Unreviewed MoE family: {kind}")
    return SparseMoE(router, ExpertBank(hidden, width, experts, device=device, dtype=dtype), shared)
