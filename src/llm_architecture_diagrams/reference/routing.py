"""Compositional routed FFNs with explicit precision and routing semantics.

Router input is [tokens, hidden]. Return `(logits, weights, indices)` with
weights/indices [tokens, K]; no hidden routing state. MoE input/output is
[B,T,hidden]. All expert execution is unfused, local PyTorch.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .decoder import SwiGLU
from .ffn import ClippedSwiGLU, ReLU2FFN
from .moe import (ExpertBank, GroupedSigmoidRouter, SoftmaxRouter, SparseMoE,
                  build_moe, flatten_tokens, normalize_selected, restore_tokens)


class ComposableExpertBank(ExpertBank):
    """Supply per-expert submodules, reusing the pilot token/slot dispatcher."""

    def __init__(self, experts):
        nn.Module.__init__(self)
        self.experts = nn.ModuleList(experts)
        if not len(self.experts):
            raise ValueError("Expert bank must contain at least one expert")


class LogitTopKRouter(nn.Module):
    """GPT-OSS: bias -> top-k logits -> softmax over selected logits only."""

    def __init__(self, hidden, experts, top_k, *, bias=True, device=None, dtype=None):
        super().__init__()
        if not 0 < top_k <= experts:
            raise ValueError("Top-K must fit the expert bank")
        self.projection = nn.Linear(hidden, experts, bias=bias, device=device, dtype=dtype)
        self.top_k = top_k

    def forward(self, x):
        logits = self.projection(x)
        selected, indices = logits.topk(self.top_k, dim=-1)
        weights = F.softmax(selected, dim=-1, dtype=selected.dtype)
        return logits, weights, indices


class SigmoidRouter(nn.Module):
    """Ungrouped corrected sigmoid routing (MiniMax M2).

    Projection runs in the parameter dtype; score conversion happens *after*
    projection. Bias is used for expert selection only, not as a weight.
    """

    def __init__(self, hidden, experts, top_k, *, normalize=True, scaling=1.0,
                 eps=0.0, device=None, dtype=None):
        super().__init__()
        if not 0 < top_k <= experts:
            raise ValueError("Top-K must fit the expert bank")
        self.projection = nn.Linear(hidden, experts, bias=False, device=device, dtype=dtype)
        self.register_buffer("correction_bias", torch.zeros(experts, device=device, dtype=torch.float32))
        self.top_k, self.normalize, self.scaling, self.eps = top_k, normalize, scaling, eps

    def forward(self, x):
        logits = self.projection(x.to(self.projection.weight.dtype))
        scores = logits.float().sigmoid()
        indices = (scores + self.correction_bias).topk(self.top_k, dim=-1, sorted=False).indices
        weights = scores.gather(-1, indices)
        if self.normalize:
            weights = normalize_selected(weights, self.eps)
        return logits, weights * self.scaling, indices


class FP32SoftmaxRouter(SoftmaxRouter):
    """Mixtral: softmax and selected weights stay FP32 after projection."""

    def forward(self, x):
        logits = self.projection(x)
        probabilities = F.softmax(logits.float(), dim=-1)
        weights, indices = probabilities.topk(self.top_k, dim=-1)
        if self.normalize:
            weights = normalize_selected(weights)
        return logits, weights, indices


class GatedSharedExpert(nn.Module):
    """Qwen3.5/Qwen4: a scalar sigmoid gate on the always-active dense expert."""

    def __init__(self, hidden, expert, *, device=None, dtype=None):
        super().__init__()
        self.expert = expert
        self.gate = nn.Linear(hidden, 1, bias=False, device=device, dtype=dtype)

    def forward(self, x):
        return self.gate(x).sigmoid() * self.expert(x)


class LatentMoE(SparseMoE):
    """Nemotron-H: route on the original hidden, dispatch in a latent space.

    The always-active shared MLP still sees the original hidden. Projection
    before routing would change both scores and conditional expert semantics.
    """

    def __init__(self, router, experts, latent_down, latent_up, shared=None):
        super().__init__(router, experts, shared)
        self.latent_down, self.latent_up = latent_down, latent_up

    def forward(self, x):
        tokens = flatten_tokens(x)
        _, weights, indices = self.router(tokens)
        latent = self.latent_down(tokens)
        routed = self.experts(latent, indices, weights)
        output = restore_tokens(self.latent_up(routed), x)
        if self.shared is not None:
            output = output + self.shared(x)
        return output


def _grouped(config, *, device):
    count = config.get("n_routed_experts", config.get("num_local_experts"))
    return GroupedSigmoidRouter(config["hidden_size"], count, config["num_experts_per_tok"],
                                groups=config["n_group"], selected_groups=config["topk_group"],
                                normalize=config["norm_topk_prob"],
                                scaling=config["routed_scaling_factor"], device=device)


def build_routed_ffn(config, *, device=None, dtype=None):
    """Build the *routed FFN branch*, not the full residual/model.

    Config input is the text configuration (not a multimodal wrapper). Unsupported
    families fail closed; training-time nonzero router jitter is not modeled.
    """
    kind = config["model_type"]
    if kind in ("qwen3_moe", "deepseek_v3", "deepseek_v32", "glm4_moe", "glm_moe_dsa"):
        return build_moe(config, device=device, dtype=dtype)
    if config.get("router_jitter_noise", 0.0):
        raise ValueError("Nonzero training jitter is not reviewed in this reference")
    hidden, top_k = config["hidden_size"], config["num_experts_per_tok"]
    factory = dict(device=device, dtype=dtype)
    if kind in ("qwen3_5_moe_text", "qwen4_moe_text") and config["hidden_act"] == "silu":
        count, width = config["num_experts"], config["moe_intermediate_size"]
        router = SoftmaxRouter(hidden, count, top_k, normalize=config.get("norm_topk_prob", True), **factory)
        shared = GatedSharedExpert(hidden, SwiGLU(hidden, config["shared_expert_intermediate_size"], **factory),
                                   **factory)
        return SparseMoE(router, ExpertBank(hidden, width, count, **factory), shared)
    if kind in ("mixtral", "minimax_m2") and config["hidden_act"] == "silu":
        count, width = config["num_local_experts"], config["intermediate_size"]
        router_type = FP32SoftmaxRouter if kind == "mixtral" else SigmoidRouter
        return SparseMoE(router_type(hidden, count, top_k, **factory),
                         ExpertBank(hidden, width, count, **factory))
    if kind == "gpt_oss":
        count, width = config["num_local_experts"], config["intermediate_size"]
        router = LogitTopKRouter(hidden, count, top_k, **factory)
        experts = ComposableExpertBank(ClippedSwiGLU(
            hidden, width, limit=config["swiglu_limit"], alpha=config.get("swiglu_alpha", 1.702),
            up_offset=1.0, bias=True, separate_bias=True, **factory) for _ in range(count))
        return SparseMoE(router, experts)
    if kind == "nemotron_h" and config["mlp_hidden_act"] == "relu2":
        count, width = config["n_routed_experts"], config["moe_intermediate_size"]
        latent = config.get("moe_latent_size")
        bias = config.get("mlp_bias", False)
        router = _grouped(config, device=device)
        experts = ComposableExpertBank(ReLU2FFN(latent or hidden, width, **factory) for _ in range(count))
        shared = ReLU2FFN(hidden, config["moe_shared_expert_intermediate_size"], bias=bias, **factory)
        if latent is None:
            return SparseMoE(router, experts, shared)
        return LatentMoE(router, experts, nn.Linear(hidden, latent, bias=bias, **factory),
                         nn.Linear(latent, hidden, bias=bias, **factory), shared)
    if kind in ("hy_v4", "hy_v4_vl") and config["hidden_act"] == "silu":
        # Pinned HYV4VLExperts always applies the clamp; only use reviewed positive limits.
        count = config.get("n_routed_experts", config.get("num_local_experts"))
        width, limit = config["moe_intermediate_size"], config["swiglu_limit"]
        router = _grouped(config, device=device)
        experts = ComposableExpertBank(ClippedSwiGLU(hidden, width, limit=limit, **factory)
                                        for _ in range(count))
        shared = SwiGLU(hidden, config["n_shared_experts"] * width, **factory)
        return SparseMoE(router, experts, shared)
    raise ValueError(f"Unreviewed routed FFN family: {kind}")


def example_gated_shared_moe():
    """Reduced example for the graph compiler; not a model configuration."""
    config = dict(model_type="qwen3_5_moe_text", hidden_act="silu", hidden_size=12,
                  moe_intermediate_size=16, shared_expert_intermediate_size=14,
                  num_experts=8, num_experts_per_tok=2)
    return build_routed_ffn(config), (torch.randn(2, 3, 12),)


def example_latent_moe():
    config = dict(model_type="nemotron_h", mlp_hidden_act="relu2", hidden_size=12,
                  moe_intermediate_size=16, moe_shared_expert_intermediate_size=20,
                  n_routed_experts=8, num_experts_per_tok=2, moe_latent_size=6,
                  n_group=2, topk_group=1, norm_topk_prob=True, routed_scaling_factor=2.5)
    return build_routed_ffn(config), (torch.randn(2, 3, 12),)
