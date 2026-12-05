"""DeepSeek V4/V4.1 unfused local MoE arithmetic (dense synthetic weights).

Input/output hidden: [B,T,D]. V4 hash layers additionally consume input_ids
[B,T]; later V4 and V4.1 text layers use learned corrected score selection.
This follows the non-quantized reference branches of the pinned inference
source; no TP collectives, FP8/FP4 loads, or quantized GEMMs are simulated.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .decoder import SwiGLU
from .moe import flatten_tokens, restore_tokens, normalize_selected
from .routing import ComposableExpertBank


class DeepSeekScoreRouter(nn.Module):
    """Score then choose, keeping correction bias separate from routing weights."""

    def __init__(self, hidden, experts, top_k, *, score_function="sqrtsoftplus", temperature=1.0,
                 normalize=True, scale=1.0, eps=0.0, device=None):
        super().__init__()
        if not 0 < top_k <= experts or temperature <= 0:
            raise ValueError("Invalid Top-K or temperature")
        if score_function not in ("sqrtsoftplus", "sigmoid", "softmax"):
            raise ValueError("Unknown routing score")
        self.projection = nn.Linear(hidden, experts, bias=False, device=device, dtype=torch.float32)
        self.correction_bias = nn.Parameter(torch.zeros(experts, device=device, dtype=torch.float32))
        self.top_k, self.score_function, self.temperature = top_k, score_function, temperature
        self.normalize, self.scale, self.eps = normalize, scale, eps

    def scores(self, x):
        logits = F.linear(x.float(), self.projection.weight.float()) / self.temperature
        if self.score_function == "softmax":
            scores = logits.softmax(dim=-1)
        elif self.score_function == "sigmoid":
            scores = logits.sigmoid()
        else:
            scores = F.softplus(logits).sqrt()
        return logits, scores

    def weights(self, scores, indices):
        weights = scores.gather(1, indices)
        if self.normalize:
            weights = normalize_selected(weights, self.eps)
        return weights * self.scale

    def forward(self, x):
        logits, scores = self.scores(x)
        indices = (scores + self.correction_bias).topk(self.top_k, dim=-1).indices
        return logits, self.weights(scores, indices), indices


class DeepSeekHashRouter(DeepSeekScoreRouter):
    """V4's first hash layers: fixed token-to-expert table chooses indices.

    The dense score projection is still executed; hash routing is NOT fixed
    weights. The synthetic initialization only aids reduced examples; actual
    checkpoints must provide the table. CPU gather uses int64 index values.
    """

    def __init__(self, hidden, experts, top_k, vocab_size, **kwargs):
        super().__init__(hidden, experts, top_k, **kwargs)
        self.register_parameter("correction_bias", None)
        device = self.projection.weight.device
        table = torch.arange(top_k, device=device, dtype=torch.int32).expand(vocab_size, top_k).clone()
        self.register_buffer("token_to_experts", table)

    def forward(self, x, input_ids):
        logits, scores = self.scores(x)
        indices = self.token_to_experts[input_ids].long()
        return logits, self.weights(scores, indices), indices


class DeepSeekWeightedExpert(SwiGLU):
    """Weights multiply the FP32 gated intermediate *before* down projection.

    This is mathematically equivalent to weighting after a bias-free down
    projection in real arithmetic but differs at BF16 rounding boundaries.
    Both routed and always-active shared experts use the same clipping policy.
    """

    def __init__(self, hidden, width, *, limit, **factory):
        super().__init__(hidden, width, bias=False, **factory)
        self.limit = limit

    def forward(self, x, weights=None):
        gate = self.gate_proj(x).float()
        up = self.up_proj(x).float()
        if self.limit > 0:
            gate = gate.clamp(max=self.limit)
            up = up.clamp(min=-self.limit, max=self.limit)
        gated = F.silu(gate) * up
        if weights is not None:
            gated = gated * weights
        return self.down_proj(gated.to(x.dtype))


class PreDownWeightedBank(ComposableExpertBank):
    """Same token/slot dispatch, with a distinct pre-down weighting contract.

    Sum each weighted expert output in FP32, retaining the mixture sum's
    precision until the shared branch has been added.
    """

    def forward(self, tokens, indices, weights):
        output = torch.zeros_like(tokens, dtype=torch.float32)
        for expert_id, expert in enumerate(self.experts):
            token, slot = torch.where(indices == expert_id)
            if token.numel() == 0:
                continue
            result = expert(tokens[token], weights[token, slot, None])
            output = output.index_add(0, token, result.float())
        return output


class DeepSeekRoutedFFN(nn.Module):
    def __init__(self, router, experts, shared):
        super().__init__()
        self.router, self.experts, self.shared = router, experts, shared

    def forward(self, x, input_ids=None):
        tokens = flatten_tokens(x)
        if isinstance(self.router, DeepSeekHashRouter):
            if input_ids is None:
                raise ValueError("V4 hash router requires token IDs")
            _, weights, indices = self.router(tokens, input_ids.reshape(-1))
        else:
            _, weights, indices = self.router(tokens)
        routed = self.experts(tokens, indices, weights)
        output = (routed + self.shared(tokens)).to(x.dtype)
        return restore_tokens(output, x)


def build_deepseek_routed_ffn(config, layer_idx, *, device=None, dtype=None):
    kind = config["model_type"]
    if kind not in ("deepseek_v4", "deepseek_v41_text") or config["n_shared_experts"] != 1:
        raise ValueError("This reference covers V4/V4.1 text inference with one shared expert")
    if layer_idx < 0 or ("num_hidden_layers" in config and layer_idx >= config["num_hidden_layers"]):
        raise ValueError("Only main text-stack layers are reviewed; DSpark/MTP omitted")
    hidden, count = config["hidden_size"], config["n_routed_experts"]
    top_k, width = config["num_experts_per_tok"], config["moe_intermediate_size"]
    score = config["scoring_func"]
    v4 = kind == "deepseek_v4"
    normalize = score != "softmax" if v4 else config["norm_topk_prob"] and top_k > 1
    kw = dict(score_function=score, temperature=1.0 if v4 else config.get("gate_temp", 1.0),
              scale=config["routed_scaling_factor"], normalize=normalize,
              eps=0.0 if v4 else 1e-20, device=device)
    if v4 and layer_idx < config["num_hash_layers"]:
        router = DeepSeekHashRouter(hidden, count, top_k, config["vocab_size"], **kw)
    else:
        router = DeepSeekScoreRouter(hidden, count, top_k, **kw)
    factory = dict(limit=config["swiglu_limit"], device=device, dtype=dtype)
    experts = PreDownWeightedBank(DeepSeekWeightedExpert(hidden, width, **factory) for _ in range(count))
    return DeepSeekRoutedFFN(router, experts, DeepSeekWeightedExpert(hidden, width, **factory))


def example_hash_moe():
    config = dict(model_type="deepseek_v4", n_shared_experts=1, hidden_size=12,
                  n_routed_experts=8, num_experts_per_tok=2, moe_intermediate_size=16,
                  scoring_func="sqrtsoftplus", routed_scaling_factor=1.5, num_hash_layers=1,
                  vocab_size=16, swiglu_limit=2.0)
    model = build_deepseek_routed_ffn(config, 0)
    model.router.token_to_experts.copy_(torch.stack((torch.arange(16) % 8, (torch.arange(16) + 1) % 8), -1))
    return model, (torch.randn(2, 3, 12), torch.randint(16, (2, 3)))


def example_score_moe():
    config = dict(model_type="deepseek_v41_text", n_shared_experts=1, hidden_size=12,
                  n_routed_experts=8, num_experts_per_tok=2, moe_intermediate_size=16,
                  scoring_func="sqrtsoftplus", routed_scaling_factor=1.5, norm_topk_prob=True,
                  swiglu_limit=2.0)
    return build_deepseek_routed_ffn(config, 0), (torch.randn(2, 3, 12),)
