"""Numerical PyTorch reference for token-choice sparse MoE."""

import torch
import torch.nn.functional as F


def _swiglu(tokens, gate_up, down):
    # Assume the fused weight stores gate rows first, followed by up rows.
    gate, up = F.linear(tokens, gate_up).chunk(2, dim=-1)
    return F.linear(F.silu(gate) * up, down)


def moe_forward(x, weights, topk, normalize):
    """Compute the routed and shared expert outputs for x shaped [B, T, D].

    weights:
        router: [E, D]
        gate_up: [E, 2*I, D]
        down: [E, D, I]
        shared_gate_up: [2*I_s, D]
        shared_down: [D, I_s]
        shared_gate: [1, D]
    """
    batch, seq_len, hidden = x.shape
    tokens = x.reshape(-1, hidden)
    expert_count = weights["router"].shape[0]
    if not 1 <= topk <= expert_count:
        raise ValueError("topk must be between 1 and the number of routed experts")

    # Router scores are computed by a bias-free linear projection.
    # The diagram specifies float32 softmax over all experts.
    router_logits = F.linear(tokens, weights["router"])
    probabilities = F.softmax(router_logits, dim=-1, dtype=torch.float32)
    selected_probabilities, expert_ids = probabilities.topk(topk, dim=-1)
    if normalize:
        selected_probabilities = selected_probabilities / selected_probabilities.sum(
            dim=-1, keepdim=True
        )
    # Retain the residual stream dtype after normalization.
    selected_probabilities = selected_probabilities.to(tokens.dtype)

    routed = torch.zeros_like(tokens)
    # Reference dispatch: collect only tokens whose top-k includes this expert,
    # evaluate its independent SwiGLU, then scatter its weighted contributions.
    for expert_id in range(expert_count):
        token_ids, route_slots = torch.where(expert_ids == expert_id)
        if token_ids.numel() == 0:
            continue
        expert_output = _swiglu(
            tokens[token_ids],
            weights["gate_up"][expert_id],
            weights["down"][expert_id],
        )
        route_weights = selected_probabilities[token_ids, route_slots].unsqueeze(-1)
        routed = routed.index_add(0, token_ids, expert_output * route_weights)

    # Every token also goes through the shared SwiGLU and its independent,
    # bias-free sigmoid scalar gate.
    shared = _swiglu(
        tokens, weights["shared_gate_up"], weights["shared_down"]
    )
    shared_gate = torch.sigmoid(F.linear(tokens, weights["shared_gate"]))
    return (routed + shared_gate * shared).reshape(batch, seq_len, hidden)
