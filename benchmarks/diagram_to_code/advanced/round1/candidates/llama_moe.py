import torch
import torch.nn.functional as F


def forward(x, router_weight, gate_up, down, shared_gate, shared_up, shared_down, k):
    batch, tokens, hidden = x.shape
    flat_x = x.reshape(-1, hidden)

    router_logits = F.linear(flat_x, router_weight)
    selected_logits, selected_experts = torch.topk(router_logits, k, dim=-1)
    scores = selected_logits.sigmoid()

    routed = torch.zeros_like(flat_x)
    for expert in range(router_weight.shape[0]):
        token_idx, choice_idx = torch.where(selected_experts == expert)
        if token_idx.numel() == 0:
            continue

        expert_input = flat_x[token_idx] * scores[token_idx, choice_idx].unsqueeze(-1)
        gate, up = (expert_input @ gate_up[expert]).chunk(2, dim=-1)
        expert_output = (F.silu(gate) * up) @ down[expert]
        routed.index_add_(0, token_idx, expert_output)

    shared_gate_out = F.linear(flat_x, shared_gate)
    shared_up_out = F.linear(flat_x, shared_up)
    shared = F.linear(F.silu(shared_gate_out) * shared_up_out, shared_down)

    return (routed + shared).reshape(batch, tokens, hidden)
