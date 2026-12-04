import torch
import torch.nn.functional as F


def forward(x, router_weight, gate_up, down, shared_gate, shared_up, shared_down, k):
    B, T, D = x.shape
    flat = x.reshape(B * T, D)
    logits = F.linear(flat, router_weight)
    selected_logits, selected_experts = logits.topk(k, dim=-1)
    selected_scores = selected_logits.sigmoid()

    shared = F.silu(F.linear(flat, shared_gate)) * F.linear(flat, shared_up)
    output = F.linear(shared, shared_down)

    for expert in range(router_weight.shape[0]):
        token_index, slot_index = (selected_experts == expert).nonzero(as_tuple=True)
        if token_index.numel() == 0:
            continue
        weighted_input = flat[token_index] * selected_scores[token_index, slot_index].unsqueeze(-1)
        gate, up = (weighted_input @ gate_up[expert]).chunk(2, dim=-1)
        contribution = (F.silu(gate) * up) @ down[expert]
        output = output.index_add(0, token_index, contribution)

    return output.reshape(B, T, D)
