import torch
import torch.nn.functional as F


def forward(x, ids, router_w, bias, table, gw, uw, dw, sg, su, sd, k, scale, cap):
    batch, tokens, dim = x.shape
    x = x.float().reshape(-1, dim)
    scores = F.softplus(F.linear(x, router_w.float())).sqrt()

    if table is not None:
        expert_ids = table[ids.reshape(-1)]
    else:
        selection_scores = scores if bias is None else scores + bias.float()
        expert_ids = selection_scores.topk(k, dim=-1).indices

    weights = scores.gather(-1, expert_ids)
    weights = weights / weights.sum(dim=-1, keepdim=True) * scale

    def activate(inputs, gate_weight, up_weight):
        gate = F.linear(inputs, gate_weight.float()).clamp(max=cap)
        up = F.linear(inputs, up_weight.float()).clamp(min=-cap, max=cap)
        return F.silu(gate) * up

    routed = x.new_zeros((x.shape[0] * k, dim))
    flat_experts = expert_ids.reshape(-1)
    flat_weights = weights.reshape(-1)
    for expert in range(router_w.shape[0]):
        slots = torch.where(flat_experts == expert)[0]
        if slots.numel() == 0:
            continue
        inputs = x[slots // k]
        activated = activate(inputs, gw[expert], uw[expert])
        weighted = activated * flat_weights[slots, None]
        outputs = F.linear(weighted, dw[expert].float())
        routed.index_copy_(0, slots, outputs)

    routed = routed.reshape(x.shape[0], k, dim).sum(dim=1)
    shared = F.linear(activate(x, sg, su), sd.float())
    y = (routed + shared).reshape(batch, tokens, dim)
    return y, expert_ids.reshape(batch, tokens, k), weights.reshape(batch, tokens, k)
