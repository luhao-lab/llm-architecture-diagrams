import torch
import torch.nn.functional as F


def forward(x, router_w, bias, gw, uw, dw, sg, su, sd, groups, topgroups, k, scale, expert_cap, shared_cap):
    # Routing uses FP32 scores; the bias changes selection only.
    scores = F.linear(x.float(), router_w.float()).sigmoid()
    corrected = scores + bias.float()

    experts_per_group = router_w.shape[0] // groups
    grouped = corrected.reshape(*x.shape[:-1], groups, experts_per_group)
    group_scores = grouped.topk(min(2, experts_per_group), dim=-1).values.sum(dim=-1)
    group_ids = group_scores.topk(topgroups, dim=-1).indices
    eligible = torch.zeros_like(group_scores, dtype=torch.bool)
    eligible.scatter_(-1, group_ids, True)
    choices = grouped.masked_fill(~eligible.unsqueeze(-1), float('-inf'))
    ids = choices.flatten(-2).topk(k, dim=-1, sorted=True).indices

    weights = scores.gather(-1, ids)
    if k > 1:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    weights = weights * scale

    # The cap clips the activated gate from above and the up projection
    # from both sides. A zero or absent cap disables clipping.
    gate = F.silu(torch.einsum('...kwd,...d->...kw', gw[ids], x))
    up = torch.einsum('...kwd,...d->...kw', uw[ids], x)
    if expert_cap:
        gate = gate.clamp(max=expert_cap)
        up = up.clamp(min=-expert_cap, max=expert_cap)
    expert_outputs = torch.einsum('...kdw,...kw->...kd', dw[ids], gate * up)
    routed = (expert_outputs * weights.unsqueeze(-1)).sum(dim=-2).to(x.dtype)

    shared_gate = F.silu(F.linear(x, sg))
    shared_up = F.linear(x, su)
    if shared_cap:
        shared_gate = shared_gate.clamp(max=shared_cap)
        shared_up = shared_up.clamp(min=-shared_cap, max=shared_cap)
    shared = F.linear(shared_gate * shared_up, sd)

    return routed + shared, ids, weights
