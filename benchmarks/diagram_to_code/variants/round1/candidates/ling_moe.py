import torch
import torch.nn.functional as F


def forward(x, router_w, bias, gw, uw, dw, sg, su, sd, groups, topgroups, k,
            scale, expert_cap, shared_cap):
    """Grouped sigmoid routing with routed and shared SwiGLU experts."""
    scores = torch.sigmoid(F.linear(x, router_w))
    corrected = scores + bias
    experts_per_group = router_w.shape[0] // groups
    grouped = corrected.reshape(*x.shape[:2], groups, experts_per_group)
    group_scores = grouped.topk(min(2, experts_per_group), dim=-1).values.sum(-1)
    chosen_groups = group_scores.topk(topgroups, dim=-1).indices
    group_mask = torch.zeros_like(group_scores, dtype=torch.bool)
    group_mask.scatter_(-1, chosen_groups, True)
    eligible = grouped.masked_fill(~group_mask.unsqueeze(-1), -torch.inf)
    ids = eligible.reshape_as(corrected).topk(k, dim=-1, sorted=True).indices

    weights = scores.gather(-1, ids)
    if k > 1:
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
    weights = weights * scale

    gate = F.silu(torch.einsum('btd,btkhd->btkh', x, gw[ids]))
    up = torch.einsum('btd,btkhd->btkh', x, uw[ids])
    if expert_cap is not None and expert_cap != 0:
        gate = gate.clamp(max=expert_cap)
        up = up.clamp(min=-expert_cap, max=expert_cap)
    outputs = torch.einsum('btkh,btkdh->btkd', gate * up, dw[ids])
    routed = (outputs * weights.unsqueeze(-1)).sum(-2)

    shared_gate = F.silu(F.linear(x, sg))
    shared_up = F.linear(x, su)
    if shared_cap is not None and shared_cap != 0:
        shared_gate = shared_gate.clamp(max=shared_cap)
        shared_up = shared_up.clamp(min=-shared_cap, max=shared_cap)
    shared = F.linear(shared_gate * shared_up, sd)
    return routed + shared, ids, weights
