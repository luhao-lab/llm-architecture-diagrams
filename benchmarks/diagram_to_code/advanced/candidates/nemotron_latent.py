import torch
import torch.nn.functional as F


def forward(
    x,
    router_w,
    expert_bias,
    latent_down,
    latent_up,
    expert_up,
    expert_down,
    shared_up,
    shared_down,
    k,
    scale,
):
    scores = F.linear(x, router_w).sigmoid()
    ids = (scores + expert_bias).topk(k, dim=-1).indices
    selected_scores = scores.gather(-1, ids)
    weights = scale * selected_scores / (
        selected_scores.sum(dim=-1, keepdim=True) + 1e-20
    )

    latent = F.linear(x, latent_down)
    flat_latent = latent.flatten(0, 1)
    flat_ids = ids.flatten(0, 1)
    flat_weights = weights.flatten(0, 1)
    routed = torch.zeros_like(flat_latent)

    for expert in range(expert_up.shape[0]):
        token_indices, slot_indices = torch.where(flat_ids == expert)
        expert_input = flat_latent.index_select(0, token_indices)
        hidden = F.linear(expert_input, expert_up[expert]).relu().square()
        output = F.linear(hidden, expert_down[expert])
        weighted = output * flat_weights[token_indices, slot_indices].unsqueeze(-1)
        routed = routed.index_add(0, token_indices, weighted)

    routed = F.linear(routed.reshape_as(latent), latent_up)
    shared = F.linear(F.linear(x, shared_up).relu().square(), shared_down)
    return routed + shared
