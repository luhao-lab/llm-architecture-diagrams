import torch
import torch.nn.functional as F


def forward(x, router_w, bias, latent_in, latent_out, up, down,
            shared_up, shared_down, k, scale):
    scores = F.linear(x, router_w).sigmoid()
    expert_ids = (scores + bias).topk(k, dim=-1).indices
    selected_scores = scores.gather(-1, expert_ids)
    routing_weights = scale * selected_scores / (selected_scores.sum(dim=-1, keepdim=True) + 1e-20)

    latent = F.linear(x, latent_in)
    hidden = torch.einsum('btr,btkwr->btkw', latent, up[expert_ids])
    hidden = F.relu(hidden).square()
    expert_outputs = torch.einsum('btkw,btkrw->btkr', hidden, down[expert_ids])
    latent_sum = (expert_outputs * routing_weights.unsqueeze(-1)).sum(dim=-2)
    routed = F.linear(latent_sum, latent_out)

    shared = F.linear(F.relu(F.linear(x, shared_up)).square(), shared_down)
    return routed + shared
