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
    scores = torch.sigmoid(F.linear(x, router_w))
    indices = torch.topk(scores + expert_bias, k, dim=-1).indices
    selected_scores = torch.gather(scores, dim=-1, index=indices)
    probabilities = scale * selected_scores / (
        selected_scores.sum(dim=-1, keepdim=True) + 1e-20
    )

    latent = F.linear(x, latent_down)
    hidden = torch.einsum("btr,btkwr->btkw", latent, expert_up[indices])
    activated = F.relu(hidden).square()
    expert_output = torch.einsum("btkw,btkrw->btkr", activated, expert_down[indices])
    weighted_output = (probabilities.unsqueeze(-1) * expert_output).sum(dim=-2)
    routed_output = F.linear(weighted_output, latent_up)

    shared_hidden = F.relu(F.linear(x, shared_up)).square()
    shared_output = F.linear(shared_hidden, shared_down)
    return routed_output + shared_output
