import torch
import torch.nn.functional as F


def forward(
    x,
    router_w,
    correction,
    gate,
    up,
    down,
    shared_gate,
    shared_up,
    shared_down,
    topk,
    scale,
):
    scores = torch.sigmoid(F.linear(x, router_w))
    indices = torch.topk(scores + correction, k=topk, dim=-1).indices

    selected_scores = scores.gather(dim=-1, index=indices)
    weights = scale * selected_scores / selected_scores.sum(dim=-1, keepdim=True)

    # Index only the experts chosen by each token.
    routed_gate = torch.einsum("btkid,btd->btki", gate[indices], x)
    routed_up = torch.einsum("btkid,btd->btki", up[indices], x)
    routed_hidden = F.silu(routed_gate) * routed_up
    routed_output = torch.einsum("btkdi,btki->btkd", down[indices], routed_hidden)
    weighted_output = (weights.unsqueeze(-1) * routed_output).sum(dim=-2)

    shared_hidden = F.silu(F.linear(x, shared_gate)) * F.linear(x, shared_up)
    shared_output = F.linear(shared_hidden, shared_down)

    return weighted_output + shared_output, indices, weights
