import torch
import torch.nn.functional as F


def forward(x, router_w, correction, gate, up, down, shared_gate, shared_up,
            shared_down, topk, scale):
    """Token-choice routing with per-token shared SwiGLU expert."""
    scores = torch.sigmoid(F.linear(x, router_w))
    indices = torch.topk(scores + correction, topk, dim=-1).indices
    selected_scores = torch.gather(scores, dim=-1, index=indices)
    weights = scale * selected_scores / (selected_scores.sum(dim=-1, keepdim=True) + 1e-20)

    # Gather routed expert matrices for each token and selected expert.
    gate_values = torch.einsum("btkid,btd->btki", gate[indices], x)
    up_values = torch.einsum("btkid,btd->btki", up[indices], x)
    activated = F.silu(gate_values) * up_values
    routed_values = torch.einsum("btkdi,btki->btkd", down[indices], activated)
    routed_output = (weights.unsqueeze(-1) * routed_values).sum(dim=-2)

    shared_activation = F.silu(F.linear(x, shared_gate)) * F.linear(x, shared_up)
    shared_output = F.linear(shared_activation, shared_down)
    return routed_output + shared_output, indices, weights
