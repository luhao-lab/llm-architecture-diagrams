"""Reference implementation of the HC calculation graph."""

import torch
import torch.nn.functional as F


def _merge(h, weights, eps):
    """Normalize each residual stream and form a feature-gated mean."""
    _, _, num_streams, hidden_dim = h.shape
    rms_input = h
    if h.dtype in (torch.float16, torch.bfloat16):
        rms_input = h.float()
    normalized = rms_input * torch.rsqrt(
        rms_input.square().mean(dim=-1, keepdim=True) + eps
    )
    normalized = (
        normalized * (1 + weights["norm"].reshape(num_streams, hidden_dim))
    ).to(h.dtype)
    flattened = normalized.flatten(start_dim=-2)

    bottleneck = F.silu(F.linear(flattened, weights["down"]) / num_streams)
    gates = torch.sigmoid(F.linear(bottleneck, weights["up"]))
    merged = (normalized * gates.reshape_as(normalized)).mean(dim=-2)
    return merged, flattened


def hc_forward(h, weights, f, eps=1e-6):
    """Apply one attention or MoE sublayer and inject its output into all streams."""
    merged, flattened = _merge(h, weights, eps)
    num_streams = h.shape[-2]
    alpha = 2 * torch.sigmoid(F.linear(flattened, weights["inject"]) / num_streams)
    sublayer_output = f(merged)
    return h + alpha.unsqueeze(-1) * sublayer_output.unsqueeze(-2)


def hc_final(h, weights, eps=1e-6):
    """Merge the final streams using the final merge's independent weights."""
    # The diagram specifies a final merge with its own feature gates. Assume
    # it uses the same per-stream normalization and feature-gated mean.
    merged, _ = _merge(h, weights, eps)
    return merged
