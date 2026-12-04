"""Direct Gated DeltaNet reference implementation from the mechanism diagram."""

import math

import torch
import torch.nn.functional as F


def gdn_forward(x, weights, kh, vh, kd, vd, eps=1e-6):
    """Return the output [B,T,D] and FP32 recurrent state [B,vh,kd,vd]."""
    batch, length, _ = x.shape
    if vh % kh != 0:
        raise ValueError("Value head count must be a multiple of Q/K head count")

    qk_width = kh * kd
    value_width = vh * vd
    channels = 2 * qk_width + value_width
    state = torch.zeros(batch, vh, kd, vd, device=x.device, dtype=torch.float32)
    if length == 0:
        return F.linear(x.new_empty(batch, 0, value_width), weights["out"]), state

    # Use bias-free projections and a zero-padded causal cross-correlation.
    qkv = F.linear(x, weights["qkv"]).transpose(1, 2)
    kernel_size = weights["conv"].shape[-1]
    qkv = F.conv1d(F.pad(qkv, (kernel_size - 1, 0)), weights["conv"], groups=channels)
    qkv = F.silu(qkv).transpose(1, 2)
    q, k, v = qkv.split((qk_width, qk_width, value_width), dim=-1)
    q = q.reshape(batch, length, kh, kd).float()
    k = k.reshape(batch, length, kh, kd).float()
    v = v.reshape(batch, length, vh, vd).float()

    # The diagram uses additive epsilon inside the L2 norm and a scaled query.
    q = q * torch.rsqrt(q.square().sum(dim=-1, keepdim=True) + eps) / math.sqrt(kd)
    k = k * torch.rsqrt(k.square().sum(dim=-1, keepdim=True) + eps)
    q = q.repeat_interleave(vh // kh, dim=2)
    k = k.repeat_interleave(vh // kh, dim=2)

    a = F.linear(x, weights["a"]).float()
    b = F.linear(x, weights["b"]).float()
    decay = torch.exp(-weights["A_log"].float().exp() * F.softplus(a + weights["dt_bias"].float()))
    beta = torch.sigmoid(b)
    z = F.linear(x, weights["z"]).reshape(batch, length, vh, vd).float()

    # Maintain one FP32 state per value head, decay, correct, and then read it.
    reads = []
    for t in range(length):
        key = k[:, t]
        state = decay[:, t, :, None, None] * state
        predicted_v = torch.einsum("bhkv,bhk->bhv", state, key)
        correction = beta[:, t, :, None] * (v[:, t] - predicted_v)
        state = state + key.unsqueeze(-1) * correction.unsqueeze(-2)
        reads.append(torch.einsum("bhkv,bhk->bhv", state, q[:, t]))

    y = torch.stack(reads, dim=1)
    # Use the supplied epsilon for RMSNorm and one weight shared across heads.
    y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + eps)
    y = y * weights["norm"].float() * torch.sigmoid(z)
    y = y.reshape(batch, length, value_width).to(weights["out"].dtype)
    return F.linear(y, weights["out"]), state
