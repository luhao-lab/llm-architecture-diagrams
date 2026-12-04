import math

import torch
import torch.nn.functional as F


def gdn_forward(x, weights, kh, vh, kd, vd, eps=1e-6):
    """Unpadded, zero-initial-state Gated DeltaNet reference forward pass."""
    batch, length, model_dim = x.shape
    if vh % kh != 0:
        raise ValueError("The number of value heads must be divisible by Q/K heads.")
    channels = 2 * kh * kd + vh * vd
    state = torch.zeros(
        batch, vh, kd, vd, device=x.device, dtype=torch.float32
    )
    if length == 0:
        return x.new_empty(batch, 0, model_dim), state

    # Grouped convolution has one independent filter per QKV channel. Causal
    # zero padding at the left gives a same-length unpadded output sequence.
    qkv = F.linear(x, weights["qkv"]).transpose(1, 2)
    kernel = weights["conv"]
    qkv = F.conv1d(F.pad(qkv, (kernel.shape[-1] - 1, 0)), kernel, groups=channels)
    qkv = F.silu(qkv).transpose(1, 2)
    q, k, v = qkv.split((kh * kd, kh * kd, vh * vd), dim=-1)
    q = q.reshape(batch, length, kh, kd).float()
    k = k.reshape(batch, length, kh, kd).float()
    v = v.reshape(batch, length, vh, vd).float()

    # Use clamped Euclidean norms for L2 normalization and the diagram's
    # inverse-square-root key dimension scale for the query.
    q = F.normalize(q, p=2, dim=-1, eps=eps) / math.sqrt(kd)
    k = F.normalize(k, p=2, dim=-1, eps=eps)
    q = q.repeat_interleave(vh // kh, dim=2)
    k = k.repeat_interleave(vh // kh, dim=2)

    a = F.linear(x, weights["a"]).float()
    b = F.linear(x, weights["b"]).float()
    z = F.linear(x, weights["z"]).reshape(batch, length, vh, vd).float()
    decay = torch.exp(
        -weights["A_log"].float().exp()
        * F.softplus(a + weights["dt_bias"].float())
    )
    beta = b.sigmoid()

    reads = []
    for t in range(length):
        q_t, k_t, v_t = q[:, t], k[:, t], v[:, t]
        decayed = decay[:, t, :, None, None] * state
        prediction = torch.einsum("bhkv,bhk->bhv", decayed, k_t)
        correction = beta[:, t, :, None] * (v_t - prediction)
        state = decayed + k_t.unsqueeze(-1) * correction.unsqueeze(-2)
        reads.append(torch.einsum("bhkv,bhk->bhv", state, q_t))

    # The RMSNorm gain is shared across value heads. Apply the output sigmoid
    # gate after the per-head normalization, then flatten value heads.
    y = torch.stack(reads, dim=1)
    y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + eps)
    y = y * weights["norm"].float() * z.sigmoid()
    y = y.reshape(batch, length, vh * vd)
    output = F.linear(y.to(weights["out"].dtype), weights["out"])
    return output, state
