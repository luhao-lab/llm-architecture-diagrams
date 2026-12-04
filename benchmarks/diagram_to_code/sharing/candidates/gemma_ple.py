import math

import torch
import torch.nn.functional as F


def _rms_norm(t, gain, eps):
    # The drawing identifies RMSNorm but leaves gain parameterization
    # and accumulation precision unspecified. Use a multiplicative gain.
    compute = t.float() if t.dtype in (torch.float16, torch.bfloat16) else t
    normalized = compute * torch.rsqrt(compute.square().mean(dim=-1, keepdim=True) + eps)
    return (normalized * gain).to(t.dtype)


def forward(
    embed, token_bank, packed_weight, proj_gain, x, layer_idx,
    gate_weight, restore_weight, post_gain, eps,
):
    batch, seq, hidden = embed.shape
    ple_width = proj_gain.numel()
    layers = packed_weight.shape[0] // ple_width

    projected = F.linear(embed, packed_weight) / math.sqrt(hidden)
    projected = projected.reshape(batch, seq, layers, ple_width)
    projected = _rms_norm(projected, proj_gain, eps)

    bank = projected
    if token_bank is not None:
        bank = (token_bank + projected) / math.sqrt(2.0)

    selected = bank[:, :, layer_idx, :]
    gate = F.gelu(F.linear(x, gate_weight), approximate="tanh")
    restored = F.linear(gate * selected, restore_weight)
    y = x + _rms_norm(restored, post_gain, eps)
    return bank, y
