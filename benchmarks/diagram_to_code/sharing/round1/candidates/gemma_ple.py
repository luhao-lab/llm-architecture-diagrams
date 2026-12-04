import math

import torch
import torch.nn.functional as F


def forward(
    embed,
    token_bank,
    packed_weight,
    proj_gain,
    x,
    layer_idx,
    gate_weight,
    restore_weight,
    post_gain,
    eps,
):
    def rms_norm(value, gain):
        return value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + eps) * gain

    hidden_width = embed.shape[-1]
    ple_width = proj_gain.shape[0]
    num_layers = packed_weight.shape[0] // ple_width

    projection = F.linear(embed, packed_weight) / math.sqrt(hidden_width)
    projection = projection.reshape(*embed.shape[:-1], num_layers, ple_width)
    projection = rms_norm(projection, proj_gain)

    bank = projection if token_bank is None else (token_bank + projection) / math.sqrt(2.0)
    layer_ple = bank[:, :, layer_idx, :]
    gate = F.gelu(F.linear(x, gate_weight))
    restored = F.linear(gate * layer_ple, restore_weight)
    y = x + rms_norm(restored, post_gain)
    return bank, y
