"""Shared, unfused mathematical primitives for standard LLM references."""
from __future__ import annotations

import math

import torch
from torch import nn


class RMSNorm(nn.Module):
    """Normalize the last dimension with FP32 accumulation and a learned gain."""

    def __init__(self, dim, eps, **factory_kwargs):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, **factory_kwargs))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


def inverse_frequencies(head_dim, theta, device=None):
    if head_dim <= 0 or head_dim % 2 or theta <= 0:
        raise ValueError("Full RoPE requires positive theta and an even head dimension")
    return 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))


def llama3_scale_frequencies(inv_freq, *, factor, low_freq_factor, high_freq_factor,
                             original_max_position_embeddings):
    """Llama 3.1 frequency-dependent scaling, before constructing cos/sin."""
    wavelength = 2 * math.pi / inv_freq
    low_boundary = original_max_position_embeddings / low_freq_factor
    high_boundary = original_max_position_embeddings / high_freq_factor
    scaled = torch.where(wavelength > low_boundary, inv_freq / factor, inv_freq)
    smooth = ((original_max_position_embeddings / wavelength - low_freq_factor)
              / (high_freq_factor - low_freq_factor))
    interpolated = (1 - smooth) * scaled / factor + smooth * scaled
    middle_band = (wavelength >= high_boundary) & (wavelength <= low_boundary)
    return torch.where(middle_band, interpolated, scaled)


class RotaryEmbedding(nn.Module):
    """Full-head default or Llama3 RoPE; explicit positions, FP32 phase arithmetic."""

    def __init__(self, head_dim, theta, *, scaling=None, device=None):
        super().__init__()
        self.frequency_policy = {"head_dim": head_dim, "theta": theta, "scaling": dict(scaling or {})}
        freq = inverse_frequencies(head_dim, theta, device=device)
        if scaling is not None:
            if scaling.get("rope_type") != "llama3":
                raise ValueError("Only default and llama3 frequency scaling are reviewed")
            freq = llama3_scale_frequencies(
                freq, factor=scaling["factor"], low_freq_factor=scaling["low_freq_factor"],
                high_freq_factor=scaling["high_freq_factor"],
                original_max_position_embeddings=scaling["original_max_position_embeddings"])
        self.register_buffer("inv_freq", freq, persistent=False)

    def forward(self, x, position_ids):
        phases = position_ids[..., None].float() * self.inv_freq.float()
        angles = torch.cat((phases, phases), dim=-1)
        return angles.cos().to(x.dtype), angles.sin().to(x.dtype)


def apply_rotary(x, cos, sin):
    """Rotate half of each head using supplied position factors."""
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos.unsqueeze(1) + rotated * sin.unsqueeze(1)


def apply_rotary_pair(q, k, cos, sin):
    return apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)


def causal_mask(input_ids, past_length, dtype):
    """Additive causal mask for contiguous, unpadded sequences."""
    batch, tokens = input_ids.shape
    q = past_length + torch.arange(tokens, device=input_ids.device)
    k = torch.arange(past_length + tokens, device=input_ids.device)
    blocked = k[None, :] > q[:, None]
    mask = torch.zeros(batch, 1, tokens, past_length + tokens, dtype=dtype, device=input_ids.device)
    return mask.masked_fill(blocked, float("-inf"))
