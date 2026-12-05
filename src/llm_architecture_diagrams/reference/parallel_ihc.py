"""Two distinct residual organizations: parallel branches and independent HC."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from contextlib import nullcontext

from .attention import GQA
from .decoder import SwiGLU


class UnbiasedLayerNorm(nn.Module):
    """Cohere-style FP32 centered variance and learned gain, no offset."""

    def __init__(self, hidden, eps=1e-5, *, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden, device=device, dtype=dtype))
        self.eps = eps

    def forward(self, hidden):
        x = hidden.float()
        centered = x - x.mean(-1, keepdim=True)
        return (centered * torch.rsqrt(centered.square().mean(-1, keepdim=True) + self.eps)
                * self.weight.float()).to(hidden.dtype)


class ParallelDecoderLayer(nn.Module):
    """Both branches see the same normalized input, not each other's output."""

    def __init__(self, norm, attention, ffn):
        super().__init__()
        self.norm, self.attention, self.ffn = norm, attention, ffn

    def forward(self, x, cos, sin, mask, past_key, past_value):
        hidden = self.norm(x)
        attn, _, key, value = self.attention(hidden, cos, sin, mask, past_key, past_value)
        feed_forward = self.ffn(hidden)
        return x + attn + feed_forward, key, value


def parallel_example():
    module = ParallelDecoderLayer(UnbiasedLayerNorm(12), GQA(12, 3, 1, 4), SwiGLU(12, 16))
    return module, (torch.randn(1, 2, 12), torch.ones(1, 2, 4), torch.zeros(1, 2, 4),
                    torch.zeros(1, 1, 2, 4), torch.zeros(1, 1, 2, 4), torch.zeros(1, 1, 2, 4))


def fp32_hc_projection(flat, weight, eps):
    """Disable enclosing low-precision autocast for the actual router GEMM."""
    context = (nullcontext() if flat.device.type == "meta" else
               torch.autocast(device_type=flat.device.type, enabled=False))
    with context:
        flat = flat.float()
        norm = torch.rsqrt(flat.square().mean(-1, keepdim=True) + eps)
        return F.linear(flat, weight.float()) * norm


class IndependentHCRouter(nn.Module):
    """HY-V4 iHC: independent stream preservation, no Sinkhorn comb matrix.

    Router projection/gates and stream reduction use FP32 arithmetic. The
    collapsed branch casts back to the incoming hidden dtype; the post gate
    stays FP32. Router parameters are ordinarily stored in FP32.
    """

    def __init__(self, hidden, streams, *, eps=1e-6, norm_eps=1e-6, magnitude=2.0, device=None):
        super().__init__()
        self.streams, self.eps, self.norm_eps, self.magnitude = streams, eps, norm_eps, magnitude
        self.fn = nn.Parameter(torch.zeros(2*streams, streams*hidden, dtype=torch.float32, device=device))
        self.base = nn.Parameter(torch.zeros(2*streams, dtype=torch.float32, device=device))
        self.scale = nn.Parameter(torch.ones(2, dtype=torch.float32, device=device))

    def forward(self, residual):
        flat = residual.flatten(2).float()
        mixes = fp32_hc_projection(flat, self.fn, self.norm_eps)
        pre_logits, post_logits = mixes.split(self.streams, dim=-1)
        pre_base, post_base = self.base.float().split(self.streams, dim=-1)
        pre_scale, post_scale = self.scale.float().unbind(0)
        pre = (pre_logits * pre_scale + pre_base).sigmoid() + self.eps
        post = self.magnitude * (post_logits * post_scale + post_base).sigmoid() + self.eps
        branch = (pre.unsqueeze(-1) * residual.float()).sum(2)
        return post, branch.to(residual.dtype)


def independent_hc_merge(residual, branch, post):
    return (residual.float() + post.float().unsqueeze(-1) * branch.float().unsqueeze(-2)).to(residual.dtype)


class IndependentHCSublayer(nn.Module):
    """Collapse → norm/branch → identity-stream residual merge (iHC)."""

    def __init__(self, router, norm, mechanism):
        super().__init__()
        self.router, self.norm, self.mechanism = router, norm, mechanism

    def forward(self, residual):
        post, collapsed = self.router(residual)
        branch = self.mechanism(self.norm(collapsed))
        return independent_hc_merge(residual, branch, post)
