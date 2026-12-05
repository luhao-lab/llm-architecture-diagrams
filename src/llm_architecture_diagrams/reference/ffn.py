"""Parameterized feed-forward mechanisms, sharing the pilot SwiGLU projections.

Public tensor contract: (..., hidden_size) -> (..., hidden_size). No temporal
state, no claims about fused kernels or quantized checkpoint arithmetic.
"""
from __future__ import annotations

from torch import nn
from torch.nn import functional as F

from .decoder import SwiGLU


class GeGLU(SwiGLU):
    """Gemma-family gated GELU; the tanh form is not the exact-erf GELU."""

    def __init__(self, hidden, width, *, approximate="tanh", **factory):
        super().__init__(hidden, width, **factory)
        if approximate not in ("none", "tanh"):
            raise ValueError("Expected exact or tanh GELU")
        self.approximate = approximate

    def forward(self, x):
        return self.down_proj(F.gelu(self.gate_proj(x), approximate=self.approximate) * self.up_proj(x))


class ReLU2FFN(nn.Module):
    """Non-gated two-projection MLP (Nemotron and Ergo)."""

    def __init__(self, hidden, width, *, bias=False, device=None, dtype=None):
        super().__init__()
        factory = dict(bias=bias, device=device, dtype=dtype)
        self.up_proj = nn.Linear(hidden, width, **factory)
        self.down_proj = nn.Linear(width, hidden, **factory)

    def forward(self, x):
        return self.down_proj(F.relu(self.up_proj(x)).square())


class ClippedSwiGLU(SwiGLU):
    """Asymmetric clipping before activation, with optional GPT-OSS affine GLU.

    HY-V4/GLM5-Next: SiLU(min(g, L)) * clamp(u, -L, L).
    GPT-OSS: g' * sigmoid(alpha * g') * (u' + 1), where g', u' are clipped.
    Interleaved checkpoint layout is represented by separate linear weights.
    """

    def __init__(self, hidden, width, *, limit, alpha=1.0, up_offset=0.0,
                 separate_bias=False, **factory):
        super().__init__(hidden, width, **factory)
        if limit <= 0 or alpha <= 0:
            raise ValueError("Clipping limit and alpha must be positive")
        self.limit, self.alpha, self.up_offset = limit, alpha, up_offset
        self.separate_bias = separate_bias

    def project(self, linear, x):
        if self.separate_bias and linear.bias is not None:
            # The GPT-OSS eager path has separate matmul and bias addition;
            # preserve the extra rounding boundary for low precision operands.
            return F.linear(x, linear.weight) + linear.bias
        return linear(x)

    def forward(self, x):
        gate = self.project(self.gate_proj, x).clamp(max=self.limit)
        up = self.project(self.up_proj, x).clamp(min=-self.limit, max=self.limit)
        if self.alpha == 1.0 and self.up_offset == 0.0:
            hidden = F.silu(gate) * up
        else:
            hidden = gate * (gate * self.alpha).sigmoid() * (up + self.up_offset)
        return self.project(self.down_proj, hidden)


def build_dense_ffn(config, *, intermediate_size=None, device=None, dtype=None):
    """Compose an FFN from a reviewed activation string and explicit dimensions.

    Clipping is selected at the *expert* level by a model builder. An unrelated
    config field cannot silently turn a dense MLP into a clamped expert.
    """
    hidden = config["hidden_size"]
    width = config["intermediate_size"] if intermediate_size is None else intermediate_size
    act = config.get("mlp_hidden_act", config.get("hidden_activation", config.get("hidden_act")))
    factory = dict(bias=bool(config.get("mlp_bias", False)), device=device, dtype=dtype)
    if act == "silu":
        return SwiGLU(hidden, width, **factory)
    if act in ("gelu_pytorch_tanh", "gelu"):
        return GeGLU(hidden, width, approximate="tanh" if act == "gelu_pytorch_tanh" else "none", **factory)
    if act == "relu2":
        return ReLU2FFN(hidden, width, **factory)
    raise ValueError(f"Unsupported dense FFN activation: {act!r}")
