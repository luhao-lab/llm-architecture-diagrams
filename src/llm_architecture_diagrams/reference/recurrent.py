"""Readable, state-explicit PyTorch reference for recurrent sequence mechanisms.

Hidden states use [B,T,D]. Delta-rule Q/K/V and SSM inputs use [B,T,H,d].
These are sequential mathematical references, not the production chunk/fused
kernels. Each call returns new state tensors without mutating the caller's
state; carrying the returned state preserves autograd unless explicitly detached.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _activation(name, x):
    if name in ("silu", "swish"):
        return F.silu(x)
    if name == "sigmoid":
        return x.sigmoid()
    if name is None:
        return x
    raise ValueError(f"Unreviewed activation: {name}")


def mask_padding(x, mask):
    """Upstream 2D padding-state masking, not a packed-sequence reset."""
    return x if mask is None else (x * mask[..., None]).to(x.dtype)


def l2_norm(x, eps=1e-6):
    return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + eps)


def append_conv_history(x, state, width):
    samples = x.transpose(1, 2)
    if state is None:
        state = samples.new_zeros((samples.shape[0], samples.shape[1], width))
    return torch.cat((state, samples), dim=-1)


def keep_conv_history(history, width):
    return history[..., -width:] if width else history[..., :0]


def convolve_history(x, history, weight, bias, groups, activation):
    if x.shape[1] == 0:
        return x
    out = F.conv1d(history.to(weight.dtype), weight, bias, groups=groups)[..., -x.shape[1]:]
    return _activation(activation, out).to(x.dtype).transpose(1, 2)


class CausalDepthwiseConv1d(nn.Conv1d):
    """Depthwise causal FIR over [B,T,C]; cache stores K or K−1 projected samples.

    The logical [B,C,K] history matches the pinned Transformers cache's
    kernel-width storage, including an oldest sample not needed by the next
    output. Olmicro keeps the minimal K−1 history. Input and output have the
    same T in every execution phase.
    """

    def __init__(self, channels, kernel, *, bias=False, activation="silu", state_width=None, device=None, dtype=None):
        if min(channels, kernel) < 1:
            raise ValueError("Positive channel count and kernel width required")
        super().__init__(channels, channels, kernel, groups=channels, bias=bias, device=device, dtype=dtype)
        self.activation = activation
        self.state_width = kernel if state_width is None else state_width
        if self.state_width not in (kernel - 1, kernel):
            raise ValueError("Only kernel or kernel-1 sample histories are supported")

    def forward(self, x, state=None):
        history = append_conv_history(x, state, self.state_width)
        out = convolve_history(x, history, self.weight, self.bias, self.in_channels, self.activation)
        return out, keep_conv_history(history, self.state_width)


class GatedRMSNorm(nn.Module):
    """Grouped or per-head RMS normalization, with explicit gate placement.

    ``strict_fp32_weight`` selects whether weight multiplication precedes the
    cast back to input dtype (GLM KDA) or follows that cast (Qwen GDN/Nemotron).
    """

    def __init__(self, dim, eps, *, group_size=None, activation="silu", norm_before_gate=True,
                 strict_fp32_weight=False, device=None, dtype=None):
        super().__init__()
        if group_size is not None and dim % group_size:
            raise ValueError("Normalization groups must partition the hidden dimension")
        self.dim, self.group_size, self.eps = dim, group_size or dim, eps
        self.activation, self.norm_before_gate = activation, norm_before_gate
        self.strict_fp32_weight = strict_fp32_weight
        self.weight = nn.Parameter(torch.ones(dim, device=device, dtype=dtype))

    def forward(self, x, gate):
        dtype = x.dtype
        x, gate = x.float(), _activation(self.activation, gate.float())
        if not self.norm_before_gate:
            x = x * gate
        grouped = x.reshape(*x.shape[:-1], self.dim // self.group_size, self.group_size)
        normed = (grouped * torch.rsqrt(grouped.square().mean(dim=-1, keepdim=True) + self.eps)).reshape_as(x)
        if self.strict_fp32_weight:
            normed = normed * self.weight.float()
        else:
            normed = normed.to(dtype) * self.weight
        if self.norm_before_gate:
            normed = normed * gate
        return normed.to(dtype)


def forget_delta_state(state, g, keywise):
    decay = g.exp().unsqueeze(-1)
    if not keywise:
        decay = decay.unsqueeze(-1)
    return state * decay


def delta_correction(previous, k, v, beta):
    memory = (previous * k[..., None]).sum(dim=-2)
    return beta[..., None] * (v - memory)


def delta_write(previous, k, correction):
    return previous + k[..., None] * correction.unsqueeze(-2)


def delta_read(state, q):
    return (state * q[..., None]).sum(dim=-2)


class DeltaRuleStep(nn.Module):
    """One executed recurrent token, after Q/K normalization and Q scaling."""

    def __init__(self, *, keywise=False):
        super().__init__()
        self.keywise = keywise

    def forward(self, q, k, v, g, beta, state):
        previous = forget_delta_state(state, g, self.keywise)
        correction = delta_correction(previous, k, v, beta)
        updated = delta_write(previous, k, correction)
        output = delta_read(updated, q)
        return output, updated


class GatedDeltaRule(nn.Module):
    """Shared GDN / KDA recurrence: forget, correct, write, read.

    Scalar GDN log-decay has shape [B,T,Hv]; KDA's key-channel log-decay
    [B,T,Hv,Dk]. Beta [B,T,Hv] does not have to sum with exp(g) to one.
    Q/K heads are repeated across consecutive value heads (grouped value
    attention); each value head has its *own* FP32 state [B,Hv,Dk,Dv].
    """

    def __init__(self, heads_k, heads_v, key_dim, value_dim, *, keywise=False, normalize=True,
                 normalize_before_fp32=False):
        super().__init__()
        if min(heads_k, heads_v, key_dim, value_dim) <= 0 or heads_v % heads_k:
            raise ValueError("Value heads must be a positive multiple of key heads")
        self.heads_k, self.heads_v = heads_k, heads_v
        self.key_dim, self.value_dim = key_dim, value_dim
        self.keywise, self.normalize = keywise, normalize
        self.normalize_before_fp32 = normalize_before_fp32
        self.step = DeltaRuleStep(keywise=keywise)

    def forward(self, q, k, v, g, beta, state=None):
        dtype = q.dtype
        if q.ndim != 4 or q.shape != k.shape or q.shape[2:] != (self.heads_k, self.key_dim):
            raise ValueError("Expected matching Q/K [B,T,Hk,Dk]")
        b, t = q.shape[:2]
        gate_shape = (b, t, self.heads_v, self.key_dim) if self.keywise else (b, t, self.heads_v)
        state_shape = (b, self.heads_v, self.key_dim, self.value_dim)
        if (v.shape != (b, t, self.heads_v, self.value_dim) or g.shape != gate_shape
                or beta.shape != (b, t, self.heads_v) or (state is not None and state.shape != state_shape)):
            raise ValueError("Delta-rule tensor dimensions do not match its state contract")
        if self.normalize and self.normalize_before_fp32:
            q, k = l2_norm(q), l2_norm(k)
        q, k, v, g, beta = (x.float() for x in (q, k, v, g, beta))
        if self.heads_k != self.heads_v:
            repeat = self.heads_v // self.heads_k
            q = q.repeat_interleave(repeat, dim=2)
            k = k.repeat_interleave(repeat, dim=2)
        if self.normalize and not self.normalize_before_fp32:
            q, k = l2_norm(q), l2_norm(k)
        q = q * (self.key_dim ** -0.5)
        state = v.new_zeros(state_shape) if state is None else state.float()
        outputs = []
        for i in range(t):
            output, state = self.step(q[:, i], k[:, i], v[:, i], g[:, i], beta[:, i], state)
            outputs.append(output)
        output = torch.stack(outputs, dim=1) if outputs else v[:, :0]
        return output.to(dtype), state


class GatedDeltaNet(nn.Module):
    """Qwen-style mixer with packed QKV depthwise conv and separately projected gates.

    Source-backed variants use one A_log, dt_bias and beta per value head.
    ``forward(x, conv_state, recurrent_state, padding_mask)`` returns a triple.
    """

    def __init__(self, hidden, heads_k, heads_v, key_dim, value_dim, kernel, eps,
                 *, activation="silu", output_gate="silu", device=None, dtype=None):
        super().__init__()
        factory = {"device": device, "dtype": dtype}
        self.hidden, self.heads_k, self.heads_v = hidden, heads_k, heads_v
        self.key_dim, self.value_dim = key_dim, value_dim
        self.q_width, self.v_width = heads_k * key_dim, heads_v * value_dim
        self.in_proj_qkv = nn.Linear(hidden, 2 * self.q_width + self.v_width, bias=False, **factory)
        self.conv1d = CausalDepthwiseConv1d(2 * self.q_width + self.v_width, kernel,
                                           activation=activation, **factory)
        self.in_proj_z = nn.Linear(hidden, self.v_width, bias=False, **factory)
        self.in_proj_b = nn.Linear(hidden, heads_v, bias=False, **factory)
        self.in_proj_a = nn.Linear(hidden, heads_v, bias=False, **factory)
        self.dt_bias = nn.Parameter(torch.ones(heads_v, **factory))
        self.A_log = nn.Parameter(torch.zeros(heads_v, **factory))
        self.rule = GatedDeltaRule(heads_k, heads_v, key_dim, value_dim)
        self.norm = GatedRMSNorm(value_dim, eps, activation=output_gate, **factory)
        self.out_proj = nn.Linear(self.v_width, hidden, bias=False, **factory)

    def forward(self, x, conv_state=None, recurrent_state=None, padding_mask=None):
        x = mask_padding(x, padding_mask)
        qkv, conv_state = self.conv1d(self.in_proj_qkv(x), conv_state)
        q, k, v = qkv.split((self.q_width, self.q_width, self.v_width), dim=-1)
        q = q.reshape(x.shape[0], x.shape[1], self.heads_k, self.key_dim)
        k = k.reshape_as(q)
        v = v.reshape(x.shape[0], x.shape[1], self.heads_v, self.value_dim)
        beta = self.in_proj_b(x).sigmoid()
        g = -self.A_log.float().exp() * F.softplus(self.in_proj_a(x).float() + self.dt_bias)
        context, recurrent_state = self.rule(q, k, v, g, beta, recurrent_state)
        gated = self.norm(context, self.in_proj_z(x).reshape_as(context))
        return self.out_proj(gated.reshape(x.shape[0], x.shape[1], self.v_width)), conv_state, recurrent_state


def mask_olmicro_padding(x, mask):
    return mask_padding(x, mask) if mask is not None and mask.shape[1] > 1 and mask.shape[0] > 1 else x


class OlmicroDeltaNet(nn.Module):
    """OLMo Hybrid fallback using split Q/K/V conv histories of length K-1.

    Source-specific differences: independent Q, K, V projections and FIR
    buffers, doubled beta when negative eigenvalues are allowed, L2 norm before
    FP32 conversion and fixed gated RMS epsilon 1e-5.
    """

    def __init__(self, hidden, heads_k, heads_v, key_dim, value_dim, kernel, *, allow_neg_eigval=True,
                 device=None, dtype=None):
        super().__init__()
        factory = {"device": device, "dtype": dtype}
        self.hidden, self.heads_k, self.heads_v = hidden, heads_k, heads_v
        self.key_dim, self.value_dim = key_dim, value_dim
        self.q_width, self.v_width = heads_k * key_dim, heads_v * value_dim
        self.allow_neg_eigval = allow_neg_eigval
        self.q_proj = nn.Linear(hidden, self.q_width, bias=False, **factory)
        self.k_proj = nn.Linear(hidden, self.q_width, bias=False, **factory)
        self.v_proj = nn.Linear(hidden, self.v_width, bias=False, **factory)
        self.q_conv1d = CausalDepthwiseConv1d(self.q_width, kernel, state_width=kernel-1, **factory)
        self.k_conv1d = CausalDepthwiseConv1d(self.q_width, kernel, state_width=kernel-1, **factory)
        self.v_conv1d = CausalDepthwiseConv1d(self.v_width, kernel, state_width=kernel-1, **factory)
        self.a_proj = nn.Linear(hidden, heads_v, bias=False, **factory)
        self.b_proj = nn.Linear(hidden, heads_v, bias=False, **factory)
        self.g_proj = nn.Linear(hidden, self.v_width, bias=False, **factory)
        self.o_proj = nn.Linear(self.v_width, hidden, bias=False, **factory)
        self.dt_bias = nn.Parameter(torch.ones(heads_v, **factory))
        self.A_log = nn.Parameter(torch.zeros(heads_v, **factory))
        self.rule = GatedDeltaRule(heads_k, heads_v, key_dim, value_dim, normalize_before_fp32=True)
        self.o_norm = GatedRMSNorm(value_dim, 1e-5, **factory)

    def forward(self, x, conv_state=None, recurrent_state=None, padding_mask=None):
        x = mask_olmicro_padding(x, padding_mask)
        past_q, past_k, past_v = (None, None, None) if conv_state is None else conv_state
        q, state_q = self.q_conv1d(self.q_proj(x), past_q)
        k, state_k = self.k_conv1d(self.k_proj(x), past_k)
        v, state_v = self.v_conv1d(self.v_proj(x), past_v)
        q = q.reshape(x.shape[0], x.shape[1], self.heads_k, self.key_dim)
        k = k.reshape_as(q)
        v = v.reshape(x.shape[0], x.shape[1], self.heads_v, self.value_dim)
        beta = self.b_proj(x).sigmoid()
        if self.allow_neg_eigval:
            beta = beta * 2.0
        g = -self.A_log.float().exp() * F.softplus(self.a_proj(x).float() + self.dt_bias)
        context, recurrent_state = self.rule(q, k, v, g, beta, recurrent_state)
        gated = self.o_norm(context, self.g_proj(x).reshape_as(context))
        return self.o_proj(gated.reshape(x.shape[0], x.shape[1], self.v_width)), (state_q, state_k, state_v), recurrent_state


class KeywiseForgetGate(nn.Module):
    """Low-rank projection of one log-decay per key channel (GLM KDA)."""

    def __init__(self, hidden, heads, head_dim, *, lower_bound=None, device=None, dtype=None):
        super().__init__()
        if lower_bound is not None and lower_bound >= 0:
            raise ValueError("Safe log-decay bound must be negative")
        factory = {"device": device, "dtype": dtype}
        self.heads, self.head_dim, self.lower_bound = heads, head_dim, lower_bound
        self.f_a_proj = nn.Linear(hidden, head_dim, bias=False, **factory)
        self.f_b_proj = nn.Linear(head_dim, heads * head_dim, bias=False, **factory)
        self.dt_bias = nn.Parameter(torch.zeros(heads * head_dim, device=device, dtype=torch.float32))
        self.A_log = nn.Parameter(torch.zeros(heads, device=device, dtype=torch.float32))

    def forward(self, x):
        gate = self.f_b_proj(self.f_a_proj(x)).float() + self.dt_bias.float()
        gate = gate.reshape(x.shape[0], x.shape[1], self.heads, self.head_dim)
        rate = self.A_log.float().exp().reshape(1, 1, self.heads, 1)
        if self.lower_bound is not None:
            return self.lower_bound * torch.sigmoid(rate * gate)
        # Match the pinned fallback's stable softplus formula for log decay.
        return -rate * F.softplus(gate, threshold=20.)


class KimiDeltaAttention(nn.Module):
    """GLM-style KDA mixer: separate Q/K/V projections, combined causal conv.

    The key-channel forget gate, sigmoid output gate and FP32 norm follow the
    pinned GLM5Next fallback. The original Kimi implementation uses external
    fused FLA kernels and separate convolution states; that wrapper is not
    represented as independently verified by this class.
    """

    def __init__(self, hidden, heads, head_dim, kernel, eps, *, lower_bound=None,
                 activation="silu", device=None, dtype=None):
        super().__init__()
        factory = {"device": device, "dtype": dtype}
        self.hidden, self.heads, self.head_dim = hidden, heads, head_dim
        self.width = heads * head_dim
        self.q_proj = nn.Linear(hidden, self.width, bias=False, **factory)
        self.k_proj = nn.Linear(hidden, self.width, bias=False, **factory)
        self.v_proj = nn.Linear(hidden, self.width, bias=False, **factory)
        self.conv1d = CausalDepthwiseConv1d(3 * self.width, kernel, activation=activation,
                                           device=device, dtype=torch.float32)
        self.forget_gate = KeywiseForgetGate(hidden, heads, head_dim, lower_bound=lower_bound, **factory)
        self.b_proj = nn.Linear(hidden, heads, bias=False, **factory)
        self.g_a_proj = nn.Linear(hidden, head_dim, bias=False, **factory)
        self.g_b_proj = nn.Linear(head_dim, self.width, bias=False, **factory)
        self.rule = GatedDeltaRule(heads, heads, head_dim, head_dim, keywise=True)
        self.o_norm = GatedRMSNorm(head_dim, eps, activation="sigmoid", strict_fp32_weight=True, **factory)
        self.o_proj = nn.Linear(self.width, hidden, bias=False, **factory)

    def forward(self, x, conv_state=None, recurrent_state=None, padding_mask=None):
        x = mask_padding(x, padding_mask)
        mixed = torch.cat((self.q_proj(x), self.k_proj(x), self.v_proj(x)), dim=-1)
        mixed, conv_state = self.conv1d(mixed, conv_state)
        q, k, v = mixed.split(self.width, dim=-1)
        q = q.reshape(x.shape[0], x.shape[1], self.heads, self.head_dim)
        k, v = k.reshape_as(q), v.reshape_as(q)
        g = self.forget_gate(x)
        beta = self.b_proj(x).sigmoid()
        context, recurrent_state = self.rule(q, k, v, g, beta, recurrent_state)
        gate = self.g_b_proj(self.g_a_proj(x)).reshape_as(context)
        output = self.o_proj(self.o_norm(context, gate).reshape(x.shape[0], x.shape[1], self.width))
        return output, conv_state, recurrent_state


def mamba2_forget(state, dt, A):
    return state * (dt[..., None, None] * A[None, :, None, None]).exp()


def mamba2_write(x, dt, B):
    return dt[..., None, None] * x[..., None] * B[..., None, :]


def mamba2_read(state, C, x, D):
    return (state * C[..., None, :]).sum(-1) + x * D[None, :, None]


class Mamba2StateStep(nn.Module):
    """One executed selective SSM step, after dt bias/softplus/group expansion."""

    def forward(self, x, dt, A, B, C, D, state):
        updated = mamba2_forget(state, dt, A) + mamba2_write(x, dt, B)
        output = mamba2_read(updated, C, x, D)
        return output, updated


class Mamba2SelectiveScan(nn.Module):
    """Unfused scalar-A selective SSM (Mamba2/SSD), grouped B/C inputs.

    x [B,T,H,P]; raw dt [B,T,H]; A,D,dt_bias [H]; B/C [B,T,G,N].
    The persistent FP32 SSM state is [B,H,P,N], independent of T. The
    discretization uses exp(A*dt) for the old state and dt*B*x for writes,
    as in the pinned Nemotron-H fallback (not full zero-order-hold B-bar).
    """

    def __init__(self, heads, head_dim, groups, state_dim, *, dt_limit=(0., float("inf"))):
        super().__init__()
        if min(heads, head_dim, groups, state_dim) < 1 or heads % groups:
            raise ValueError("B/C groups must divide the head count")
        if not 0 <= dt_limit[0] <= dt_limit[1]:
            raise ValueError("Invalid time-step limit")
        self.heads, self.head_dim, self.groups, self.state_dim = heads, head_dim, groups, state_dim
        self.dt_limit = dt_limit
        self.step = Mamba2StateStep()

    def forward(self, x, dt, A, B, C, D, dt_bias, state=None):
        # Match the chunk fallback's dtype order for time-step bias/softplus.
        dt = F.softplus(dt + dt_bias.to(dt.dtype))
        dt = dt.clamp(min=self.dt_limit[0], max=self.dt_limit[1])
        x, dt, A, B, C, D = (a.float() for a in (x, dt, A, B, C, D))
        repeat = self.heads // self.groups
        B = B.repeat_interleave(repeat, dim=2)
        C = C.repeat_interleave(repeat, dim=2)
        state = x.new_zeros((x.shape[0], self.heads, self.head_dim, self.state_dim)) if state is None else state.float()
        values = []
        for i in range(x.shape[1]):
            value, state = self.step(x[:, i], dt[:, i], A, B[:, i], C[:, i], D, state)
            values.append(value)
        return (torch.stack(values, dim=1) if values else x[:, :0]), state


class Mamba2Mixer(nn.Module):
    """Nemotron-H fallback: packed gate/x/B/C/dt, conv, SSM, gate-then-group-RMS.

    The validated source path uses default unbounded positive dt. The standard
    scan consistently clips finite dt limits in all phases, while the pinned
    per-token fallback omits the clamp; finite-bound decode parity is not claimed.
    """

    def __init__(self, hidden, heads, head_dim, groups, state_dim, kernel, eps, *, bias=False,
                 conv_bias=True, activation="silu", dt_limit=(0., float("inf")), device=None, dtype=None):
        super().__init__()
        factory = {"device": device, "dtype": dtype}
        self.hidden, self.heads, self.head_dim = hidden, heads, head_dim
        self.groups, self.state_dim = groups, state_dim
        self.inner = heads * head_dim
        self.conv_dim = self.inner + 2 * groups * state_dim
        self.in_proj = nn.Linear(hidden, self.inner + self.conv_dim + heads, bias=bias, **factory)
        self.conv1d = CausalDepthwiseConv1d(self.conv_dim, kernel, bias=conv_bias, activation=activation, **factory)
        self.dt_bias = nn.Parameter(torch.ones(heads, **factory))
        self.A_log = nn.Parameter(torch.zeros(heads, **factory))
        self.D = nn.Parameter(torch.ones(heads, **factory))
        self.scan = Mamba2SelectiveScan(heads, head_dim, groups, state_dim, dt_limit=dt_limit)
        self.norm = GatedRMSNorm(self.inner, eps, group_size=self.inner // groups,
                                 norm_before_gate=False, **factory)
        self.out_proj = nn.Linear(self.inner, hidden, bias=bias, **factory)

    def forward(self, x, conv_state=None, recurrent_state=None, padding_mask=None):
        input_dtype = x.dtype
        previous_state = recurrent_state
        x = mask_padding(x, padding_mask)
        gate, xbc, dt = self.in_proj(x).split((self.inner, self.conv_dim, self.heads), dim=-1)
        xbc, conv_state = self.conv1d(xbc, conv_state)
        xbc = mask_padding(xbc, padding_mask)
        x, B, C = xbc.split((self.inner, self.groups * self.state_dim, self.groups * self.state_dim), dim=-1)
        b, t = x.shape[:2]
        x = x.reshape(b, t, self.heads, self.head_dim)
        B = B.reshape(b, t, self.groups, self.state_dim)
        C = C.reshape_as(B)
        out, recurrent_state = self.scan(x, dt, -self.A_log.float().exp(), B, C, self.D, self.dt_bias, recurrent_state)
        out = cast_mamba_decode(out, x, previous_state)
        out = self.norm(out.reshape(b, t, self.inner), gate).to(input_dtype)
        return self.out_proj(out), conv_state, recurrent_state


def cast_mamba_decode(out, x, previous_state):
    """Pinned fallback emits the source dtype on single-token cached decode."""
    return out.to(x.dtype) if previous_state is not None and x.shape[1] == 1 else out


def build_gdn(config, *, device=None, dtype=None):
    """Construct a reviewed Qwen packed-QKV GDN from the text configuration."""
    config = config.get("text_config", config)
    if config.get("model_type") not in (None, "qwen3_5_moe_text", "qwen3_5_text", "qwen4_exp_text", "qwen4_moe_text"):
        raise ValueError("Packed GDN builder only covers reviewed Qwen text types")
    return GatedDeltaNet(config["hidden_size"], config["linear_num_key_heads"], config["linear_num_value_heads"],
                         config["linear_key_head_dim"], config["linear_value_head_dim"],
                         config["linear_conv_kernel_dim"], config.get("rms_norm_eps", 1e-6),
                         activation=config.get("hidden_act", "silu"),
                         output_gate=config.get("output_gate_type") or "silu", device=device, dtype=dtype)


def build_olmicro_gdn(config, *, device=None, dtype=None):
    if config.get("model_type") not in (None, "olmicro"):
        raise ValueError("Separate-projection GDN builder only covers Olmicro")
    return OlmicroDeltaNet(config["hidden_size"], config["linear_num_key_heads"], config["linear_num_value_heads"],
                          config["linear_key_head_dim"], config["linear_value_head_dim"], config["linear_conv_kernel_dim"],
                          allow_neg_eigval=config["linear_allow_neg_eigval"], device=device, dtype=dtype)


def build_glm_kda(config, *, device=None, dtype=None):
    """GLM5Next checkpoint schema has linear_attn_config or flattened fields."""
    config = config.get("text_config", config)
    if config.get("model_type") not in (None, "glm5_next_text"):
        raise ValueError("KDA builder only covers the GLM5Next fallback")
    linear = config.get("linear_attn_config", {})
    heads = config.get("linear_num_heads", linear.get("num_heads"))
    dim = config.get("linear_head_dim", linear.get("head_dim"))
    kernel = config.get("linear_conv_kernel_dim", linear.get("short_conv_kernel_size"))
    lower = config.get("linear_lower_bound", linear.get("gate_lower_bound"))
    return KimiDeltaAttention(config["hidden_size"], heads, dim, kernel, config["rms_norm_eps"],
                              lower_bound=lower, activation=config["hidden_act"], device=device, dtype=dtype)


def build_mamba2(config, *, device=None, dtype=None):
    """Construct the text-only Nemotron-H Mamba2 mixer from reviewed config."""
    cfg = config.get("llm_config", config.get("text_config", config))
    if cfg.get("model_type") not in (None, "nemotron_h"):
        raise ValueError("Mamba builder only covers the reviewed Nemotron-H fallback")
    raw_limit = cfg.get("time_step_limit", [0., float("inf")])
    limit = tuple(float(x["__float__"]) if isinstance(x, dict) else float(x) for x in raw_limit)
    return Mamba2Mixer(cfg["hidden_size"], cfg["mamba_num_heads"], cfg["mamba_head_dim"], cfg["n_groups"],
                       cfg["ssm_state_size"], cfg["conv_kernel"], cfg["layer_norm_epsilon"],
                       bias=cfg.get("use_bias", False), conv_bias=cfg["use_conv_bias"],
                       activation=cfg["mamba_hidden_act"], dt_limit=limit, device=device, dtype=dtype)


def state_contract(module, batch=1, model_dtype="float32"):
    """Separate state ownership and storage cost from execution tensors.

    One pair per independently stateful mixer invocation/layer. Parameter
    sharing alone does NOT imply state sharing; scheduling code must select the
    owner explicitly. Tensors are retained between calls, never grown with T.
    """
    if isinstance(module, (GatedDeltaNet, OlmicroDeltaNet)):
        rec = [batch, module.heads_v, module.key_dim, module.value_dim]
    elif isinstance(module, KimiDeltaAttention):
        rec = [batch, module.heads, module.head_dim, module.head_dim]
    elif isinstance(module, Mamba2Mixer):
        rec = [batch, module.heads, module.head_dim, module.state_dim]
    else:
        raise TypeError("State contract requires a reviewed recurrent mixer")
    convs = (("convolution_q", module.q_conv1d), ("convolution_k", module.k_conv1d), ("convolution_v", module.v_conv1d)) \
        if isinstance(module, OlmicroDeltaNet) else (("convolution", module.conv1d),)
    return [{"name": name, "owner": "layer-local causal conv", "shape": [batch, conv.in_channels, conv.state_width],
             "dtype": model_dtype, "lifetime": "sequence", "access": "read/write"} for name, conv in convs] + [
        {"name": "recurrent", "owner": "layer-local recurrence", "shape": rec,
         "dtype": "float32", "lifetime": "sequence", "access": "read/write"}]
