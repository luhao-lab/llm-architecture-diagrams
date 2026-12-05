"""Composable residual, memory and loop mechanisms from pinned source forwards.

These modules describe arithmetic and state ownership, not production kernels.
Hidden states use [B,T,D]; hyper-connections add a copy axis [B,T,C,D].
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .state import ExecutionStep, ExecutionPlan
from .attention_variants import FullPrecisionRMSNorm


def depth_attention(stacked_states, query, norm, normalize_values=True):
    """Attend across residual history at each token, not across token positions."""
    keys = norm(stacked_states.float())
    values = keys if normalize_values else stacked_states.float()
    logits = torch.einsum("...nd,qd->...qn", keys, query.float()) * query.shape[-1] ** -0.5
    return torch.softmax(logits, dim=-1) @ values


class BlockAttentionResidual(nn.Module):
    """Inkling2 and Inkling2Loop block attention residual; normalized K and V."""

    def __init__(self, hidden_size, num_queries=1, eps=1e-6, normalize_values=True, *, device=None):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(num_queries, hidden_size, device=device, dtype=torch.float32))
        self.norm = FullPrecisionRMSNorm(hidden_size, eps, with_scale=False)
        self.normalize_values = normalize_values

    def forward(self, block_states, partial_block_state):
        stacked = torch.cat((block_states, partial_block_state.unsqueeze(-2)), dim=-2)
        return depth_attention(stacked, self.query, self.norm, self.normalize_values).unbind(-2)


class MessageAttentionResidual(nn.Module):
    """Inkling2 Mini: four learned queries per shared core layer (Q,K,V,FFN)."""

    def __init__(self, hidden_size, core_depth, eps=1e-6, *, device=None):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(core_depth, 4, hidden_size, device=device, dtype=torch.float32))
        self.norm = FullPrecisionRMSNorm(hidden_size, eps, with_scale=False)

    def forward(self, block_states, partial_block_state, core_index):
        stacked = torch.cat((block_states, partial_block_state.unsqueeze(-2)), dim=-2)
        return depth_attention(stacked, self.query[core_index], self.norm)


class MessageGate(nn.Module):
    """Inkling's FP32 signed gates: (1 - tanh(f)) * x + tanh(g) * message."""

    def __init__(self, hidden_size, rank, eps=1e-6, *, device=None, dtype=None):
        super().__init__()
        self.norm = FullPrecisionRMSNorm(hidden_size, eps, with_scale=False)
        self.down_proj = nn.Linear(2 * hidden_size, rank, bias=False, device=device, dtype=dtype)
        self.forget_gate_proj = nn.Linear(rank, hidden_size, bias=False, device=device, dtype=torch.float32)
        self.message_gate_proj = nn.Linear(rank, hidden_size, bias=False, device=device, dtype=torch.float32)

    def forward(self, hidden_states, message):
        hidden, message = hidden_states.float(), message.float()
        joined = torch.cat((self.norm(hidden), self.norm(message)), -1)
        gate_input = self.down_proj(joined.to(self.down_proj.weight.dtype)).float()
        forget = torch.tanh(self.forget_gate_proj(gate_input))
        write = torch.tanh(self.message_gate_proj(gate_input))
        return (1 - forget) * hidden + write * message


@dataclass(frozen=True)
class LoopInvocation:
    layer: int
    state_slot: int
    phase: str
    pass_index: int = 0


def loop_plan(depth, core_start, core_end, loops):
    """Execution order and Inkling2's distinct cache slots per repeated pass."""
    if not 0 <= core_start < core_end <= depth or loops < 1:
        raise ValueError("Invalid loop boundaries or pass count")
    plan = [LoopInvocation(i, i, "prelude") for i in range(core_start)]
    for p in range(loops):
        for i in range(core_start, core_end):
            slot = i if p == 0 else depth + (p - 1) * (core_end - core_start) + i - core_start
            plan.append(LoopInvocation(i, slot, "core", p))
    plan.extend(LoopInvocation(i, i, "coda") for i in range(core_end, depth))
    return tuple(plan)


def loop_execution_plan(plan, phase="decode", slots=()):
    """Derive unified schedule; callers supply typed slot layouts if known."""
    steps = []
    for invocation in plan:
        actor = f"execution.{invocation.state_slot}"
        owned = tuple(slot.name for slot in slots if slot.owner == actor)
        steps.append(ExecutionStep(actor, f"layer.{invocation.layer}", actor,
                                   owned if phase == "decode" else (), owned))
    return ExecutionPlan(phase, tuple(steps), tuple(slots))


class LoopTransformer(nn.Module):
    """Generic sequential loop composition, distinct parameter and cache identity.

    Each layer must implement (hidden, state) -> (hidden, next_state). This is a
    generic sequential loop, not the Inkling reset/message execution law.
    """

    def __init__(self, prelude, core, coda, loops):
        super().__init__()
        prelude, core, coda = list(prelude), list(core), list(coda)
        self.layers = nn.ModuleList(prelude + core + coda)
        self.plan = loop_plan(len(self.layers), len(prelude), len(prelude) + len(core), loops)

    def forward(self, x, states=None):
        states = [None] * len(self.plan) if states is None else list(states)
        if len(states) != len(self.plan):
            raise ValueError("Each execution step requires one state slot")
        for step in self.plan:
            x, states[step.state_slot] = self.layers[step.layer](x, states[step.state_slot])
        return x, tuple(states)


class InklingResetLoop(nn.Module):
    """Source-specific schedule: reset each later pass to pre-loop states.

    Layers are injected real or fixture mechanisms with signature
      (hidden, blocks, messages, state) -> (next_hidden, next_state).
    The pass-specific Q/K/V/FFN message gates live inside those layers.
    The state sequence has one slot for each executed layer, even when
    parameter layers are shared; the previous pass's messages are ephemeral.
    """

    def __init__(self, layers, core_start, core_end, loops, block_size, message_input):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.core_start, self.core_end = core_start, core_end
        self.block_size = block_size
        if block_size <= 0:
            raise ValueError("Positive residual block size required")
        self.plan = loop_plan(len(self.layers), core_start, core_end, loops)
        self.message_input = message_input

    def forward(self, hidden, states=None):
        states = [None] * len(self.plan) if states is None else list(states)
        if len(states) != len(self.plan):
            raise ValueError("Each execution step requires one state slot")
        blocks = hidden.new_zeros(*hidden.shape[:-1], 0, hidden.shape[-1])
        for step in self.plan:
            i, p = step.layer, step.pass_index
            if step.phase == "core" and i == self.core_start:
                if p == 0:
                    pre_hidden, pre_blocks = hidden, blocks
                else:
                    # Original skips the state appended at the first core boundary.
                    previous_blocks = blocks[..., pre_blocks.shape[-2] + 1:, :]
                    previous_hidden = hidden
                    hidden, blocks = pre_hidden, pre_blocks
            messages = (self.message_input(previous_blocks, previous_hidden, i - self.core_start)
                        if step.phase == "core" and p > 0 else None)
            updated, states[step.state_slot] = self.layers[i](hidden, blocks, messages, states[step.state_slot])
            if i % self.block_size == 0:
                blocks = torch.cat((blocks, hidden.unsqueeze(-2)), dim=-2)
            hidden = updated
        return hidden, blocks, tuple(states)


class HCMixer(nn.Module):
    """DeepSeek V4/V4.1 mHC projection, sigmoid gates and finite Sinkhorn."""

    def __init__(self, hidden_size, copies, iters=20, eps=1e-6, norm_eps=1e-6, *, device=None):
        super().__init__()
        if copies < 1 or iters < 1:
            raise ValueError("Positive copy count/iteration count required")
        self.copies, self.iters, self.eps, self.norm_eps = copies, iters, eps, norm_eps
        mix_dim = copies * (copies + 2)
        self.projection = nn.Linear(copies * hidden_size, mix_dim, bias=False, dtype=torch.float32, device=device)
        self.scale = nn.Parameter(torch.ones(3, dtype=torch.float32, device=device))
        self.base = nn.Parameter(torch.zeros(mix_dim, dtype=torch.float32, device=device))

    def forward(self, x):
        flat = x.flatten(-2).float()
        mix = self.projection(flat) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + self.norm_eps)
        pre, post, comb = mix.split((self.copies, self.copies, self.copies ** 2), -1)
        bp, bo, bc = self.base.split((self.copies, self.copies, self.copies ** 2))
        pre = torch.sigmoid(pre * self.scale[0] + bp) + self.eps
        post = 2 * torch.sigmoid(post * self.scale[1] + bo)
        comb = (comb * self.scale[2] + bc).unflatten(-1, (self.copies, self.copies))
        comb = torch.softmax(comb, dim=-1) + self.eps
        comb = comb / (comb.sum(-2, keepdim=True) + self.eps)
        for _ in range(self.iters - 1):
            comb = comb / (comb.sum(-1, keepdim=True) + self.eps)
            comb = comb / (comb.sum(-2, keepdim=True) + self.eps)
        return pre, post, comb


def hc_collapse(x, pre):
    return (pre.unsqueeze(-1) * x.float()).sum(-2).to(x.dtype)


def hc_expand(y, residual, post, comb):
    return (post.unsqueeze(-1) * y.unsqueeze(-2)
            + (comb.unsqueeze(-1) * residual.unsqueeze(-2)).sum(-3)).to(y.dtype)


class MHCSublayer(nn.Module):
    """DeepSeek V4 normal mHC: one mixer supplies this sublayer's pre/post/comb."""

    def __init__(self, mixer, norm, mechanism):
        super().__init__()
        self.mixer, self.norm, self.mechanism = mixer, norm, mechanism

    def forward(self, x):
        pre, post, comb = self.mixer(x)
        y = self.mechanism(self.norm(hc_collapse(x, pre)))
        return hc_expand(y, x, post, comb)


class SinglePassMHCSublayer(nn.Module):
    """DeepSeek V4.1: previous sublayer's pre-mix collapses this input.

    Current mixer computes current post/comb and the next sublayer's pre.
    The carry must be explicit across sublayer and block boundaries.
    """

    def __init__(self, mixer, norm, mechanism):
        super().__init__()
        self.mixer, self.norm, self.mechanism = mixer, norm, mechanism

    def forward(self, x, pre):
        next_pre, post, comb = self.mixer(x)
        y = self.mechanism(self.norm(hc_collapse(x, pre)))
        return hc_expand(y, x, post, comb), next_pre


class EngramHash(nn.Module):
    """V4.1 n-gram ids over the supplied upstream compressed-token map.

    The state is an explicit tail of compressed IDs (including DEAD=-1).
    The source stores all positions; retaining only N-1 previous positions
    is an exactly sufficient reference state for contiguous chunks. Tokenizer
    normalization and hash-prime/multiplier generation happen upstream.
    """

    def __init__(self, token_map, multipliers, primes, offsets, pad_id):
        super().__init__()
        self.pad_id = int(pad_id)
        for name, obj in (("token_map", token_map), ("multipliers", multipliers),
                          ("primes", primes), ("offsets", offsets)):
            self.register_buffer(name, torch.as_tensor(obj, dtype=torch.long), persistent=False)
        self.ngram = self.multipliers.shape[-1]
        if self.ngram < 2:
            raise ValueError("Engram requires at least 2-gram history")

    def forward(self, input_ids, state=None, token_mask=None):
        compressed = self.token_map[input_ids]
        if token_mask is not None:
            compressed = torch.where(token_mask, compressed, -1)
        if state is None:
            state = compressed.new_full((compressed.shape[0], self.ngram - 1), self.pad_id)
        sequence = torch.cat((state, compressed), dim=-1)
        n = input_ids.shape[-1]
        blocked = torch.zeros_like(compressed, dtype=torch.bool)
        tokens = []
        for shift in range(self.ngram):
            source = sequence[:, self.ngram - 1 - shift:self.ngram - 1 - shift + n]
            blocked = blocked | (source == -1)
            tokens.append(torch.where(blocked, self.pad_id, source))
        products = torch.stack(tokens, -1).unsqueeze(2) * self.multipliers
        rolling, hashes = products[..., 0], []
        for i in range(1, self.ngram):
            rolling = torch.bitwise_xor(rolling, products[..., i])
            hashes.append(rolling.unsqueeze(-1) % self.primes[:, i - 1])
        return torch.cat(hashes, dim=-1) + self.offsets, sequence[:, -(self.ngram - 1):]


class EngramMemory(nn.Module):
    """DeepSeek V4.1 signed-square-root gated hash table contribution.

    Input residual copies [B,T,C,D], IDs [B,T,N], token mask [B,T].
    No distributed sharding or quantized projections; all table rows local.
    """

    def __init__(self, rows, hash_cols, head_dim, hidden_size, copies, eps=1e-6, *, device=None, dtype=None):
        super().__init__()
        self.dim, self.hc_mult, self.eps, self.clamp_value = hidden_size, copies, eps, 1e-6
        self.embed = nn.Embedding(rows, head_dim, device=device, dtype=dtype)
        self.wkv = nn.Linear(hash_cols * head_dim, hidden_size * (copies + 1), bias=False, device=device, dtype=dtype)
        self.q_weight = nn.Parameter(torch.ones(copies, hidden_size, device=device, dtype=dtype))
        self.k_weight = nn.Parameter(torch.ones(copies, hidden_size, device=device, dtype=dtype))

    def forward(self, x, hash_ids, token_mask=None):
        key, value = self.wkv(self.embed(hash_ids).flatten(-2)).split((self.hc_mult * self.dim, self.dim), -1)
        k = key.float().unflatten(-1, (self.hc_mult, self.dim))
        h = x.float()
        rstd = torch.rsqrt(h.square().mean(-1) + self.eps) * torch.rsqrt(k.square().mean(-1) + self.eps)
        dot = (h * (self.q_weight.float() * self.k_weight.float()) * k).sum(-1) * rstd * self.dim ** -.5
        signed = torch.copysign(dot.abs().clamp_min(self.clamp_value).sqrt(), dot)
        gate = torch.sigmoid(signed)
        if token_mask is not None:
            gate = gate.masked_fill(~token_mask.unsqueeze(-1), 0)
        return (h + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(x.dtype)


class PerLayerEmbedding(nn.Module):
    """Gemma4 token-identity + context-aware per-layer input, [B,T,L,P]."""

    def __init__(self, vocab_size, hidden_size, layers, ple_dim, eps=1e-6, *, device=None, dtype=None):
        super().__init__()
        self.layers, self.ple_dim = layers, ple_dim
        self.token_table = nn.Embedding(vocab_size, layers * ple_dim, device=device, dtype=dtype)
        self.projection = nn.Linear(hidden_size, layers * ple_dim, bias=False, device=device, dtype=dtype)
        self.norm = FullPrecisionRMSNorm(ple_dim, eps, device=device, dtype=dtype)
        self.embed_scale, self.project_scale = ple_dim ** .5, hidden_size ** -.5

    def forward(self, input_ids, inputs_embeds):
        identity = (self.token_table(input_ids) * self.embed_scale).unflatten(-1, (self.layers, self.ple_dim))
        context = (self.projection(inputs_embeds) * self.project_scale).unflatten(-1, (self.layers, self.ple_dim))
        return (self.norm(context) + identity) * 2 ** -.5


class PerLayerResidual(nn.Module):
    """Gemma4 injects the layer's PLE into a gated, normalized residual."""

    def __init__(self, hidden_size, ple_dim, eps=1e-6, *, device=None, dtype=None):
        super().__init__()
        self.gate = nn.Linear(hidden_size, ple_dim, bias=False, device=device, dtype=dtype)
        self.projection = nn.Linear(ple_dim, hidden_size, bias=False, device=device, dtype=dtype)
        self.norm = FullPrecisionRMSNorm(hidden_size, eps, device=device, dtype=dtype)

    def forward(self, x, per_layer_input):
        return x + self.norm(self.projection(F.gelu(self.gate(x), approximate="tanh") * per_layer_input))


def example_engram_hash():
    token_map = torch.tensor([0, 1, 0, 2, 3, 4])
    multipliers = torch.tensor([[3, 5, 7], [11, 13, 17]])
    primes = torch.tensor([[[7, 11], [13, 17]], [[19, 23], [29, 31]]])
    offsets = torch.cat([torch.zeros(2, 1, dtype=torch.long), primes.flatten(1).cumsum(-1)[:, :-1]], -1)
    return EngramHash(token_map, multipliers, primes, offsets, 1), (
        torch.randint(6, (2, 3)), torch.ones(2, 2, dtype=torch.long), torch.ones(2, 3, dtype=torch.bool))


def example_mhc():
    return MHCSublayer(HCMixer(8, 3, 4), nn.Identity(), nn.Linear(8, 8)), (torch.randn(2, 3, 3, 8),)


def example_single_pass_mhc():
    module = SinglePassMHCSublayer(HCMixer(8, 3, 4), nn.Identity(), nn.Linear(8, 8))
    return module, (torch.randn(2, 3, 3, 8), torch.rand(2, 3, 3))


class _LoopFixtureLayer(nn.Module):
    """A small injectable layer to exercise the schedule, not a real mixer."""
    def __init__(self, hidden):
        super().__init__()
        self.mix = nn.Linear(hidden, hidden)

    def forward(self, x, blocks, messages, state):
        y = self.mix(x)
        if messages is not None:
            y = y + messages.mean(-2)
        y = x + y
        return y, y.mean(-1)


def example_inkling_reset():
    module = InklingResetLoop([_LoopFixtureLayer(8) for _ in range(6)], 2, 4, 3, 2, MessageAttentionResidual(8, 2))
    return module, (torch.randn(2, 3, 8),)
