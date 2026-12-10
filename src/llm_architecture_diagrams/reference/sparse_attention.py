"""Unfused DSA, compressed sparse attention and explicit logical shared state.

These modules express floating-point source semantics, not production kernels,
quantization, distributed collectives or physical paged-cache layouts.  The
indexer uses physical token slots and a caller-provided visibility mask; static
cache negative prefixes and packed-token compaction are not modeled.
"""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .attention import append_cache, merge_heads, split_heads
from .attention_variants import FullPrecisionRMSNorm, interleaved_rotary_tail, partial_rotary
from .mla import MLA, interleaved_rope


def causal_visibility(batch, query_tokens, past_length, device=None):
    """Unpadded contiguous sequence visibility in physical token coordinates."""
    q = past_length + torch.arange(query_tokens, device=device)
    k = torch.arange(past_length + query_tokens, device=device)
    return (k[None, :] <= q[:, None]).unsqueeze(0).expand(batch, -1, -1)


def index_scores(q, k, weights, scale):
    """DSA score = sum per-head linear weight × ReLU(scaled QK).

    q [B,H,T,d], k [B,S,d], weights [B,T,H]. Accumulate in FP32.
    Head normalization H**-0.5 belongs to the linear head weights.
    """
    per_head = (torch.matmul(q.float(), k.float().transpose(-1, -2).unsqueeze(1)) * scale).relu()
    return torch.matmul(weights.float().unsqueeze(-2), per_head.transpose(1, 2)).squeeze(-2)


def select_topk(scores, visible, budget, *, position_order=False):
    """Select visible slots only; fixed budget uses -1 sentinels when unavailable."""
    if budget < 0:
        raise ValueError("Top-k budget must be nonnegative")
    masked = scores.masked_fill(~visible, -torch.inf)
    k = min(budget, masked.shape[-1])
    values, indices = masked.topk(k, dim=-1)
    indices = indices.masked_fill(values == -torch.inf, -1)
    if position_order:
        # Sort valid slots by position; invalid entries stay at the end.
        indices = indices.masked_fill(indices < 0, masked.shape[-1]).sort(dim=-1).values
        indices = indices.masked_fill(indices == masked.shape[-1], -1)
    return F.pad(indices, (0, budget - k), value=-1).to(torch.int32)


def topk_additive_mask(indices, kv_length, dtype):
    """A dense eager mask derived from sparse physical selections.

    The extra dummy column absorbs -1 entries; it never masks out a real slot.
    This implementation requires at least one selected key per executed query
    (padded query rows should not enter DSA's dense eager attention).
    """
    valid = (indices >= 0) & (indices < kv_length)
    slots = indices.long().masked_fill(~valid, kv_length)
    allowed = torch.zeros(*indices.shape[:-1], kv_length + 1,
                          device=indices.device, dtype=torch.bool)
    allowed = allowed.scatter(-1, slots, True)
    return torch.zeros_like(allowed[..., :kv_length], dtype=dtype).masked_fill(
        ~allowed[..., :kv_length], -torch.inf).unsqueeze(1)


class DSAIndexer(nn.Module):
    """DeepSeek-V3.2 / GLM-MoE-DSA logical key cache and lightweight selector.

    Queries derive from normalized q_resid. Index keys are independent of
    MLA's compressed KV. DeepSeek applies half-split prefix RoPE; GLM uses
    interleaved prefix RoPE whose *output* is half-split, like upstream.
    The no_grad boundary matches both pinned inference/source forward methods.
    """
    def __init__(self, hidden, q_rank, heads, head_dim, rope_dim, budget, *,
                 interleave=False, device=None, dtype=None):
        super().__init__()
        if not 0 < rope_dim <= head_dim or rope_dim % 2:
            raise ValueError("Indexer rotary dimension must be positive/even and fit the head")
        self.heads, self.head_dim, self.rope_dim, self.budget = heads, head_dim, rope_dim, budget
        self.interleave = interleave
        factory = {"device": device, "dtype": dtype}
        self.wq_b = nn.Linear(q_rank, heads * head_dim, bias=False, **factory)
        self.wk = nn.Linear(hidden, head_dim, bias=False, **factory)
        self.k_norm = nn.LayerNorm(head_dim, eps=1e-6, **factory)
        # Source model marks indexer.weights_proj as keep-in-FP32.
        self.weights_proj = nn.Linear(hidden, heads, bias=False, device=device, dtype=torch.float32)

    @torch.no_grad()
    def forward(self, x, q_resid, cos, sin, visible, past_index_key=None):
        q = split_heads(self.wq_b(q_resid), self.heads, self.head_dim)
        k = self.k_norm(self.wk(x)).unsqueeze(1)
        if self.interleave:
            qr, kr = interleaved_rope(q[..., :self.rope_dim], k[..., :self.rope_dim], cos, sin)
            q = torch.cat((qr, q[..., self.rope_dim:]), dim=-1)
            k = torch.cat((kr, k[..., self.rope_dim:]), dim=-1)
        else:
            q, k = partial_rotary(q, cos, sin), partial_rotary(k, cos, sin)
        k = k.squeeze(1)
        if past_index_key is not None:
            k = torch.cat((past_index_key, k), dim=1)
        weights = self.weights_proj(x.to(self.weights_proj.weight.dtype)).float() * self.heads ** -0.5
        scores = index_scores(q, k, weights, self.head_dim ** -0.5)
        return select_topk(scores, visible, self.budget), k


class DSAState(NamedTuple):
    latent: torch.Tensor | None
    rotated_key: torch.Tensor | None
    index_key: torch.Tensor | None


class DSAAttention(nn.Module):
    """Reuse MLA compression/core; add DSA index state or cross-layer index reuse.

    Owner layers have one index key per token. Shared-index layers allocate
    no indexer parameters or index-key cache. Every layer still owns its own
    compressed MLA KV. Reuse indices for the *same query chunk*, never past.
    """
    def __init__(self, mla, indexer=None):
        super().__init__()
        if mla.query.direct is not None:
            raise ValueError("DSA expects the low-rank query path")
        self.mla, self.indexer = mla, indexer

    def forward(self, x, cos, sin, visible, state=None, shared_indices=None):
        state = DSAState(None, None, None) if state is None else state
        query = self.mla.query
        q_resid = query.norm(query.down(x))
        q_nope, q_rope = split_heads(query.up(q_resid), query.heads,
                                     query.nope_dim + query.rope_dim).split(
                                         (query.nope_dim, query.rope_dim), dim=-1)
        latent, k_rope = self.mla.compression(x)
        q_rope, k_rope = interleaved_rope(q_rope, k_rope, cos, sin)
        latent = append_cache(state.latent, latent)
        k_rope = append_cache(state.rotated_key, k_rope)
        if self.indexer is None:
            if shared_indices is None:
                raise ValueError("Shared DSA layer requires current indices from its index owner")
            if state.index_key is not None:
                raise ValueError("A shared DSA layer must not own an indexer key cache")
            indices, index_key = shared_indices, None
        else:
            indices, index_key = self.indexer(x, q_resid, cos, sin, visible, state.index_key)
        mask = topk_additive_mask(indices, latent.shape[2], q_nope.dtype)
        context, weights = self.mla.core(q_nope, q_rope, latent, k_rope, mask)
        return self.mla.output(merge_heads(context)), weights, DSAState(latent, k_rope, index_key), indices


def build_dsa(config, *, layer_idx=0, mode="expanded", device=None, dtype=None):
    """Reviewed DeepSeek-V3.2/GLM-MoE-DSA binding (caller supplies RoPE/visibility)."""
    from .mla import yarn_attention_scale
    kind = config["model_type"]
    if kind not in ("deepseek_v32", "glm_moe_dsa"):
        raise ValueError(f"Unreviewed DSA model: {kind}")
    nope, rope = config["qk_nope_head_dim"], config["qk_rope_head_dim"]
    factors = dict(config.get("rope_parameters") or config.get("rope_scaling") or {})
    if "type" in factors:
        factors["rope_type"] = factors["type"]
    factory = {"device": device, "dtype": dtype}
    mla = MLA(config["hidden_size"], config["num_attention_heads"], config["q_lora_rank"],
              config["kv_lora_rank"], nope, rope, config["v_head_dim"],
              scale=yarn_attention_scale(nope+rope, factors), bias=config.get("attention_bias", False),
              # Source attention uses RMSNorm(rank) without passing model eps.
              eps=1e-6, dropout=config.get("attention_dropout", 0.),
              rope_interleave=True, mode=mode, **factory)
    types = config.get("indexer_types")
    if types is not None and types[layer_idx] == "shared":
        return DSAAttention(mla)
    indexer = DSAIndexer(config["hidden_size"], config["q_lora_rank"], config["index_n_heads"],
                         config["index_head_dim"], rope, config["index_topk"],
                         interleave=kind == "glm_moe_dsa", **factory)
    return DSAAttention(mla, indexer)


class CompressorState(NamedTuple):
    tail_value: torch.Tensor
    tail_score: torch.Tensor
    previous_value: torch.Tensor | None
    previous_score: torch.Tensor | None


class SoftmaxPoolCompressor(nn.Module):
    """Featurewise learned softmax pooling; explicit state buffers.

    Ratio 1: projection + RMSNorm, no gate (V4.1). Non-overlap: R tokens
    pooled into one vector. Overlap: previous group's first half + current
    second half (DeepSeek V4 CSA r=4 only). APE is position-dependent gate
    bias, never a value. Returns *pre-RoPE* latents of completed groups and
    at most R-1 pending values/scores (+ one previous group when overlapping).
    """
    def __init__(self, hidden, head_dim, ratio, *, overlap=False, positional_bias=False,
                 eps=1e-6, device=None, dtype=None):
        super().__init__()
        if ratio < 1 or (ratio == 1 and (overlap or positional_bias)):
            raise ValueError("Invalid compression group configuration")
        self.ratio, self.head_dim, self.overlap = ratio, head_dim, overlap
        width = head_dim * (2 if overlap else 1)
        self.wkv = nn.Linear(hidden, width, bias=False, device=device,
                             dtype=torch.float32 if ratio > 1 else dtype)
        self.wgate = nn.Linear(hidden, width, bias=False, device=device, dtype=torch.float32) if ratio > 1 else None
        self.ape = nn.Parameter(torch.zeros(ratio, width, dtype=torch.float32, device=device)) if positional_bias else None
        self.norm = FullPrecisionRMSNorm(head_dim, eps, device=device, dtype=dtype)

    def forward(self, x, state=None):
        if self.ratio == 1:
            return self.norm(self.wkv(x)), None
        r = self.ratio
        value, score = F.linear(x.float(), self.wkv.weight.float()), F.linear(x.float(), self.wgate.weight.float())
        if state is not None:
            value = torch.cat((state.tail_value, value), dim=1)
            score = torch.cat((state.tail_score, score), dim=1)
        b, size, width = value.shape
        groups = size // r
        cutoff = groups * r
        # Non-overlap has no previous-group state at all; a missing group in
        # overlap also needs no allocation until the first group is completed.
        previous_value = None if state is None else state.previous_value
        previous_score = None if state is None else state.previous_score
        values = value[:, :cutoff].reshape(b, groups, r, width)
        scores = score[:, :cutoff].reshape(b, groups, r, width)
        if self.overlap and groups:
            # Only carry previous group raw values/scores (APE added below).
            if previous_value is None:
                previous_value = values.new_zeros(b, r, width)
                previous_score = scores.new_full((b, r, width), -torch.inf)
            shifted_v = torch.cat((previous_value.unsqueeze(1), values[:, :-1]), dim=1)
            shifted_s = torch.cat((previous_score.unsqueeze(1), scores[:, :-1]), dim=1)
            previous_value, previous_score = values[:, -1], scores[:, -1]
            if self.ape is not None:
                shifted_s, scores = shifted_s + self.ape, scores + self.ape
            values = torch.cat((shifted_v[..., :self.head_dim], values[..., self.head_dim:]), dim=2)
            scores = torch.cat((shifted_s[..., :self.head_dim], scores[..., self.head_dim:]), dim=2)
        elif self.ape is not None:
            scores = scores + self.ape
        if groups:
            latent = self.norm((values * scores.softmax(dim=2)).sum(dim=2).to(x.dtype))
        else:
            latent = x.new_empty(b, 0, self.head_dim)
        return latent, CompressorState(value[:, cutoff:], score[:, cutoff:], previous_value, previous_score)


def select_candidate_blocks(logits, compress_lens, topk_blocks, block_size):
    """V4.1 hierarchical indexer: score each block by max, pin newest block.

    Caller masks unreachable compressed positions to -inf *before* block
    selection; the returned mask can include future slots inside a selected
    block, so final selection must still apply individual visibility.
    """
    width = logits.shape[-1]
    if width == 0:
        return torch.zeros_like(logits, dtype=torch.bool)
    if block_size <= 0 or topk_blocks < 0:
        raise ValueError("Invalid candidate block configuration")
    padded = F.pad(logits, (0, (-width) % block_size), value=-torch.inf)
    scores = padded.reshape(*padded.shape[:-1], -1, block_size).amax(dim=-1)
    newest = (compress_lens - 1) // block_size
    block_ids = torch.arange(scores.shape[-1], device=logits.device)
    scores = scores.masked_fill(block_ids == newest, torch.inf)
    values, indices = scores.topk(min(topk_blocks, scores.shape[-1]), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, indices, values > -torch.inf)
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


def compressed_visibility(query_positions, ratio, compressed_length):
    """Compressed group j becomes visible at its final token (j+1)*R-1."""
    positions = torch.arange(compressed_length, device=query_positions.device)
    return positions < ((query_positions + 1) // ratio).unsqueeze(-1)


class CompressedIndexSelector(nn.Module):
    """V4/V4.1 shared compressed-key index scoring and candidate restriction.

    Keys are provided by the compressor/index-key owner (V4 separate
    compressor; V4.1 projection of the pre-RoPE main compressed latent).
    Quantized QK/Hadamard simulation and TP all-reduce are deliberately absent.
    Unlike DSA's fixed-width output, the native V4/V4.1 width is min(K,S).
    The V4.1 source replaces only physically unreachable IDs by -1 after
    Top-K; if a *non-production* tiny candidate block budget cannot fill K,
    a candidate-masked but reachable -inf slot may survive. Preserve that
    source behavior rather than silently enforcing stricter semantics.
    """
    def __init__(self, hidden, q_rank, index_heads, index_dim, *,
                 budget, position_order=False, device=None, dtype=None):
        super().__init__()
        self.heads, self.dim, self.budget, self.position_order = index_heads, index_dim, budget, position_order
        self.q_proj = nn.Linear(q_rank, index_heads * index_dim, bias=False, device=device, dtype=dtype)
        self.weights_proj = nn.Linear(hidden, index_heads, bias=False, device=device, dtype=dtype)

    def forward(self, x, q_resid, keys, cos, sin, visible, candidates=None):
        q = interleaved_rotary_tail(split_heads(self.q_proj(q_resid), self.heads, self.dim), cos, sin)
        weights = self.weights_proj(x) * self.heads ** -0.5
        scores = index_scores(q, keys, weights, self.dim ** -0.5)
        valid = visible if candidates is None else visible & candidates
        selected_scores = scores.masked_fill(~valid, -torch.inf)
        k = min(self.budget, selected_scores.shape[-1])
        indices = selected_scores.topk(k, dim=-1, sorted=not self.position_order).indices
        if self.position_order:
            indices = indices.sort(dim=-1).values
        indices = indices.masked_fill(~visible.gather(-1, indices), -1)
        return indices.to(torch.int32), scores


class SparseSharedKVCore(nn.Module):
    """Gather one shared K=V vector per selected slot; sink has no value.

    q [B,H,T,d], kv [B,S,d], indices [B,T,K]. A duplicate supplied index
    really contributes twice, as in the sparse kernel; -1 contributes zero.
    FP32 math models the unquantized equation, not kernel accumulation casts.
    """
    def __init__(self, heads, dim, *, device=None):
        super().__init__()
        self.scale = dim ** -0.5
        self.sink = nn.Parameter(torch.zeros(heads, dtype=torch.float32, device=device))

    def forward(self, q, kv, indices):
        valid = (indices >= 0) & (indices < kv.shape[1])
        # One dummy zero slot also makes zero-length compressed banks legal.
        safe = torch.cat((kv, kv.new_zeros(kv.shape[0], 1, kv.shape[-1])), dim=1)
        slots = indices.long().masked_fill(~valid, kv.shape[1])
        batch = torch.arange(q.shape[0], device=q.device)[:, None, None]
        selected = safe[batch, slots]
        logits = torch.einsum("bhtd,btkd->bhtk", q.float(), selected.float()) * self.scale
        logits = logits.masked_fill(~valid.unsqueeze(1), -torch.inf)
        sink = self.sink.reshape(1, -1, 1, 1).expand(q.shape[0], -1, q.shape[2], -1)
        probs = torch.cat((logits, sink), dim=-1).softmax(dim=-1)[..., :-1]
        context = torch.einsum("bhtk,btkd->bhtd", probs, selected.float())
        return context.to(q.dtype), probs


def window_compressed_bank(past_window, current_window, compressed, *, start_pos, window_size, compressed_indices):
    """Combine causal chronological window and global bank with aligned indices.

    The returned history retains the most recent W tokens. The working bank
    can contain more than W on multi-token prefill to serve each query's own
    window. Global indices are group-relative and become offset exactly once.
    No physical ring is exposed to consumers; window ownership stays local.
    """
    window = current_window if past_window is None else torch.cat((past_window, current_window), dim=1)
    t = current_window.shape[1]
    base = start_pos + t - window.shape[1]
    query = start_pos + torch.arange(t, device=window.device)
    window_slots = (query - window_size + 1).clamp_min(base).unsqueeze(-1) + torch.arange(
        min(window_size, window.shape[1]), device=window.device)
    window_slots = (window_slots - base).masked_fill(window_slots > query.unsqueeze(-1), -1)
    indices = window_slots.unsqueeze(0).expand(window.shape[0], -1, -1)
    if compressed is not None:
        shifted = torch.where(compressed_indices >= 0, compressed_indices + window.shape[1], -1)
        indices = torch.cat((indices, shifted), dim=-1)
        bank = torch.cat((window, compressed), dim=1)
    else:
        bank = window
    return bank, indices.to(torch.int32), window[:, -window_size:]


def rotate_compressed_latent(latent, group_cos, group_sin):
    """RoPE on completed groups, using group start (not end) positions."""
    return interleaved_rotary_tail(latent.unsqueeze(1), group_cos, group_sin).squeeze(1)


class IndexKeyProjection(nn.Module):
    """V4.1 index-key owner maps the *unrotated* main compressed latent.

    Consumers reuse these keys; unlike V4 CSA, this is not a second compressor.
    """
    def __init__(self, latent_dim, index_dim, *, eps=1e-6, device=None, dtype=None):
        super().__init__()
        self.wk = nn.Linear(latent_dim, index_dim, bias=False, device=device, dtype=dtype)
        self.norm = FullPrecisionRMSNorm(index_dim, eps, device=device, dtype=dtype)

    def forward(self, latent, group_cos, group_sin):
        return rotate_compressed_latent(self.norm(self.wk(latent)), group_cos, group_sin)


class GroupedOutput(nn.Module):
    """Block-diagonal grouped low-rank O projection (not a dense Wo_a)."""
    def __init__(self, hidden, heads, head_dim, groups, rank, *, device=None, dtype=None):
        super().__init__()
        if groups < 1 or heads % groups:
            raise ValueError("Heads must be divisible into output groups")
        self.groups, self.rank = groups, rank
        self.wo_a = nn.Parameter(torch.empty(groups, rank, heads*head_dim // groups,
                                             device=device, dtype=dtype))
        nn.init.xavier_uniform_(self.wo_a)
        self.wo_b = nn.Linear(groups * rank, hidden, bias=False, device=device, dtype=dtype)

    def low_rank(self, context):
        x = context.transpose(1, 2).reshape(context.shape[0], context.shape[2], self.groups, -1)
        return torch.einsum("btgd,grd->btgr", x, self.wo_a).flatten(2)

    def forward(self, context):
        return self.wo_b(self.low_rank(context))


class VHAHeadMix(nn.Module):
    """ERNIE HCA post-attention head mixing: O + V(U^T O)."""
    def __init__(self, heads, rank, *, device=None, dtype=None):
        super().__init__()
        self.U = nn.Parameter(torch.zeros(heads, rank, device=device, dtype=dtype))
        self.V = nn.Parameter(torch.zeros(heads, rank, device=device, dtype=dtype))

    def forward(self, context):
        z = torch.einsum("hr,bhtd->brtd", self.U, context)
        return context + torch.einsum("hr,brtd->bhtd", self.V, z)


class ErnieHCAOutput(nn.Module):
    """VHA + inverse RoPE + grouped low-rank output with query-residual gate.

    Single-rank unquantized equivalent of Ernie5_5HCAAttentionMixin's
    unfused VHA/gated output. The gate acts after Wo_a, not on attention logits.
    """
    def __init__(self, hidden, heads, head_dim, q_rank, groups, o_rank, vha_rank, *,
                 device=None, dtype=None):
        super().__init__()
        self.mix = VHAHeadMix(heads, vha_rank, device=device, dtype=dtype)
        self.grouped = GroupedOutput(hidden, heads, head_dim, groups, o_rank,
                                      device=device, dtype=dtype)
        self.o_gate = nn.Linear(q_rank, groups*o_rank, bias=False, device=device, dtype=dtype)

    def forward(self, context, query_resid, cos, sin):
        mixed = self.mix(context)
        mixed = interleaved_rotary_tail(mixed, cos, sin, inverse=True)
        low_rank = self.grouped.low_rank(mixed)
        return self.grouped.wo_b(low_rank * self.o_gate(query_resid).sigmoid())


class CompressedWindowAttention(nn.Module):
    """V4/V4.1 shared K=V, local window + external compressed bank.

    This layer owns local window state. Its caller explicitly writes/reads
    the compressed bank and group-relative selections. V4 normalizes projected
    Q per head (without learned gain); V4.1 omits that normalization. YaRN
    factors and selected group IDs are explicit inputs. Quantized QAT, TP and
    ring-buffer physical layout are not reproduced.
    """
    def __init__(self, hidden, heads, head_dim, q_rank, o_groups, o_rank, window_size, *,
                 normalize_q_heads=False, eps=1e-6, device=None, dtype=None):
        super().__init__()
        if window_size <= 0:
            raise ValueError("Window must be positive")
        self.heads, self.head_dim, self.window_size = heads, head_dim, window_size
        self.normalize_q_heads = normalize_q_heads
        factory = {"device": device, "dtype": dtype}
        self.wq_a = nn.Linear(hidden, q_rank, bias=False, **factory)
        self.q_norm = FullPrecisionRMSNorm(q_rank, eps, **factory)
        self.wq_b = nn.Linear(q_rank, heads * head_dim, bias=False, **factory)
        self.q_head_norm = FullPrecisionRMSNorm(head_dim, eps, with_scale=False, **factory)
        self.wkv = nn.Linear(hidden, head_dim, bias=False, **factory)
        self.kv_norm = FullPrecisionRMSNorm(head_dim, eps, **factory)
        self.core = SparseSharedKVCore(heads, head_dim, device=device)
        self.output = GroupedOutput(hidden, heads, head_dim, o_groups, o_rank, **factory)

    def query_residual(self, x):
        """Used by the side indexer; may run before attention."""
        return self.q_norm(self.wq_a(x))

    def forward(self, x, cos, sin, past_window=None, compressed=None, compressed_indices=None, start_pos=0,
                query_resid=None):
        # The compressor/indexer scheduler may hand us its already-computed
        # normalized Q residual; do not compute the shared prefix twice.
        qr = self.query_residual(x) if query_resid is None else query_resid
        q = split_heads(self.wq_b(qr), self.heads, self.head_dim)
        if self.normalize_q_heads:
            q = self.q_head_norm(q)
        q = interleaved_rotary_tail(q, cos, sin)
        kv = rotate_compressed_latent(self.kv_norm(self.wkv(x)), cos, sin)
        bank, indices, tail = window_compressed_bank(past_window, kv, compressed,
            start_pos=start_pos, window_size=self.window_size, compressed_indices=compressed_indices)
        context, weights = self.core(q, bank, indices)
        context = interleaved_rotary_tail(context, cos, sin, inverse=True)
        return self.output(context), weights, tail, indices


class CandidateBlockSelector(nn.Module):
    """Module boundary for V4.1's first-level block scoring."""
    def __init__(self, topk_blocks, block_size):
        super().__init__()
        self.topk_blocks, self.block_size = topk_blocks, block_size

    def forward(self, logits, compress_lens):
        return select_candidate_blocks(logits, compress_lens, self.topk_blocks, self.block_size)


def _example_rope(tokens, width=4):
    positions = torch.arange(tokens).float()
    angle = positions[:, None] * torch.linspace(.13, .43, width//2)
    angle = angle.repeat(1, 2)[None]
    return angle.cos(), angle.sin()


def example_dsa():
    module = DSAAttention(MLA(12, 4, 6, 5, 4, 4, 6, scale=8**-.5),
                          DSAIndexer(12, 6, 3, 8, 4, 4))
    return module, (torch.randn(1, 5, 12), *_example_rope(5), causal_visibility(1, 5, 0))


def example_dsa_reader():
    module = DSAAttention(MLA(12, 4, 6, 5, 4, 4, 6, scale=8**-.5))
    visible = causal_visibility(1, 5, 0)
    indices = select_topk(torch.randn(1, 5, 5), visible, 4)
    return module, (torch.randn(1, 5, 12), *_example_rope(5), visible, None, indices)


def example_hierarchy():
    logits = torch.randn(1, 4, 9)
    lengths = torch.tensor([1, 3, 5, 9]).reshape(1, 4, 1)
    logits = logits.masked_fill(torch.arange(9) >= lengths, -torch.inf)
    return CandidateBlockSelector(2, 3), (logits, lengths)


def example_window_compressed():
    module = CompressedWindowAttention(12, 4, 8, 6, 2, 5, 3, normalize_q_heads=True)
    compressed = torch.randn(1, 3, 8)
    visible = compressed_visibility(torch.arange(7), 2, 3)
    indices = torch.arange(3).expand(1, 7, 3).masked_fill(~visible, -1)
    return module, (torch.randn(1, 7, 12), *_example_rope(7), None, compressed, indices, 0)


def example_sparse_shared_kv():
    module = SparseSharedKVCore(4, 8)
    return module, (torch.randn(1, 4, 3, 8), torch.randn(1, 5, 8),
                    torch.tensor([[[0, 1, -1], [0, 2, 3], [2, 3, 4]]], dtype=torch.int32))
