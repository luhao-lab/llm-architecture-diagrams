"""Source-bound full text decoders assembled from shared reference mechanisms.

The returned state is logical (no paging, quantization, eviction, or TP).
Training loss, MTP heads and router auxiliary loss are outside token-to-logits.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn

from .attention import GQA
from .decoder import DecoderLayer, DecoderStack, DecoderLM, SwiGLU
from .mla import build_mla
from .moe import build_moe
from .primitives import RMSNorm, RotaryEmbedding, causal_mask, inverse_frequencies
from .state import StateSlot, ExecutionStep, ExecutionPlan


SOURCE_MODELS = ("qwen3_30b_a3b", "qwen3_235b_a22b", "deepseek_v3_1",
                 "glm_4_5", "glm_4_5_air", "glm_4_7")


@dataclass(frozen=True)
class KVLayout:
    """Runtime layout helper for validating a two-tensor KV pair."""
    name: str
    kind: str
    heads: int
    widths: tuple[int, int]

    def shapes(self, batch, length):
        return tuple((batch, self.heads, length, width) for width in self.widths)

    def elements_per_token(self):
        return self.heads * sum(self.widths)


def yarn_frequencies(dim, theta, parameters, *, device=None):
    """YaRN frequency ramp and RoPE multiplier, separate from QK score scale."""
    factor, original = parameters["factor"], parameters["original_max_position_embeddings"]
    if theta <= 1 or factor <= 0 or dim <= 0 or dim % 2 or original <= 0:
        raise ValueError("Invalid YaRN dimension or scaling")

    def correction(rotations):
        return dim * math.log(original / (2 * math.pi * rotations)) / (2 * math.log(theta))

    low = correction(parameters.get("beta_fast") or 32)
    high = correction(parameters.get("beta_slow") or 1)
    if parameters.get("truncate", True):
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0), min(high, dim - 1)
    if low == high:
        high += .001
    ramp = ((torch.arange(dim // 2, device=device, dtype=torch.float32) - low) / (high - low)).clamp(0, 1)
    base = inverse_frequencies(dim, theta, device=device)
    inv = base / factor * ramp + base * (1 - ramp)

    def mscale(m=1.0):
        return 1.0 if factor <= 1.0 else 0.1 * m * math.log(factor) + 1.0

    scale = parameters.get("attention_factor")
    if scale is None:
        m, all_m = parameters.get("mscale"), parameters.get("mscale_all_dim")
        scale = mscale(m) / mscale(all_m) if m and all_m else mscale()
    return inv, scale


class YarnRotaryEmbedding(nn.Module):
    """YaRN positional factor generator for compressed MLA's rotary subspace."""

    def __init__(self, dim, theta, parameters, *, device=None):
        super().__init__()
        freq, self.scale = yarn_frequencies(dim, theta, parameters, device=device)
        self.register_buffer("inv_freq", freq, persistent=False)

    def forward(self, x, position_ids):
        phase = position_ids[..., None].float() * self.inv_freq.float()
        phase = torch.cat((phase, phase), dim=-1)
        return (phase.cos() * self.scale).to(x.dtype), (phase.sin() * self.scale).to(x.dtype)


class SourceDecoderLM(DecoderLM):
    """A stack with explicit state shape/ownership and an all-logits path."""

    def __init__(self, *, owners, **modules):
        super().__init__(**modules)
        self.state_owners = tuple(owners)

    def execution_plan_for(self, phase="decode", dtype=None):
        """Unified ownership plan. Training does not allocate persistent KV."""
        dtype = dtype or str(self.embedding.weight.dtype).removeprefix("torch.")
        slots, steps = [], []
        for owner in self.state_owners:
            name = owner.name
            if phase == "train":
                steps.append(ExecutionStep(name, name, name))
                continue
            fields = ("key", "value") if owner.kind == "kv" else ("latent", "rotary")
            names = tuple(f"{name}.{field}" for field in fields)
            slots.extend(StateSlot(slot, name, ("B", owner.heads, "S", width), dtype,
                                   external=phase == "decode") for slot, width in zip(names, owner.widths))
            steps.append(ExecutionStep(name, name, name, names if phase == "decode" else (), names))
        return ExecutionPlan(phase, tuple(steps), tuple(slots))

    @property
    def execution_plan(self):
        return self.execution_plan_for()

    def forward_tokens(self, input_ids, caches=None):
        batch, tokens = input_ids.shape
        if caches is None:
            caches = tuple((None, None) for _ in self.state_owners)
            past = 0
        else:
            if len(caches) != len(self.state_owners):
                raise ValueError("Incorrect number of state slots")
            lengths = {pair[0].shape[2] for pair in caches}
            if len(lengths) != 1:
                raise ValueError("All persistent state slots must cover the same prefix")
            past = next(iter(lengths))
            for owner, pair in zip(self.state_owners, caches):
                if tuple(tuple(t.shape) for t in pair) != owner.shapes(batch, past):
                    raise ValueError(f"State shape mismatch for {owner.name}")
                if any(t.device != input_ids.device or t.dtype != self.embedding.weight.dtype for t in pair):
                    raise ValueError(f"State dtype/device mismatch for {owner.name}")
        positions = torch.arange(past, past + tokens, device=input_ids.device).unsqueeze(0)
        mask = causal_mask(input_ids, past, self.embedding.weight.dtype)
        return self(input_ids, positions, mask, caches)


def is_moe_layer(config, layer_idx):
    """The upstream layer constructor's dense-vs-routed schedule."""
    if config["model_type"] == "qwen3_moe":
        return (layer_idx not in config.get("mlp_only_layers", ())
                and config["num_experts"] > 0
                and (layer_idx + 1) % config["decoder_sparse_step"] == 0)
    return layer_idx >= config["first_k_dense_replace"]


def build_source_decoder(config, *, device=None, dtype=None, mla_mode="expanded"):
    """Compose exact reviewed Qwen3 MoE, GLM4 MoE, or DeepSeek V3.1 text backbones.

    Do not use for sparse-attention V3.2/GLM5; those are different mechanisms.
    DeepSeek requires the complete YaRN-bearing config, not the diagram-only V3 summary.
    """
    kind = config["model_type"]
    if kind not in ("qwen3_moe", "deepseek_v3", "glm4_moe"):
        raise ValueError(f"Unreviewed text model: {kind}")
    if config["hidden_act"] != "silu" or config.get("sliding_window") is not None:
        raise ValueError("This builder covers full causal attention with SwiGLU")
    hidden, depth = config["hidden_size"], config["num_hidden_layers"]
    if depth < 1:
        raise ValueError("One or more layers required")
    vocab, eps = config["vocab_size"], config["rms_norm_eps"]
    heads, kv_heads = config["num_attention_heads"], config["num_key_value_heads"]
    factory = {"device": device, "dtype": dtype}
    if kind == "deepseek_v3":
        rope_parameters = config.get("rope_scaling") or {}
        if rope_parameters.get("rope_type", rope_parameters.get("type")) != "yarn":
            raise ValueError("Only reviewed DeepSeek V3.1 YaRN config supported")
        if heads != kv_heads:
            raise ValueError("Reviewed MLA requires one expanded KV per Q head")
        rope = YarnRotaryEmbedding(config["qk_rope_head_dim"], config["rope_theta"], rope_parameters, device=device)
        state_kind, state_heads = "compressed_mla", 1
        state_widths = (config["kv_lora_rank"], config["qk_rope_head_dim"])
        attention = lambda: build_mla(config, mode=mla_mode, **factory)
    else:
        if config.get("rope_scaling") is not None:
            raise ValueError("Only default RoPE in reviewed configurations")
        dim = config.get("head_dim", hidden // heads)
        state_kind, state_heads, state_widths = "kv", kv_heads, (dim, dim)
        rope_dim = dim
        if kind == "glm4_moe":
            from .attention_variants import GQAVariant
            rope_dim = int(dim * config["partial_rotary_factor"])
            attention = lambda: GQAVariant(
                hidden, heads, kv_heads, dim, bias=config["attention_bias"], output_bias=False,
                qk_norm_eps=eps if config["use_qk_norm"] else None,
                dropout=config["attention_dropout"], **factory)
        else:
            attention = lambda: GQA(
                hidden, heads, kv_heads, dim, bias=config["attention_bias"],
                qk_norm_eps=eps, dropout=config["attention_dropout"], **factory)
        rope = RotaryEmbedding(rope_dim, config["rope_theta"], device=device)

    layers = []
    for i in range(depth):
        ffn = (build_moe(config, **factory) if is_moe_layer(config, i)
               else SwiGLU(hidden, config["intermediate_size"], **factory))
        layers.append(DecoderLayer(attention=attention(), ffn=ffn, attention_norm=RMSNorm(hidden, eps, **factory),
                                   ffn_norm=RMSNorm(hidden, eps, **factory)))
    embedding = nn.Embedding(vocab, hidden, padding_idx=config.get("pad_token_id"), **factory)
    lm_head = nn.Linear(hidden, vocab, bias=False, **factory)
    if config["tie_word_embeddings"]:
        lm_head.weight = embedding.weight
    return SourceDecoderLM(embedding=embedding, rope=rope, stack=DecoderStack(layers),
                           final_norm=RMSNorm(hidden, eps, **factory), lm_head=lm_head,
                           owners=[KVLayout(f"layer.{i}", state_kind, state_heads, state_widths)
                                   for i in range(depth)])


def _example(name):
    """Reduced execution fixture for the compiler, not pretrained weights."""
    from .model_validation import reduced_config
    from .validation import read_model
    _, raw, _ = read_model(name)
    config = reduced_config(raw)
    model = build_source_decoder(config).eval()
    ids = torch.randint(config["vocab_size"], (2, 3))
    position_ids = torch.arange(1, 4)[None]
    mask = causal_mask(ids, 1, model.embedding.weight.dtype)
    caches = tuple(tuple(torch.zeros(shape) for shape in spec.shapes(2, 1))
                   for spec in model.state_owners)
    return model, (ids, position_ids, mask, caches)


def example_qwen3_30b():
    return _example("qwen3_30b_a3b")


def example_qwen3_235b():
    return _example("qwen3_235b_a22b")


def example_deepseek_v31():
    return _example("deepseek_v3_1")


def example_glm45():
    return _example("glm_4_5")


def example_glm45_air():
    return _example("glm_4_5_air")


def example_glm47():
    return _example("glm_4_7")
