"""Qwen source-bound hybrid text decoders: shared attention, GDN and FFN.

Text-only positions use the same coordinate for all mRoPE axes, so the
recomposition is exactly the one-dimensional partial-RoPE case. No image/
video embedding, packed padding, router loss, MTP or optimized kernels.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .attention_variants import GQAVariant, FullPrecisionRMSNorm
from .decoder import DecoderLayer, DecoderStack, DecoderLM, SwiGLU
from .model_zoo import KVLayout
from .primitives import RotaryEmbedding, causal_mask
from .recurrent import build_gdn
from .routing import build_routed_ffn
from .state import StateSlot, ExecutionStep, ExecutionPlan

HYBRID_MODELS = ("qwen3_5_397b", "qwen3_6_35b", "qwen3_8_27b")


class GDNDecoderMixer(nn.Module):
    """Adapt explicit recurrent/conv state to the composable DecoderLayer.

    Dense causal mask is for attention layers; GDN is intrinsically causal.
    This composition only permits contiguous, unpadded textual inputs.
    """

    def __init__(self, gdn):
        super().__init__()
        self.gdn = gdn

    def forward(self, x, cos, sin, attention_mask, past_key=None, past_value=None):
        y, conv, state = self.gdn(x, past_key, past_value)
        return y, None, conv, state


@dataclass(frozen=True)
class RecurrentLayout:
    name: str
    channels: int
    kernel: int
    value_heads: int
    key_dim: int
    value_dim: int

    def shapes(self, batch, _length):
        return ((batch, self.channels, self.kernel),
                (batch, self.value_heads, self.key_dim, self.value_dim))


class HybridDecoderLM(DecoderLM):
    """Heterogeneous pair per layer: (K,V) or (conv_history, recurrence)."""

    def __init__(self, *, layouts, **modules):
        super().__init__(**modules)
        self.layouts = tuple(layouts)

    def execution_plan_for(self, phase="decode", dtype=None):
        dtype = dtype or str(self.embedding.weight.dtype).removeprefix("torch.")
        steps, slots = [], []
        for layout in self.layouts:
            name = layout.name
            if phase == "train":
                steps.append(ExecutionStep(name, name, name)); continue
            if isinstance(layout, KVLayout):
                names = (f"{name}.key", f"{name}.value")
                shapes = (("B", layout.heads, "S", layout.widths[0]),
                          ("B", layout.heads, "S", layout.widths[1]))
                dtypes = (dtype, dtype)
            else:
                names = (f"{name}.conv_history", f"{name}.recurrence")
                shapes = layout.shapes("B", 0)
                dtypes = (dtype, "float32")
            slots.extend(StateSlot(slot, name, shape, dt, external=phase == "decode")
                         for slot, shape, dt in zip(names, shapes, dtypes))
            steps.append(ExecutionStep(name, name, name, names if phase == "decode" else (), names))
        return ExecutionPlan(phase, tuple(steps), tuple(slots))

    @property
    def execution_plan(self):
        return self.execution_plan_for()

    def forward_tokens(self, input_ids, caches=None):
        batch, tokens = input_ids.shape
        if caches is None:
            caches = tuple((None, None) for _ in self.layouts)
            past = 0
        else:
            if len(caches) != len(self.layouts):
                raise ValueError("Each parameter layer needs one state pair")
            lengths = {k.shape[2] for layout, (k, v) in zip(self.layouts, caches)
                       if isinstance(layout, KVLayout)}
            if len(lengths) != 1:
                raise ValueError("Full attention states must cover same prefix")
            past = next(iter(lengths))
            dtype = self.embedding.weight.dtype
            for layout, pair in zip(self.layouts, caches):
                if tuple(tuple(t.shape) for t in pair) != layout.shapes(batch, past):
                    raise ValueError(f"State shape mismatch: {layout.name}")
                expected = (dtype, dtype) if isinstance(layout, KVLayout) else (dtype, torch.float32)
                if tuple(t.dtype for t in pair) != expected or any(t.device != input_ids.device for t in pair):
                    raise ValueError(f"State dtype/device mismatch: {layout.name}")
        positions = torch.arange(past, past + tokens, device=input_ids.device).unsqueeze(0)
        mask = causal_mask(input_ids, past, self.embedding.weight.dtype)
        return self(input_ids, positions, mask, caches)


def build_hybrid_decoder(config, *, device=None, dtype=None):
    """Compose exact Qwen3.5/3.6 MoE or Qwen3.8-27B dense text config."""
    config = config.get("text_config", config)
    kind = config["model_type"]
    if kind not in ("qwen3_5_moe_text", "qwen3_5_text") or config["hidden_act"] != "silu":
        raise ValueError("Unreviewed hybrid configuration")
    schedule = config["layer_types"]
    if (len(schedule) != config["num_hidden_layers"] or not set(schedule) <= {"linear_attention", "full_attention"}
            or "full_attention" not in schedule):
        raise ValueError("Invalid hybrid execution schedule")
    if not config["attn_output_gate"] or config["rope_parameters"]["rope_type"] != "default":
        raise ValueError("Only default text rotary factors and gated full attention reviewed")
    rope_cfg = config["rope_parameters"]
    hidden, eps, dim = config["hidden_size"], config["rms_norm_eps"], config["head_dim"]
    heads, kv_heads = config["num_attention_heads"], config["num_key_value_heads"]
    factory = {"device": device, "dtype": dtype}
    norm = lambda: FullPrecisionRMSNorm(hidden, eps, offset=True, **factory)
    layers, layouts = [], []
    for i, mixer_type in enumerate(schedule):
        name = f"layer.{i}"
        if mixer_type == "full_attention":
            mixer = GQAVariant(hidden, heads, kv_heads, dim, bias=config["attention_bias"],
                               qk_norm_eps=eps, norm_style="offset", output_gate=True,
                               dropout=config["attention_dropout"], **factory)
            layout = KVLayout(name, "kv", kv_heads, (dim, dim))
        else:
            gdn = build_gdn(config, **factory)
            mixer = GDNDecoderMixer(gdn)
            layout = RecurrentLayout(name, 2 * gdn.q_width + gdn.v_width,
                                     config["linear_conv_kernel_dim"], gdn.heads_v, gdn.key_dim, gdn.value_dim)
        ffn = (build_routed_ffn(config, **factory) if kind == "qwen3_5_moe_text"
               else SwiGLU(hidden, config["intermediate_size"], **factory))
        layers.append(DecoderLayer(attention=mixer, ffn=ffn, attention_norm=norm(), ffn_norm=norm()))
        layouts.append(layout)
    vocab = config["vocab_size"]
    embedding = nn.Embedding(vocab, hidden, padding_idx=config.get("pad_token_id"), **factory)
    head = nn.Linear(hidden, vocab, bias=False, **factory)
    if config.get("tie_word_embeddings", False):
        head.weight = embedding.weight
    rope_dim = int(dim * rope_cfg["partial_rotary_factor"])
    return HybridDecoderLM(embedding=embedding, stack=DecoderStack(layers), final_norm=norm(), lm_head=head,
                           rope=RotaryEmbedding(rope_dim, rope_cfg["rope_theta"], device=device), layouts=layouts)


def _example(name):
    from .hybrid_validation import reduced_config
    from .validation import read_model
    _, raw, _ = read_model(name)
    config = reduced_config(raw)
    model = build_hybrid_decoder(config).eval()
    ids = torch.randint(config["vocab_size"], (2, 3))
    position_ids = torch.arange(1, 4)[None]
    mask = causal_mask(ids, 1, model.embedding.weight.dtype)
    caches = tuple(tuple(torch.zeros(shape) for shape in layout.shapes(2, 1)) for layout in model.layouts)
    return model, (ids, position_ids, mask, caches)


def example_qwen35_397b():
    return _example("qwen3_5_397b")


def example_qwen36_35b():
    return _example("qwen3_6_35b")


def example_qwen38_27b():
    return _example("qwen3_8_27b")
