"""Full-attention text backbones composed from shared reference mechanisms.

This is a deliberately small family registry, not a model-type guessing
function. A new source/configuration binding must be explicitly reviewed.
The output is all logits plus a logical per-layer KV cache; auxiliary router
losses, remote-code wrappers, padding policies and serving kernels are outside
this reference. All modules can be constructed on the meta device.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .attention import GQA
from .decoder import DecoderLayer, DecoderLM, DecoderStack, SwiGLU, build_dense_decoder
from .primitives import RMSNorm, RotaryEmbedding
from .routing import build_routed_ffn
from .state import decoder_kv_plan


MODEL_IDS = (
    "minicpm5_2b", "mistral_7b_v03", "mixtral_8x7b", "mixtral_8x22b",
    "seed_oss_36b", "granite_4_1_30b",
)


class OutputDropoutGQA(GQA):
    """GQA with independent output-projection bias and residual-branch dropout."""

    def __init__(self, hidden, heads, kv_heads, head_dim, *, bias, output_bias,
                 output_dropout, device=None, dtype=None, **kwargs):
        super().__init__(hidden, heads, kv_heads, head_dim, bias=bias,
                         device=device, dtype=dtype, **kwargs)
        if bool(output_bias) != bool(bias):
            self.o_proj = nn.Linear(heads * head_dim, hidden, bias=output_bias,
                                    device=device, dtype=dtype)
        self.output_dropout = output_dropout

    def forward(self, x, cos, sin, attention_mask, past_key=None, past_value=None):
        y, weights, key, value = super().forward(x, cos, sin, attention_mask, past_key, past_value)
        return F.dropout(y, p=self.output_dropout, training=self.training), weights, key, value


class OutputDropoutSwiGLU(SwiGLU):
    """Dropout after (not inside) the dense branch projection."""

    def __init__(self, hidden, width, *, output_dropout, **kwargs):
        super().__init__(hidden, width, **kwargs)
        self.output_dropout = output_dropout

    def forward(self, x):
        return F.dropout(super().forward(x), p=self.output_dropout, training=self.training)


class ScaledResidualDecoderLayer(DecoderLayer):
    """The Granite residual differs only by branch scaling, not topology."""

    def __init__(self, *, residual_multiplier, **kwargs):
        super().__init__(**kwargs)
        self.residual_multiplier = residual_multiplier

    def forward(self, x, cos, sin, attention_mask, past_key, past_value):
        a, _, key, value = self.attention(self.attention_norm(x), cos, sin,
                                           attention_mask, past_key, past_value)
        x = x + a * self.residual_multiplier
        x = x + self.ffn(self.ffn_norm(x)) * self.residual_multiplier
        return x, key, value


class ScaledEmbedding(nn.Embedding):
    def __init__(self, *args, multiplier, **kwargs):
        super().__init__(*args, **kwargs)
        self.multiplier = multiplier

    def forward(self, ids):
        return super().forward(ids) * self.multiplier


class ScaledLMHead(nn.Linear):
    def __init__(self, *args, divisor, **kwargs):
        super().__init__(*args, **kwargs)
        self.divisor = divisor

    def forward(self, hidden):
        return super().forward(hidden) / self.divisor


def normalized_config(config):
    """Expand only defaults covered by the pinned forward/config families."""
    config = dict(config)
    kind = config["model_type"]
    if kind not in {"llama", "qwen3", "mistral", "mixtral", "seed_oss", "granite"}:
        raise ValueError(f"Unreviewed full-attention family: {kind}")
    config["head_dim"] = config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]
    if kind in {"llama", "mistral", "mixtral"}:
        config.setdefault("attention_bias", False)
        config.setdefault("attention_dropout", 0.0)
    if kind in {"llama", "mistral", "mixtral"}:
        config.setdefault("mlp_bias", False)
    if kind in {"mistral", "mixtral"} and config.get("attention_bias"):
        raise ValueError("Pinned Mistral/Mixtral projections have no bias")
    if kind in {"mistral", "mixtral"} and config.get("mlp_bias"):
        raise ValueError("Pinned Mistral/Mixtral FFNs have no bias")
    if config.get("sliding_window") is not None and kind in {"mistral", "mixtral"}:
        raise ValueError("Only the reviewed full-attention Mistral/Mixtral configurations are supported")
    if config.get("hidden_act") != "silu" or config.get("use_sliding_window"):
        raise ValueError("Unsupported FFN/attention configuration")
    if any(layer != "full_attention" for layer in (config.get("layer_types") or ())):
        raise ValueError("This builder is for full-attention stacks")
    scaling = config.get("rope_scaling")
    if scaling and scaling.get("rope_type") == "default":
        config["rope_scaling"] = None
    return config


def build_full_attention_model(config, *, device=None, dtype=None):
    config = normalized_config(config)
    kind = config["model_type"]
    if kind in {"llama", "qwen3"}:
        return build_dense_decoder(config, device=device, dtype=dtype)
    hidden, heads, kv, dim = (config[k] for k in
                              ("hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim"))
    width, vocab, depth = (config[k] for k in ("intermediate_size", "vocab_size", "num_hidden_layers"))
    if min(hidden, heads, kv, dim, width, vocab, depth) <= 0:
        raise ValueError("Invalid nonpositive configuration dimensions")
    eps = config["rms_norm_eps"]
    factory = {"device": device, "dtype": dtype}

    def layer():
        attention_args = dict(bias=config["attention_bias"],
                              dropout=config["attention_dropout"], **factory)
        if kind == "seed_oss":
            attention = OutputDropoutGQA(hidden, heads, kv, dim,
                                         output_bias=config["attention_out_bias"],
                                         output_dropout=config["residual_dropout"], **attention_args)
            ffn = OutputDropoutSwiGLU(hidden, width, bias=config["mlp_bias"],
                                       output_dropout=config["residual_dropout"], **factory)
        else:
            attention = GQA(hidden, heads, kv, dim, **attention_args)
            ffn = (build_routed_ffn(config, **factory) if kind == "mixtral" else
                   SwiGLU(hidden, width, bias=config["mlp_bias"], **factory))
        args = dict(attention=attention, ffn=ffn, attention_norm=RMSNorm(hidden, eps, **factory),
                    ffn_norm=RMSNorm(hidden, eps, **factory))
        if kind == "granite":
            attention.core.scale = config["attention_multiplier"]
            return ScaledResidualDecoderLayer(residual_multiplier=config["residual_multiplier"], **args)
        return DecoderLayer(**args)

    padding = config.get("pad_token_id")
    if kind == "granite":
        embedding = ScaledEmbedding(vocab, hidden, padding_idx=padding,
                                     multiplier=config["embedding_multiplier"], **factory)
        head = ScaledLMHead(hidden, vocab, bias=False, divisor=config["logits_scaling"], **factory)
    else:
        embedding = nn.Embedding(vocab, hidden, padding_idx=padding, **factory)
        head = nn.Linear(hidden, vocab, bias=False, **factory)
    if config["tie_word_embeddings"]:
        head.weight = embedding.weight
    return DecoderLM(embedding=embedding,
                     rope=RotaryEmbedding(dim, config["rope_theta"], scaling=config.get("rope_scaling"), device=device),
                     stack=DecoderStack([layer() for _ in range(depth)]),
                     final_norm=RMSNorm(hidden, eps, **factory), lm_head=head)


def execution_plan(config, *, phase="decode", dtype="bfloat16"):
    config = normalized_config(config)
    return decoder_kv_plan(config["num_hidden_layers"], config["num_key_value_heads"],
                           config["head_dim"], phase=phase, dtype=dtype)


def _example(model_id):
    from .family_validation import reduced
    from .validation import read_model, mask_for
    _, raw, _ = read_model(model_id)
    config = reduced(normalized_config(raw))
    model = build_full_attention_model(config)
    batch, tokens, past = 1, 2, 3
    ids = torch.randint(config["vocab_size"], (batch, tokens))
    positions = torch.arange(past, past + tokens).unsqueeze(0)
    shape = (batch, config["num_key_value_heads"], past, config["head_dim"])
    state = tuple((torch.rand(shape), torch.rand(shape)) for _ in model.stack.layers)
    return model, (ids, positions, mask_for(batch, tokens, past), state)


def minicpm5_example():
    return _example("minicpm5_2b")


def mistral_example():
    return _example("mistral_7b_v03")


def mixtral_7b_example():
    return _example("mixtral_8x7b")


def mixtral_22b_example():
    return _example("mixtral_8x22b")


def seed_oss_example():
    return _example("seed_oss_36b")


def granite_example():
    return _example("granite_4_1_30b")
