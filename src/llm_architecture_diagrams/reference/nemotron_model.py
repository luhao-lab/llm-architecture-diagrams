"""Full Nemotron-H text backbone using the standard NoPE GQA, Mamba2 and FFNs.

Unlike a conventional DecoderLayer, each independent Nemotron-H parameter
layer is exactly ONE pre-norm residual branch (SSM, attention, MoE or MLP).
The pinned attention Forward explicitly does not invoke a rotary transform,
even if legacy configuration includes a rope_theta field.
"""
from __future__ import annotations

import torch
from torch import nn

from .attention import GQA, split_heads, append_cache, merge_heads
from .attention_variants import FullPrecisionRMSNorm
from .primitives import causal_mask
from .recurrent import build_mamba2
from .routing import build_routed_ffn
from .ffn import build_dense_ffn
from .state import ExecutionPlan, ExecutionStep, StateSlot


ALIASES = {"mamba": "linear_attention", "linear_attention": "linear_attention",
           "attention": "full_attention", "full_attention": "full_attention", "moe": "moe", "mlp": "mlp"}
PATTERN = {"M": "linear_attention", "*": "full_attention", "E": "moe", "-": "mlp"}
STATEFUL = {"linear_attention", "full_attention"}


def normalized_config(config):
    cfg = dict(config.get("llm_config", config.get("text_config", config)))
    if cfg.get("model_type") != "nemotron_h":
        raise ValueError("Only the pinned Nemotron-H text backbone is reviewed")
    # The pinned source explicitly treats num_hidden_layers as deprecated: the
    # source-defined layer list is authoritative, even when the old depth differs.
    raw_types = cfg.get("layer_types") or cfg.get("layers_block_type")
    if raw_types is None:
        raw_types = [PATTERN[letter] for letter in cfg["hybrid_override_pattern"]]
    if not raw_types:
        raise ValueError("At least one source-defined layer invocation required")
    kinds = [ALIASES[kind] for kind in raw_types]
    if cfg.get("layer_types") and cfg.get("layers_block_type") and [ALIASES[k] for k in cfg["layers_block_type"]] != kinds:
        raise ValueError("Conflicting explicit Nemotron layer schedules")
    cfg.update(layers_block_type=kinds, layer_types=kinds, num_hidden_layers=len(kinds))
    cfg.setdefault("num_local_experts", cfg.get("n_routed_experts"))
    cfg.setdefault("attention_dropout", 0.)
    cfg.setdefault("use_bias", False)
    # This text reference matches the source's plain full-causal NoPE path.
    if cfg.get("sliding_window") is not None or cfg.get("tie_word_embeddings", False):
        raise ValueError("Only untied embeddings and full causal attention have been validated")
    if cfg.get("mlp_hidden_act") != "relu2" or cfg.get("mamba_hidden_act") != "silu":
        raise ValueError("Unsupported Nemotron-H activation variant")
    return cfg


class NoPEGQA(GQA):
    """QKV projections and shared dense attention, without position rotation."""

    def forward(self, x, attention_mask, past_key=None, past_value=None):
        q = split_heads(self.q_proj(x), self.heads, self.head_dim)
        k = append_cache(past_key, split_heads(self.k_proj(x), self.kv_heads, self.head_dim))
        v = append_cache(past_value, split_heads(self.v_proj(x), self.kv_heads, self.head_dim))
        context, weights = self.core(q, k, v, attention_mask)
        return self.o_proj(merge_heads(context)), weights, k, v


class NemotronBlock(nn.Module):
    """Single source-defined residual branch, not an attention-plus-FFN pair."""

    def __init__(self, mixer, norm, kind):
        super().__init__()
        self.mixer, self.norm, self.kind = mixer, norm, kind

    def forward(self, x, attention_mask, recurrent_mask, state=None):
        branch = self.norm(x.to(dtype=self.norm.weight.dtype))
        if self.kind in STATEFUL and state is None:
            state = (None, None)
        if self.kind == "linear_attention":
            branch, conv, recurrent = self.mixer(branch, *state, padding_mask=recurrent_mask)
            state = (conv, recurrent)
        elif self.kind == "full_attention":
            branch, _, k, v = self.mixer(branch, attention_mask, *state)
            state = (k, v)
        else:
            branch = self.mixer(branch)
        return x + branch, state


class NemotronStack(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.state_indices = tuple(i for i, layer in enumerate(self.layers) if layer.kind in STATEFUL)

    def forward(self, x, attention_mask, recurrent_mask, state):
        if len(state) != len(self.state_indices):
            raise ValueError("One explicit state pair per independently stateful layer required")
        updated, i = [], 0
        for layer in self.layers:
            if layer.kind in STATEFUL:
                x, pair = layer(x, attention_mask, recurrent_mask, state[i])
                i += 1
                updated.append(pair)
            else:
                x, _ = layer(x, attention_mask, recurrent_mask)
        return x, tuple(updated)


class NemotronModel(nn.Module):
    def __init__(self, embedding, stack, norm, lm_head, config):
        super().__init__()
        self.embedding, self.stack, self.norm, self.lm_head = embedding, stack, norm, lm_head
        self.config = config

    def forward(self, input_ids, attention_mask, recurrent_mask, state):
        hidden = self.embedding(input_ids)
        hidden, state = self.stack(hidden, attention_mask, recurrent_mask, state)
        return self.lm_head(self.norm(hidden)).float(), state

    def forward_tokens(self, input_ids, state=None):
        """Contiguous unpadded token input; convert to a full causal mask."""
        if input_ids.ndim != 2:
            raise ValueError("Token ids must have shape [B,T]")
        if state is None:
            state = tuple((None, None) for _ in self.stack.state_indices)
            past = 0
        else:
            past = self.validate_state(input_ids, state)
        return self(input_ids, causal_mask(input_ids, past, self.embedding.weight.dtype), None, state)

    def validate_state(self, input_ids, state):
        if len(state) != len(self.stack.state_indices):
            raise ValueError("State tuple does not match source execution schedule")
        b, dtype = input_ids.shape[0], self.embedding.weight.dtype
        previous_lengths, presence = set(), set()
        for i, pair in zip(self.stack.state_indices, state):
            if len(pair) != 2 or (pair[0] is None) != (pair[1] is None):
                raise ValueError(f"Layer {i} state must be a complete pair")
            first, second = pair
            presence.add(first is not None)
            if first is None:
                continue
            if first.device != input_ids.device or second.device != input_ids.device or first.dtype != dtype:
                raise ValueError(f"Layer {i} cache device/dtype mismatch")
            layer = self.stack.layers[i]
            mixer = layer.mixer
            if layer.kind == "full_attention":
                if first.ndim != 4 or first.shape != second.shape or second.dtype != dtype:
                    raise ValueError(f"Layer {i} KV pair must share shape and dtype")
                if first.shape[:2] != (b, mixer.kv_heads) or first.shape[-1] != mixer.head_dim:
                    raise ValueError(f"Layer {i} KV shape mismatch")
                previous_lengths.add(first.shape[2])
            elif (first.shape != (b, mixer.conv_dim, mixer.conv1d.state_width)
                  or second.shape != (b, mixer.heads, mixer.head_dim, mixer.state_dim)
                  or second.dtype != torch.float32):
                raise ValueError(f"Layer {i} recurrent state dimensions/dtype mismatch")
        if len(presence) > 1 or len(previous_lengths) > 1:
            raise ValueError("State owners must agree on existence and accumulated KV length")
        return next(iter(previous_lengths), 0)

    def execution_plan_for(self, phase="decode", dtype=None):
        dtype = dtype or str(self.embedding.weight.dtype).removeprefix("torch.")
        return nemotron_execution_plan(self.config, phase=phase, dtype=dtype)

    @property
    def execution_plan(self):
        return self.execution_plan_for()


def build_nemotron_model(config, *, device=None, dtype=None):
    cfg = normalized_config(config)
    hidden, vocab, eps = cfg["hidden_size"], cfg["vocab_size"], cfg["layer_norm_epsilon"]
    factory = {"device": device, "dtype": dtype}

    def block(kind):
        if kind == "linear_attention":
            mixer = build_mamba2(cfg, **factory)
        elif kind == "full_attention":
            mixer = NoPEGQA(hidden, cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"],
                            bias=False, dropout=cfg["attention_dropout"], **factory)
        elif kind == "moe":
            mixer = build_routed_ffn(cfg, **factory)
        else:
            mixer = build_dense_ffn(cfg, **factory)
        return NemotronBlock(mixer, FullPrecisionRMSNorm(hidden, eps, **factory), kind)

    # Source embeddings do not set padding_idx; the contiguous convenience path
    # leaves every actual input id trainable (including an id labeled pad).
    return NemotronModel(nn.Embedding(vocab, hidden, **factory),
                         NemotronStack([block(kind) for kind in cfg["layer_types"]]),
                         FullPrecisionRMSNorm(hidden, eps, **factory),
                         nn.Linear(hidden, vocab, bias=False, **factory), cfg)


def nemotron_execution_plan(config, *, phase="decode", dtype="bfloat16"):
    cfg = normalized_config(config)
    steps, slots = [], []
    for i, kind in enumerate(cfg["layer_types"]):
        actor = f"layer_{i}"
        owned = []
        if phase != "train" and kind in STATEFUL:
            if kind == "full_attention":
                shape = ("B", cfg["num_key_value_heads"], "S", cfg["head_dim"])
                owned = [StateSlot(f"{actor}.{part}", actor, shape, dtype, external=phase == "decode") for part in ("key", "value")]
            else:
                h, p, g, n = (cfg[k] for k in ("mamba_num_heads", "mamba_head_dim", "n_groups", "ssm_state_size"))
                channels = h * p + 2 * g * n
                owned = [StateSlot(f"{actor}.conv", actor, ("B", channels, cfg["conv_kernel"]), dtype,
                                   external=phase == "decode"),
                         StateSlot(f"{actor}.ssm", actor, ("B", h, p, n), "float32", external=phase == "decode")]
        slots.extend(owned)
        names = tuple(slot.name for slot in owned)
        steps.append(ExecutionStep(actor, actor, actor, names if phase == "decode" else (), names))
    return ExecutionPlan(phase, tuple(steps), tuple(slots))


def _reduced_graph_example(model_id):
    from .nemotron_validation import reduced_config
    from .validation import read_model
    _, raw, _ = read_model(model_id)
    cfg = reduced_config(raw, shorten=True)
    model = build_nemotron_model(cfg).eval()
    ids = torch.randint(cfg["vocab_size"], (1, 2))
    with torch.no_grad():
        _, state = model.forward_tokens(ids[:, :1])
    mask = causal_mask(ids, 1, torch.float32)
    return model, (ids, mask, torch.ones((1, 2)), state)


def nemotron_nano_example():
    return _reduced_graph_example("nemotron_3_nano")


def nemotron_ultra_example():
    return _reduced_graph_example("nemotron_3_ultra")


def nemotron_lightning_example():
    return _reduced_graph_example("nemotron_3_5_lightning")


def nemotron_super_vl_example():
    return _reduced_graph_example("nemotron_3_5_super_vl")
