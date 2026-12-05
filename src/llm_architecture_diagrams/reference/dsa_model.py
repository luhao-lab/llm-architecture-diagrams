"""DeepSeek V3.2 and GLM5/5.3 text backbones assembled from shared DSA + FFN.

Exact reviewed layer/configuration policies, a logical unpadded causal eager
path, all logits, and explicit persistent state. The GLM consumer's top-k
selection is step-local and reused from the latest full indexer, not cached
between decode calls; every layer retains independent compressed MLA K/V.
"""
from __future__ import annotations

import torch
from torch import nn

from .decoder import DecoderLayer, SwiGLU
from .model_zoo import YarnRotaryEmbedding
from .moe import build_moe
from .primitives import RMSNorm, RotaryEmbedding
from .sparse_attention import DSAState, build_dsa, causal_visibility
from .state import ExecutionPlan, ExecutionStep, StateSlot


MODEL_IDS = ("deepseek_v3_2", "glm_5", "glm_5_3")


def normalize_dsa_config(raw):
    """Apply only pinned DeepseekV32/GlmMoeDsa config post-init defaults."""
    cfg = dict(raw)
    kind = cfg["model_type"]
    if kind not in {"deepseek_v32", "glm_moe_dsa"}:
        raise ValueError("This reference is for token-indexed DSA, not k-pool variants")
    depth = cfg["num_hidden_layers"]
    if depth <= 0 or cfg["hidden_act"] != "silu":
        raise ValueError("Invalid reviewed DSA decoder setup")
    if cfg["num_key_value_heads"] != cfg["num_attention_heads"]:
        raise ValueError("Expanded MLA has one KV head per Q head")
    mlp = cfg.get("mlp_layer_types")
    if mlp is None:
        n_dense = min(cfg.get("first_k_dense_replace", 3), depth)
        mlp = ["dense"] * n_dense + ["sparse"] * (depth - n_dense)
    if len(mlp) != depth or set(mlp) - {"dense", "sparse"}:
        raise ValueError("Invalid pinned MLP schedule")
    cfg["mlp_layer_types"] = list(mlp)
    if kind == "deepseek_v32":
        modes = ["full"] * depth
    else:
        modes = cfg.get("indexer_types")
        if modes is None:
            pattern = cfg.get("index_topk_pattern")
            if pattern is not None:
                modes = [{"F": "full", "S": "shared"}[c] for c in pattern] if isinstance(pattern, str) else list(pattern)
            else:
                freq = max(cfg.get("index_topk_freq", 1), 1)
                offset = cfg.get("index_skip_topk_offset", 2)
                modes = ["full" if max(i-offset+1, 0) % freq == 0 else "shared" for i in range(depth)]
    if len(modes) != depth or set(modes) - {"full", "shared"} or modes[0] != "full":
        raise ValueError("Every shared indexer must follow an owner in this decoder")
    cfg["indexer_types"] = list(modes)
    if cfg.get("num_experts") is not None:
        cfg["n_routed_experts"] = cfg["num_experts"]
    params = dict(cfg.get("rope_parameters") or cfg.get("rope_scaling") or {})
    params["rope_type"] = params.get("rope_type", params.get("type", "default"))
    params.setdefault("rope_theta", cfg.get("rope_theta"))
    if params["rope_type"] not in {"default", "yarn"}:
        raise ValueError("Only pinned default/YaRN rotary supported")
    cfg["rope_parameters"] = params
    cfg["head_dim"] = cfg["qk_rope_head_dim"]
    return cfg


class DSADecoderLayer(DecoderLayer):
    """Pre-norm block sharing DecoderLayer's modules and residual topology."""
    def forward(self, x, cos, sin, visible, state, previous_indices):
        attention, _, state, indices = self.attention(
            self.attention_norm(x), cos, sin, visible, state, previous_indices)
        x = x + attention
        x = x + self.ffn(self.ffn_norm(x))
        return x, state, indices


class DSADecoderLM(nn.Module):
    def __init__(self, config, *, embedding, rope, layers, final_norm, lm_head):
        super().__init__()
        self.config = config
        self.embedding, self.rope, self.final_norm, self.lm_head = embedding, rope, final_norm, lm_head
        self.layers = nn.ModuleList(layers)

    def forward(self, input_ids, position_ids, visible, states):
        if len(states) != len(self.layers):
            raise ValueError("DSA needs one state per parameter layer")
        x = self.embedding(input_ids)
        cos, sin = self.rope(x, position_ids)
        indices, new_states = None, []
        for layer, state in zip(self.layers, states):
            x, new, indices = layer(x, cos, sin, visible, state, indices)
            new_states.append(new)
        return self.lm_head(self.final_norm(x)), tuple(new_states)

    def forward_tokens(self, input_ids, states=None):
        batch, tokens = input_ids.shape
        cfg = self.config
        if states is None:
            states, past = (None,) * len(self.layers), 0
        else:
            if len(states) != len(self.layers):
                raise ValueError("DSA needs one state per parameter layer")
            lengths = {state.latent.shape[2] for state in states}
            if len(lengths) != 1:
                raise ValueError("DSA layer caches must cover same prefix")
            past = next(iter(lengths))
            for mode, state in zip(cfg["indexer_types"], states):
                if tuple(state.latent.shape) != (batch, 1, past, cfg["kv_lora_rank"]) or tuple(state.rotated_key.shape) != (
                        batch, 1, past, cfg["qk_rope_head_dim"]):
                    raise ValueError("Compressed MLA state shape mismatch")
                if mode == "full" and (state.index_key is None or tuple(state.index_key.shape) !=
                                       (batch, past, cfg["index_head_dim"])):
                    raise ValueError("Index owner state shape mismatch")
                if mode == "shared" and state.index_key is not None:
                    raise ValueError("Index reader must not duplicate index cache")
        positions = torch.arange(past, past+tokens, device=input_ids.device).unsqueeze(0)
        visible = causal_visibility(batch, tokens, past, device=input_ids.device)
        return self(input_ids, positions, visible, states)

    def execution_plan_for(self, phase="decode", dtype=None):
        """Each layer owns two MLA tensors; index owners add one index key.

        A step-local selection slot belongs to each index owner and its readers
        reference only that slot, not the owner's persistent index-key cache.
        """
        cfg = self.config
        dtype = dtype or str(self.embedding.weight.dtype).removeprefix("torch.")
        slots, steps, last = [], [], None
        for i, kind in enumerate(cfg["indexer_types"]):
            name = f"layer.{i}"
            reads, writes = [], []
            if phase != "train":
                fields = [("latent", ("B", 1, "S", cfg["kv_lora_rank"])),
                          ("rotary", ("B", 1, "S", cfg["qk_rope_head_dim"]))]
                if kind == "full":
                    fields.append(("index_key", ("B", "S", cfg["index_head_dim"])))
                for field, shape in fields:
                    slot = f"{name}.{field}"
                    slots.append(StateSlot(slot, name, shape, dtype, external=phase == "decode"))
                    writes.append(slot)
                    if phase == "decode":
                        reads.append(slot)
            if kind == "full":
                last = f"{name}.topk"
                slots.append(StateSlot(last, name, ("B", "T", cfg["index_topk"]), "int32", lifetime="step"))
                writes.append(last)
            else:
                reads.append(last)
            steps.append(ExecutionStep(name, name, name, tuple(reads), tuple(writes)))
        return ExecutionPlan(phase, tuple(steps), tuple(slots))


def build_dsa_model(config, *, device=None, dtype=None, mla_mode="expanded"):
    cfg = normalize_dsa_config(config)
    hidden, eps = cfg["hidden_size"], cfg["rms_norm_eps"]
    factory = {"device": device, "dtype": dtype}
    rope_params = cfg["rope_parameters"]
    if rope_params["rope_type"] == "yarn":
        rope = YarnRotaryEmbedding(cfg["qk_rope_head_dim"], rope_params["rope_theta"], rope_params, device=device)
    else:
        rope = RotaryEmbedding(cfg["qk_rope_head_dim"], rope_params["rope_theta"], device=device)
    layers = []
    for i, kind in enumerate(cfg["mlp_layer_types"]):
        ffn = (SwiGLU(hidden, cfg["intermediate_size"], **factory) if kind == "dense"
               else build_moe(cfg, **factory))
        layers.append(DSADecoderLayer(attention=build_dsa(cfg, layer_idx=i, mode=mla_mode, **factory),
                     ffn=ffn, attention_norm=RMSNorm(hidden, eps, **factory), ffn_norm=RMSNorm(hidden, eps, **factory)))
    embedding = nn.Embedding(cfg["vocab_size"], hidden, padding_idx=cfg.get("pad_token_id"), **factory)
    head = nn.Linear(hidden, cfg["vocab_size"], bias=False, **factory)
    if cfg.get("tie_word_embeddings", False):
        head.weight = embedding.weight
    return DSADecoderLM(cfg, embedding=embedding, rope=rope, layers=layers,
                        final_norm=RMSNorm(hidden, eps, **factory), lm_head=head)


def reduced_dsa_config(raw):
    original = normalize_dsa_config(raw)
    # Preserve routing group semantics, dense/routed mixture and GLM sharing.
    groups = 2 if original["n_group"] > 1 else 1
    modes = ["full", "shared", "full"] if "shared" in original["indexer_types"] else ["full"]*3
    return {**original, "hidden_size": 24, "num_attention_heads": 4, "num_key_value_heads": 4,
            "q_lora_rank": 12, "kv_lora_rank": 5, "qk_nope_head_dim": 6, "qk_rope_head_dim": 8,
            "v_head_dim": 5, "index_n_heads": 3, "index_head_dim": 12, "index_topk": 3,
            "intermediate_size": 40, "moe_intermediate_size": 12, "num_hidden_layers": 3,
            "vocab_size": 40, "pad_token_id": None, "n_routed_experts": 4,
            "num_experts_per_tok": 2, "n_group": groups, "topk_group": 1,
            "indexer_types": modes, "mlp_layer_types": ["dense","sparse","sparse"]}


def _example(model):
    from .validation import read_model
    _, config, _ = read_model(model)
    cfg = reduced_dsa_config(config)
    module = build_dsa_model(cfg)
    ids = torch.randint(cfg["vocab_size"], (1, 3))
    return module, (ids, torch.arange(3)[None], causal_visibility(1,3,0), (None,)*3)


def deepseek_v32_example():
    return _example("deepseek_v3_2")


def glm5_example():
    return _example("glm_5")


def glm53_example():
    return _example("glm_5_3")
