"""Traceable numerical checks for the composed dense reference decoder."""
from __future__ import annotations

import ast
import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from llm_architecture_diagrams.benchmarks.blind import source_functions
from llm_architecture_diagrams.paths import ROOT
from . import attention, catalog, decoder, primitives, validation
from .decoder import build_dense_decoder
from .catalog import DENSE_MODELS
from .validation import compare, digest, read_model

ROPE_SOURCE = ROOT / "data/reference/sources/modeling_rope_utils.py"
ROPE_SHA256 = "5b3fbc516d1448db9d8b4bc0539377e07729b4c9c2fd58a1a7dde2a54284bcca"
REVISION = "c7dbc44b01662fbf53f9e39bd0ab1902f3e4a20c"


def source_llama3_frequencies(config):
    if digest(ROPE_SOURCE) != ROPE_SHA256:
        raise ValueError("Pinned RoPE source changed")
    tree = ast.parse(ROPE_SOURCE.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "_compute_llama3_parameters")
    function.returns = None
    for argument in ast.walk(function.args):
        if isinstance(argument, ast.arg):
            argument.annotation = None
    namespace = {"torch": torch, "math": math}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(ROPE_SOURCE), "exec"), namespace)
    return namespace[function.name](config)


def load_oracle(model):
    record, config, source = read_model(model)
    prefix = {"llama": "Llama", "qwen3": "Qwen3"}[config["model_type"]]
    methods = {
        (prefix + "Attention", "forward"): "source_attention",
        (prefix + "RMSNorm", "forward"): "source_norm",
        (prefix + "MLP", "forward"): "source_mlp",
        (prefix + "DecoderLayer", "forward"): "source_layer",
        (prefix + "Model", "forward"): "source_model",
        (prefix + "ForCausalLM", "forward"): "source_lm",
        (prefix + "RotaryEmbedding", "forward"): "source_rope",
        (prefix + "RotaryEmbedding", "compute_default_rope_parameters"): "source_default_rope",
    }
    oracle = source_functions(source.name,
                              {"repeat_kv", "eager_attention_forward", "rotate_half", "apply_rotary_pos_emb"},
                              methods, sha256=record["source_sha256"])
    oracle.update(
        ALL_ATTENTION_FUNCTIONS=SimpleNamespace(get_interface=lambda _, eager: eager),
        BaseModelOutputWithPast=lambda **kw: SimpleNamespace(**kw, hidden_states=None, attentions=None),
        CausalLMOutputWithPast=SimpleNamespace,
        # These fixture boundaries accept an already-prepared additive mask
        # and all logits (logits_to_keep=0). They do not reimplement HF wrappers.
        create_causal_mask=lambda **kw: kw["attention_mask"],
        slice_logits_to_keep=all_logits,
    )
    return oracle, config


def all_logits(hidden_states, keep):
    if keep != 0:
        raise ValueError("The oracle fixture covers all-logits output")
    return hidden_states


def rope_oracle(oracle, config):
    rope_parameters = {"rope_theta": config["rope_theta"], **(config.get("rope_scaling") or {})}
    view = SimpleNamespace(
        rope_parameters=rope_parameters, head_dim=config["head_dim"],
        hidden_size=config["hidden_size"], num_attention_heads=config["num_attention_heads"],
        standardize_rope_params=lambda: None)
    if rope_parameters.get("rope_type") == "llama3":
        inv_freq, scale = source_llama3_frequencies(view)
    else:
        inv_freq, scale = oracle["source_default_rope"](view)
    return SimpleNamespace(inv_freq=inv_freq, attention_scaling=scale)


def norm_callable(oracle, norm):
    view = SimpleNamespace(weight=norm.weight, variance_epsilon=norm.eps)
    return lambda x: oracle["source_norm"](view, x)


def mlp_callable(oracle, ffn):
    view = SimpleNamespace(gate_proj=ffn.gate_proj, up_proj=ffn.up_proj, down_proj=ffn.down_proj, act_fn=F.silu)
    return lambda x: oracle["source_mlp"](view, x)


def layer_callable(oracle, layer, index):
    a = layer.attention
    view = SimpleNamespace(
        q_proj=a.q_proj, k_proj=a.k_proj, v_proj=a.v_proj, o_proj=a.o_proj,
        head_dim=a.head_dim, num_key_value_groups=a.core.groups, scaling=a.core.scale,
        attention_dropout=a.core.dropout, training=a.training, layer_idx=index,
        sliding_window=None, config=SimpleNamespace(_attn_implementation="eager"))
    if a.q_norm is not None:
        view.q_norm = norm_callable(oracle, a.q_norm)
        view.k_norm = norm_callable(oracle, a.k_norm)
    block = SimpleNamespace(
        self_attn=lambda **kw: oracle["source_attention"](view, **kw),
        input_layernorm=norm_callable(oracle, layer.attention_norm),
        post_attention_layernorm=norm_callable(oracle, layer.ffn_norm),
        mlp=mlp_callable(oracle, layer.ffn))
    return lambda *args, **kw: oracle["source_layer"](block, *args, **kw)


class SourceCache:
    """Explicit reduced dynamic-cache interface used by the pinned source methods."""

    def __init__(self, pairs):
        self.pairs = list(pairs)

    def update(self, key, value, layer_idx, **kwargs):
        old_key, old_value = self.pairs[layer_idx]
        new_key = torch.cat((old_key, key), dim=2)
        new_value = torch.cat((old_value, value), dim=2)
        self.pairs[layer_idx] = (new_key, new_value)
        return new_key, new_value

    def get_seq_length(self):
        return self.pairs[0][0].shape[2]


def run_source(oracle, original, config, input_ids, mask, cache):
    rope = rope_oracle(oracle, config)
    layers = [layer_callable(oracle, layer, i) for i, layer in enumerate(original.stack.layers)]
    view = SimpleNamespace(
        embed_tokens=original.embedding, layers=layers, norm=norm_callable(oracle, original.final_norm),
        rotary_emb=lambda *a, **kw: oracle["source_rope"](rope, *a, **kw),
        config=SimpleNamespace(num_hidden_layers=len(layers), layer_types=["full_attention"] * len(layers)),
        has_sliding_layers=False)
    model = SimpleNamespace(model=lambda **kw: oracle["source_model"](view, **kw),
                            lm_head=original.lm_head)
    prepared = {"full_attention": mask} if config["model_type"] == "qwen3" else mask
    return oracle["source_lm"](model, input_ids=input_ids, attention_mask=prepared, cache=cache, use_cache=True)


def reduced_config(config, *, training=False):
    return {**config, "hidden_size": 24, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 8, "intermediate_size": 56, "num_hidden_layers": 2, "vocab_size": 64,
            "pad_token_id": None, "attention_dropout": .15 if training else config["attention_dropout"]}


def compare_gradients(actual, expected):
    ours, theirs = dict(actual.named_parameters()), dict(expected.named_parameters())
    if set(ours) != set(theirs):
        raise AssertionError("Source and reference parameter maps differ")
    return [compare(ours[name].grad, theirs[name].grad) for name in ours]


def check_rope(model):
    oracle, config = load_oracle(model)
    ref = primitives.RotaryEmbedding(config["head_dim"], config["rope_theta"], scaling=config.get("rope_scaling"))
    source = rope_oracle(oracle, config)
    errors = [compare(ref.inv_freq, source.inv_freq)]
    x = torch.zeros(2, 4, config["hidden_size"])
    positions = torch.tensor([[0, 1, 8191, 8192], [0, 65535, 65536, 100000]])
    actual = ref(x, positions)
    expected = oracle["source_rope"](source, x, positions)
    errors.extend(compare(a, b) for a, b in zip(actual, expected))
    return max(errors)


def check_swiglu(model):
    oracle, config = load_oracle(model)
    torch.manual_seed(308)
    ref = decoder.SwiGLU(12, 28, bias=bool(config.get("mlp_bias")))
    other = copy.deepcopy(ref)
    x = torch.randn(2, 3, 12, requires_grad=True)
    x_source = x.detach().clone().requires_grad_()
    actual, expected = ref(x), mlp_callable(oracle, other)(x_source)
    errors = [compare(actual, expected)]
    actual.square().mean().backward()
    expected.square().mean().backward()
    errors.extend([compare(x.grad, x_source.grad), *compare_gradients(ref, other)])
    return max(errors)


def check_decoder(model, past, tokens, training=False, dtype=torch.float32):
    oracle, raw = load_oracle(model)
    config = reduced_config(raw, training=training)
    torch.manual_seed(801 + past)
    ref = build_dense_decoder(config, dtype=dtype).train(training)
    original = copy.deepcopy(ref)
    assert (ref.lm_head.weight is ref.embedding.weight) == config["tie_word_embeddings"]
    batch = 2
    ids = torch.randint(0, config["vocab_size"], (batch, tokens))
    shape = (batch, config["num_key_value_heads"], past, config["head_dim"])
    cache_pairs = tuple((torch.randn(shape, dtype=dtype), torch.randn(shape, dtype=dtype))
                        for _ in ref.stack.layers)
    cache = SourceCache(cache_pairs)
    # Independent causal reference; the standard convenience path constructs
    # its own additive mask and positions from the explicit state.
    mask = validation.mask_for(batch, tokens, past).to(dtype)
    torch.manual_seed(299)
    actual, new_caches = ref.forward_tokens(ids, cache_pairs if past else None)
    torch.manual_seed(299)
    expected = run_source(oracle, original, config, ids, mask, cache)
    errors = [compare(actual, expected.logits)]
    for (ak, av), (ek, ev) in zip(new_caches, expected.cache.pairs):
        errors.extend((compare(ak, ek), compare(av, ev)))
    if dtype is torch.float32:
        actual.square().mean().backward()
        expected.logits.square().mean().backward()
        errors.extend(compare_gradients(ref, original))
    return max(errors)


def check_incremental(model):
    _, raw = load_oracle(model)
    torch.manual_seed(123)
    ref = build_dense_decoder(reduced_config(raw)).eval()
    ids = torch.randint(0, 64, (2, 6))
    with torch.no_grad():
        full, full_cache = ref.forward_tokens(ids)
        first, state = ref.forward_tokens(ids[:, :3])
        second, state = ref.forward_tokens(ids[:, 3:5], state)
        last, state = ref.forward_tokens(ids[:, 5:], state)
    errors = [compare(torch.cat((first, second, last), dim=1), full)]
    for (ak, av), (ek, ev) in zip(state, full_cache):
        errors.extend((compare(ak, ek), compare(av, ev)))
    return max(errors)


def run():
    cases, bindings = [], []
    for model in DENSE_MODELS:
        record, config, source = read_model(model)
        bindings.append({
            "model": model, "source_sha256": digest(source),
            "config_sha256": digest(ROOT / "data/models" / model / "config.json"),
            "source_url": record.get("source_url") or json.loads((ROOT / "data/models" / model / "evidence.json").read_text())["source_snapshot"]["url"],
            "layers": config["num_hidden_layers"],
            "hidden_size": config["hidden_size"], "intermediate_size": config["intermediate_size"],
            "vocab_size": config["vocab_size"], "tie_word_embeddings": config["tie_word_embeddings"],
            "rope_theta": config["rope_theta"], "rope_type": (config.get("rope_scaling") or {}).get("rope_type", "default"),
            "rms_norm_eps": config["rms_norm_eps"], "qk_norm": config["model_type"] == "qwen3",
            "attention_bias": config["attention_bias"], "attention_dropout": config["attention_dropout"],
            "mlp_bias": config["model_type"] == "llama" and bool(config.get("mlp_bias")),
        })
        checks = {
            "rope_frequencies_and_long_positions": lambda: check_rope(model),
            "swiglu_output_and_gradients": lambda: check_swiglu(model),
            "token_to_logits_prefill_and_gradients": lambda: check_decoder(model, 0, 4),
            "token_to_logits_cached_chunk_and_gradients": lambda: check_decoder(model, 3, 2),
            "token_to_logits_decode_and_gradients": lambda: check_decoder(model, 5, 1),
            "token_to_logits_training_dropout_and_gradients": lambda: check_decoder(model, 0, 3, training=True),
            "token_to_logits_bf16_forward": lambda: check_decoder(model, 3, 1, dtype=torch.bfloat16),
            "prefill_chunk_decode_equivalence": lambda: check_incremental(model),
        }
        for name, check in checks.items():
            cases.append({"model": model, "case": name, "passed": True, "max_abs_error": check()})
    return {
        "scope": "Pinned source method extraction through model and LM head with synthetic weights, explicit prepared additive causal mask, dynamic cache fixture, all logits. FP32 outputs/cache/parameter gradients and BF16 forward; independently reconstructed default/Llama3 RoPE frequency computation.",
        "source_files": {Path(module.__file__).name: digest(module.__file__)
                         for module in (attention, decoder, primitives, validation, catalog)},
        "validator_sha256": digest(__file__),
        "oracle_helper_sha256": digest(ROOT / "src/llm_architecture_diagrams/benchmarks/blind.py"),
        "rope_evidence": {"path": "data/reference/sources/modeling_rope_utils.py", "sha256": ROPE_SHA256,
                          "source_url": f"https://github.com/huggingface/transformers/blob/{REVISION}/src/transformers/modeling_rope_utils.py"},
        "torch_version": torch.__version__, "bindings": bindings, "cases": cases,
    }


if __name__ == "__main__":
    report = run()
    destination = ROOT / "data/reference/decoder_validation.json"
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(report['cases'])}/{len(report['cases'])} decoder checks passed; {destination}")
