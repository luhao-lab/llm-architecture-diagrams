"""Reduced CPU source-parity checks for the standard GQA reference."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from llm_architecture_diagrams.benchmarks.blind import source_functions
from llm_architecture_diagrams.paths import ROOT
from llm_architecture_diagrams.reference.attention import AttentionCore, GQA


MODELS = ("llama_3_1_8b", "qwen3_4b")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_model(model, root=ROOT):
    directory = root / "data/models" / model
    record = json.loads((directory / "model.json").read_text())
    config = json.loads((directory / "config.json").read_text())
    source = root / record["source_file"]
    if digest(source) != record["source_sha256"]:
        raise ValueError(f"{model}: source digest mismatch")
    return record, config, source


def load_oracle(model):
    record, config, source = read_model(model)
    kind = config["model_type"]
    owner = {"llama": "LlamaAttention", "qwen3": "Qwen3Attention"}[kind]
    methods = {(owner, "forward"): "source_forward"}
    if kind == "qwen3":
        methods[("Qwen3RMSNorm", "forward")] = "source_norm"
    namespace = source_functions(source.name,
        {"repeat_kv", "eager_attention_forward", "rotate_half", "apply_rotary_pos_emb"},
        methods, sha256=record["source_sha256"])
    namespace["ALL_ATTENTION_FUNCTIONS"] = SimpleNamespace(get_interface=lambda _, eager: eager)
    return namespace, config


def mask_for(batch, query_tokens, past):
    positions = past + torch.arange(query_tokens)
    blocked = torch.arange(past + query_tokens)[None, :] > positions[:, None]
    return torch.zeros(batch, 1, query_tokens, past + query_tokens).masked_fill(blocked, float("-inf"))


def compare(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    return float((actual - expected).abs().max().item())


def check_core(model, kv_heads):
    oracle, _ = load_oracle(model)
    heads, dim = 4, 8
    torch.manual_seed(716 + kv_heads)
    inputs = [torch.randn(2, h, t, dim) for h, t in ((heads, 3), (kv_heads, 5), (kv_heads, 5))]
    mask = mask_for(2, 3, 2)
    source_inputs = [x.clone().requires_grad_() for x in inputs]
    reference_inputs = [x.clone().requires_grad_() for x in inputs]
    module = AttentionCore(heads, kv_heads, dim).eval()
    expected, expected_weights = oracle["eager_attention_forward"](
        SimpleNamespace(num_key_value_groups=heads // kv_heads, training=False),
        *source_inputs, mask, dim ** -.5)
    actual, actual_weights = module(*reference_inputs, mask)
    actual = actual.transpose(1, 2)
    errors = [compare(actual, expected), compare(actual_weights, expected_weights)]
    actual_grad = torch.autograd.grad(actual.square().mean() + actual_weights.square().mean(), reference_inputs)
    expected_grad = torch.autograd.grad(expected.square().mean() + expected_weights.square().mean(), source_inputs)
    errors.extend(compare(a, b) for a, b in zip(actual_grad, expected_grad))
    return max(errors)


class LogicalCache:
    """Reduced caller-supplied cache implementing the observed update interface."""
    def __init__(self, k, v):
        self.k, self.v = k, v

    def update(self, k, v, layer_idx, **kwargs):
        self.k = torch.cat((self.k, k), dim=2)
        self.v = torch.cat((self.v, v), dim=2)
        return self.k, self.v


def check_full(model, past, training=False):
    oracle, config = load_oracle(model)
    torch.manual_seed(1021 + past)
    batch, tokens, hidden, heads, kv_heads, dim = 2, 3, 20, 4, 2, 8
    dropout = .2 if training else 0.
    eps = config.get("rms_norm_eps") if config["model_type"] == "qwen3" else None
    standard = GQA(hidden, heads, kv_heads, dim, bias=config["attention_bias"],
                   qk_norm_eps=eps, dropout=dropout).train(training)
    original = copy.deepcopy(standard)
    original_view = SimpleNamespace(
        q_proj=original.q_proj, k_proj=original.k_proj, v_proj=original.v_proj,
        o_proj=original.o_proj, head_dim=dim, num_key_value_groups=heads // kv_heads,
        config=SimpleNamespace(_attn_implementation="eager"), scaling=dim ** -.5,
        attention_dropout=dropout, training=training, layer_idx=0, sliding_window=None)
    if eps is not None:
        for name in ("q_norm", "k_norm"):
            source_norm = SimpleNamespace(weight=getattr(original, name).weight, variance_epsilon=eps)
            setattr(original_view, name, lambda x, norm=source_norm: oracle["source_norm"](norm, x))
    x = torch.randn(batch, tokens, hidden, requires_grad=True)
    source_x = x.detach().clone().requires_grad_()
    angles = torch.randn(batch, tokens, dim // 2)
    angles = torch.cat((angles, angles), dim=-1)
    cos, sin = angles.cos(), angles.sin()
    past_key, past_value = [torch.randn(batch, kv_heads, past, dim) for _ in range(2)]
    cache = LogicalCache(past_key, past_value)
    mask = mask_for(batch, tokens, past)
    torch.manual_seed(991)
    expected, weights = oracle["source_forward"](original_view, source_x, (cos, sin), mask, cache)
    torch.manual_seed(991)
    actual, actual_weights, k, v = standard(x, cos, sin, mask, past_key, past_value)
    errors = [compare(actual, expected), compare(actual_weights, weights),
              compare(k, cache.k), compare(v, cache.v)]
    (actual.square().mean() + actual_weights.square().mean()).backward()
    (expected.square().mean() + weights.square().mean()).backward()
    errors.append(compare(x.grad, source_x.grad))
    errors.extend(compare(a.grad, b.grad) for a, b in zip(standard.parameters(), original.parameters()))
    return max(errors)


def run():
    cases, bindings = [], []
    for model in MODELS:
        record, config, source = read_model(model)
        bindings.append({
            "model": model, "source_sha256": digest(source),
            "config_sha256": digest(ROOT / "data/models" / model / "config.json"),
            "source_url": record["source_url"],
            "hidden_size": config["hidden_size"],
            "num_attention_heads": config["num_attention_heads"],
            "num_key_value_heads": config["num_key_value_heads"],
            "head_dim": config["head_dim"],
            "bias": config["attention_bias"],
            "qk_norm_eps": config["rms_norm_eps"] if config["model_type"] == "qwen3" else None,
            "dropout": config["attention_dropout"],
        })
        for kv_heads in (4, 2, 1):
            error = check_core(model, kv_heads)
            cases.append({"model": model, "case": f"core_kv_heads_{kv_heads}", "passed": True, "max_abs_error": error})
        for past, training in ((0, False), (4, False), (0, True)):
            error = check_full(model, past, training)
            cases.append({"model": model, "case": f"forward_past_{past}_training_{training}",
                          "passed": True, "max_abs_error": error})
    from llm_architecture_diagrams.reference import attention, primitives
    return {
        "scope": "Reduced FP32 CPU tensors; exact pinned eager attention and forward methods; caller-supplied RoPE factors, mask and logical cache; output, attention weights, cache and gradients.",
        "source_sha256": digest(attention.__file__), "primitives_sha256": digest(primitives.__file__),
        "validator_sha256": digest(__file__),
        "oracle_helper_sha256": digest(ROOT / "src/llm_architecture_diagrams/benchmarks/blind.py"),
        "torch_version": torch.__version__, "bindings": bindings, "cases": cases,
    }


if __name__ == "__main__":
    report = run()
    destination = ROOT / "data/reference/attention_validation.json"
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(report['cases'])}/{len(report['cases'])} source-parity checks passed; {destination}")
