"""Generate source-bound model coverage and real-config shape checks."""
from __future__ import annotations

import json

import torch

from llm_architecture_diagrams.paths import ROOT
from . import model_families, family_validation, validation, primitives, decoder, fx_ir


EXAMPLES = dict(zip(model_families.MODEL_IDS, (
    "minicpm5_example", "mistral_example", "mixtral_7b_example", "mixtral_22b_example",
    "seed_oss_example", "granite_example",
)))


def _stack_shape_rule(stack, x, cos, sin, mask, caches):
    """The dynamic router leaf keeps hidden shape; verified reduced CPU I/O.

    A single explicit shape contract per stack, no substitute weights or
    allocated experts; all cache shapes derive from stored real-config KV
    inputs and actual sequence lengths. Used only for full-attention Mixtral.
    """
    assert len(caches) == len(stack.layers)
    batch, tokens, hidden = x.shape
    states = []
    for (key, value), layer in zip(caches, stack.layers):
        a = layer.attention
        assert key.shape == value.shape and key.shape[:2] == (batch, a.kv_heads)
        assert key.shape[-1] == a.head_dim
        shape = (batch, a.kv_heads, key.shape[2] + tokens, a.head_dim)
        states.append((key.new_empty(shape), value.new_empty(shape)))
    return x.new_empty((batch, tokens, hidden)), tuple(states)


def real_shape(model_id):
    _, config, _ = validation.read_model(model_id)
    config = model_families.normalized_config(config)
    model = model_families.build_full_attention_model(config, device="meta").eval()
    batch, tokens, past = 1, 2, 3
    ids = torch.empty(batch, tokens, dtype=torch.long, device="meta")
    positions = torch.empty(batch, tokens, dtype=torch.long, device="meta")
    mask = torch.empty(batch, 1, tokens, tokens + past, device="meta")
    kv_shape = (batch, config["num_key_value_heads"], past, config["head_dim"])
    caches = tuple((torch.empty(kv_shape, device="meta"), torch.empty(kv_shape, device="meta"))
                   for _ in model.stack.layers)
    if config["model_type"] == "mixtral":
        graph, _ = fx_ir.compile_fx(model, (ids, positions, mask, caches),
                                   leaf_modules=(decoder.DecoderStack, primitives.RotaryEmbedding,
                                                 primitives.RMSNorm),
                                   shape_rules={decoder.DecoderStack: _stack_shape_rule})
        outputs = [n for n in graph["nodes"] if n["id"].startswith("output_0_")]
        expected = [batch, tokens, config["vocab_size"]]
        assert len(outputs) == 1 and outputs[0]["sub"] == str(expected)
        _, updated = _stack_shape_rule(model.stack, torch.empty((batch, tokens, config["hidden_size"]),
                                        device="meta"), None, None, mask, caches)
        shape_mode = "real-config FX Meta; CPU-validated stack boundary for dynamic experts"
    else:
        logits, updated = model(ids, positions, mask, caches)
        expected = [batch, tokens, config["vocab_size"]]
        assert list(logits.shape) == expected
        shape_mode = "real-config eager Meta forward"
    plan = model_families.execution_plan(config)
    assert plan.parameter_layers == plan.execution_layers == config["num_hidden_layers"]
    state = list(updated[0][0].shape)
    assert state == [batch, config["num_key_value_heads"], past + tokens, config["head_dim"]]
    assert all(list(k.shape) == state and list(v.shape) == state for k, v in updated)
    return {"mode": shape_mode, "logits_shape": expected, "cache_shape_per_tensor": state,
            "unique_parameters": sum(p.numel() for p in model.parameters()),
            "parameter_layers": plan.parameter_layers, "execution_layers": plan.execution_layers,
            "logical_kv_bytes_per_token_bf16": plan.state_nbytes({"B": 1, "S": 1}),
            "tie_word_embeddings": model.lm_head.weight is model.embedding.weight}


def generate():
    cases = family_validation.run()
    result = []
    for model in model_families.MODEL_IDS:
        record, raw, source = validation.read_model(model)
        config = model_families.normalized_config(raw)
        shape = real_shape(model)
        own_cases = [case for case in cases if case["model"] == model]
        parameters = {key: config.get(key) for key in ("model_type", "hidden_size", "num_attention_heads",
            "num_key_value_heads", "head_dim", "intermediate_size", "vocab_size", "rope_theta",
            "attention_bias", "attention_dropout", "attention_out_bias", "residual_dropout", "residual_multiplier",
            "embedding_multiplier", "logits_scaling", "attention_multiplier", "num_local_experts", "num_experts_per_tok")
            if key in config}
        parameters.update(shape)
        result.append({
            "id": f"model_{model}", "family": "full_attention_decoder", "title": record["name"] + " · Token-to-logits",
            "module": "model_families.py", "symbols": ["build_full_attention_model", "normalized_config",
                "OutputDropoutGQA", "OutputDropoutSwiGLU", "ScaledResidualDecoderLayer", "ScaledEmbedding", "ScaledLMHead"],
            "models": [model], "coverage": "full_reference",
            "builder": "model_families:build_full_attention_model",
            "parameters": parameters,
            "source_paths": [source.relative_to(ROOT).as_posix(), f"data/models/{model}/config.json",
                             "src/llm_architecture_diagrams/reference/family_validation.py"],
            "test_paths": ["tests/test_reference_families.py"],
            "scope": "Executable full text backbone from token IDs to all logits, with logical per-layer KV state. Shared GQA, RMSNorm, RoPE, DecoderStack, SwiGLU or routed expert bank. Pinned original eager Forward method parity.",
            "limitations": "Reduced synthetic FP32/BF16 CPU weights; original source model and LM methods exercised with explicit cache/mask fixtures. No real checkpoint, padding, serving kernels or auxiliary router-loss validation. Meta dynamic-expert shape check uses labelled stack contract.",
            "validation": {"torch_version": torch.__version__, "source_sha256": validation.digest(source),
                           "cases": own_cases, "meta": shape},
            "example": {"factory": f"model_families:{EXAMPLES[model]}",
                        "input_names": ["input_ids", "position_ids", "attention_mask", "caches"],
                        "leaf_types": ["decoder:DecoderStack", "primitives:RotaryEmbedding", "primitives:RMSNorm"],
                        "state_names": ["caches", "output.1"]},
        })
    return {"schema_version": 1, "variants": result}


def main():
    result = generate()
    target = ROOT / "data/reference/model_families_extended.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"{len(result['variants'])} full model bindings, {sum(len(v['validation']['cases']) for v in result['variants'])} parity/consistency checks; {target}")


if __name__ == "__main__":
    main()
