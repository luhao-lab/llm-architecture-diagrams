"""Build Nemotron model publication metadata from verified configs and reports."""
from __future__ import annotations

import gc
import json
from collections import Counter

from llm_architecture_diagrams.paths import ROOT
from .nemotron_model import build_nemotron_model, nemotron_execution_plan, normalized_config
from .nemotron_validation import reduced_config
from .recurrent_validation import MAMBA_MODELS
from .validation import read_model


EXAMPLES = {
    "nemotron_3_nano": "nemotron_nano_example",
    "nemotron_3_5_lightning": "nemotron_lightning_example",
    "nemotron_3_ultra": "nemotron_ultra_example",
    "nemotron_3_5_super_vl": "nemotron_super_vl_example",
}


def generate():
    report = json.loads((ROOT / "data/reference/nemotron_model_validation.json").read_text())
    variants = []
    for name in MAMBA_MODELS:
        record, raw, source = read_model(name)
        cfg = normalized_config(raw)
        plan = nemotron_execution_plan(cfg)
        counts = Counter(cfg["layer_types"])
        model = build_nemotron_model(cfg, device="meta")
        parameters = {key: cfg[key] for key in (
            "hidden_size", "vocab_size", "num_attention_heads", "num_key_value_heads", "head_dim",
            "n_routed_experts", "num_experts_per_tok", "moe_intermediate_size", "moe_shared_expert_intermediate_size",
            "mamba_num_heads", "mamba_head_dim", "n_groups", "ssm_state_size", "conv_kernel")}
        parameters.update(moe_latent_size=cfg.get("moe_latent_size"),
                          parameter_layers=plan.parameter_layers, execution_layers=plan.execution_layers,
                          mamba_layers=counts["linear_attention"], gqa_layers=counts["full_attention"],
                          moe_layers=counts["moe"], dense_mlp_layers=counts["mlp"],
                          layer_pattern=cfg["layer_types"],
                          unique_parameters=sum(p.numel() for p in model.parameters()),
                          logical_kv_bytes_per_token_bf16=plan.state_nbytes({"B": 1, "S": 1}) - plan.state_nbytes({"B": 1, "S": 0}),
                          constant_conv_and_recurrent_state_bytes_per_sequence=plan.state_nbytes({"B": 1, "S": 0}),
                          sample_graph_execution_layers=len(reduced_config(raw, shorten=True)["layer_types"]),
                          logits_shape=[1, 2, cfg["vocab_size"]])
        del model
        gc.collect()
        cases = [case for case in report["cases"] if case["model"] == name]
        assert cases and all(case["passed"] and case["source_sha256"] == record["source_sha256"] for case in cases)
        paths = [source.relative_to(ROOT).as_posix(), f"data/models/{name}/config.json", f"data/models/{name}/config.raw.json"]
        if name == "nemotron_3_nano":
            paths.append("data/upstream/sources/9ef5d8329720aedc/configuration_nemotron_h.py")
        row = {"id": f"model_{name}", "family": "nemotron_h_text_backbone", "title": record["name"] + " · Text token-to-logits",
               "module": "nemotron_model.py", "symbols": ["build_nemotron_model", "NemotronModel", "NemotronStack", "NemotronBlock", "NoPEGQA", "nemotron_execution_plan"],
               "models": [name], "coverage": "full_reference", "builder": "nemotron_model:build_nemotron_model",
               "parameters": parameters, "source_paths": paths,
               "test_paths": ["tests/test_reference_nemotron_model.py", "src/llm_architecture_diagrams/reference/nemotron_validation.py", "data/reference/nemotron_model_validation.json"],
               "scope": "Exact pinned Nemotron-H text backbone: single pre-norm residual SSM, NoPE attention, or dense/routed FFN branches; distinct convolution/FP32 recurrent versus logical KV state. Independent original source LM Forward tested through all source-defined layer types and depth at reduced dimensions. Real-config Meta allocation and logical state plan verified.",
               "limitations": "Contiguous unpadded text only; synthetic reduced CPU weights, explicit cache/mask fixture, no pretrained weights, production kernels, packed/quantized/TP path, checkpoint loading, multimodal inputs or training losses. Expanded graph is a shortened reduced fixture retaining every branch kind, not an actual-config full numerical Forward.",
               "validation": {"cases": cases, "scope": report["scope"]},
               "example": {"factory": f"nemotron_model:{EXAMPLES[name]}", "input_names": ["input_ids", "attention_mask", "recurrent_mask", "state"],
                           "leaf_types": ["nemotron_model:NemotronStack"], "state_names": ["state", "output.1"]}}
        if name == "nemotron_3_5_super_vl":
            row["config_key"] = "llm_config"
        variants.append(row)
    return {"schema_version": 1, "variants": variants}


if __name__ == "__main__":
    result = generate()
    path = ROOT / "data/reference/nemotron_model_extended.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"{len(result['variants'])} full Nemotron-H text models; {sum(len(v['validation']['cases']) for v in result['variants'])} source scenarios")
