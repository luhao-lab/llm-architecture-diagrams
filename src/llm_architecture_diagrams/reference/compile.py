"""Compile parameterized standard attention reference instances."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from llm_architecture_diagrams.paths import ROOT
from llm_architecture_diagrams.reference import attention, fx_ir, primitives

# One presentation profile for all three head-group parameterizations.
LABELS = {
    "q": ("Query", .16), "k": ("Key", .50), "v": ("Value", .84),
    "attention_mask": ("Additive mask", .61),
    "repeat_kv": ("Broadcast K to Q heads", .50),
    "repeat_kv_1": ("Broadcast V to Q heads", .84),
    "qk_scores": ("Scaled dot product QKᵀ", .30),
    "apply_mask": ("Add attention mask", .30),
    "attention_probabilities": ("FP32 softmax → Q dtype", .30),
    "weighted_values": ("Weighted sum AV", .68),
}
OPERATIONS = (
    attention.repeat_kv, attention.qk_scores, attention.apply_mask,
    attention.attention_probabilities, attention.weighted_values,
)


def compile_graph(heads, kv_heads, head_dim, *, batch=1, query_tokens=2, key_tokens=5):
    module = attention.AttentionCore(heads, kv_heads, head_dim).eval()
    shapes = (
        (batch, heads, query_tokens, head_dim),
        (batch, kv_heads, key_tokens, head_dim),
        (batch, kv_heads, key_tokens, head_dim),
        (batch, 1, query_tokens, key_tokens),
    )
    display = {name: {"label": label, "lane": lane, "width": .27 if name == "attention_mask" else .30}
               for name, (label, lane) in LABELS.items()}
    for name in ("repeat_kv", "repeat_kv_1"):
        display[name]["suffix"] = f" · ×{heads // kv_heads}"
    display["qk_scores"]["suffix"] = f" · scale={head_dim**-.5:.5g}"
    return fx_ir.compile_fx(
        module, [torch.empty(shape, device="meta") for shape in shapes],
        leaf_operations=OPERATIONS, display=display,
        pin_inputs={"attention_mask": "apply_mask"},
        output_display=({"label": "Context", "lane": .68, "width": .30},
                        {"label": "Attention weights", "lane": .30, "width": .30}),
        edge_display={("q", "attention_probabilities"): {"kind": "control", "label": "Q dtype", "route": "left"}},
    )


def generate(root=ROOT):
    source = Path(attention.__file__)
    variants = []
    for label, kv in (("MHA", 8), ("GQA", 2), ("MQA", 1)):
        graph, fx_code = compile_graph(8, kv, 64)
        variants.append({"name": label, "heads": 8, "kv_heads": kv, "head_dim": 64,
                         "group_size": 8 // kv, "state_bytes_per_token": 2 * kv * 64 * 2,
                         "graph": graph, "fx_code": fx_code})
    return {
        "schema_version": 1, "mechanism": "grouped-query-attention",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "primitives_sha256": hashlib.sha256(Path(primitives.__file__).read_bytes()).hexdigest(),
        "compiler_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "fx_compiler_sha256": hashlib.sha256(Path(fx_ir.__file__).read_bytes()).hexdigest(),
        "scenario": {"batch": 1, "query_tokens": 2, "key_tokens": 5, "bytes_per_element": 2},
        "variants": variants,
    }


def main():
    destination = ROOT / "data/reference/attention.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(generate(), indent=2) + "\n")
    print(destination)


if __name__ == "__main__":
    main()
