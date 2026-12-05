"""Deterministic coverage matrix; legacy review is not executable coverage."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict

from llm_architecture_diagrams.paths import ROOT
from llm_architecture_diagrams.registry.catalog import read_catalog


def _read(path):
    return json.loads(path.read_text())


def _verify_digest(root, evidence):
    if not evidence.get("path") or not evidence.get("sha256"):
        return False
    path = root / evidence["path"]
    if not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Missing or invalid evidence path: {path}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != evidence["sha256"]:
        raise ValueError(f"Evidence digest mismatch: {path}")
    return True


def generate(root=ROOT):
    reference = root / "data/reference"
    bindings = defaultdict(list)

    def add(model, family, variant, title, status, origin, scope):
        bindings[model].append({"family": family, "variant": variant, "title": title,
                                "status": status, "origin": origin, "scope": scope})

    dense = _read(reference / "decoder.json")
    for row in dense["models"]:
        model = row["model"]
        add(model, "full_attention_decoder", f"pilot-{model}", "Shared dense decoder", "full_reference",
            "decoder.json", "Token-to-logits, logical KV, reduced pinned source checks")
    sparse = _read(reference / "sparse.json")
    for bind in sparse["moe_bindings"]:
        add(bind["model"], "routing", bind["variant"], "Shared sparse MoE", "component",
            "sparse.json", "Reviewed routed branch only")
    for row in sparse["mla_models"]:
        add(row["model"], "attention", "pilot-mla", "Compressed MLA", "component",
            "sparse.json", "Full-attention MLA only")

    all_models = {row["id"] for row in read_catalog(root)}
    if not set(bindings) <= all_models:
        raise ValueError("Pilot refers to unknown model IDs")
    for path in sorted(reference.glob("*_extended.json")):
        for variant in _read(path)["variants"]:
            status = variant.get("coverage", "component")
            if status not in {"component", "full_reference"}:
                raise ValueError(f"Unrecognized reference coverage status: {status}")
            if status == "full_reference":
                if not all(variant.get(key) for key in ("example", "validation", "builder", "source_paths", "test_paths")):
                    raise ValueError(f"Full reference requires executable builder, example, source and validation: {variant['id']}")
                if any(not (root / p).is_file() for p in (*variant["source_paths"], *variant["test_paths"])):
                    raise ValueError(f"Missing full reference evidence: {variant['id']}")
            for model in variant.get("models", []):
                if model not in all_models:
                    raise ValueError(f"Unknown model binding: {model}")
                add(model, variant["family"], variant["id"], variant["title"], status, path.name, variant["scope"])

    audit = {row["id"]: row for row in _read(root / "data/coverage_audit.json").get("models", [])}
    rows, mechanism_rows = [], defaultdict(lambda: {"variant_ids": set(), "models": set(), "full_models": set()})
    for row in read_catalog(root):
        slug = row["id"]
        evidence = _read(root / "data/models" / slug / "evidence.json")
        entries = bindings[slug]
        full = any(b["status"] == "full_reference" for b in entries)
        status = "full_reference" if full else "component" if entries else "not_migrated"
        if row["coverage"] == "overview" and full:
            raise ValueError(f"{slug}: overview evidence cannot be promoted automatically to full reference")
        for b in entries:
            family = mechanism_rows[b["family"]]
            family["models"].add(slug)
            family["variant_ids"].add(b["variant"])
            if b["status"] == "full_reference":
                family["full_models"].add(slug)
        config = evidence.get("configuration", {})
        source = evidence.get("source_snapshot", {})
        config_verified, source_verified = _verify_digest(root, config), _verify_digest(root, source)
        if full and not (config_verified and source_verified):
            raise ValueError(f"Missing content-addressed full-reference evidence: {slug}")
        remaining = None
        if not full:
            if row["coverage"] == "overview":
                remaining = audit.get(slug, {}).get("note") or "Complete model-specific Forward or configuration evidence unavailable"
            else:
                remaining = "Assemble and independently verify entire text backbone; component coverage is not full model parity"
        rows.append({"model": slug, "name": row["name"], "legacy_atlas": row["coverage"],
                     "configuration_status": config.get("status", "unavailable"),
                     "configuration_url": config.get("url"), "configuration_sha256": config.get("sha256"), "configuration_digest_verified": config_verified,
                     "source_url": row.get("source_url") or source.get("url"), "source_sha256": source.get("sha256"),
                     "source_snapshot_url": source.get("url"), "source_digest_verified": source_verified,
                     "legacy_scope": row.get("scope"),
                     "legacy_mechanisms": row.get("mechanisms", []), "reference_status": status,
                     "bindings": entries, "remaining": remaining})
    totals = Counter(r["reference_status"] for r in rows)
    return {"schema_version": 1,
            "scope": "Source/config-bound model and mechanism coverage. Full reference means executable text token-to-logits within each binding's validation scope; it does not mean training loss, real checkpoints, multimodal towers or serving kernels. Legacy full atlas and reference coverage are independent. Family counts are grouping IDs, not a claim that every legacy mechanism was migrated.",
            "summary": {"models": len(rows), "legacy_full_atlas": sum(r["legacy_atlas"] == "full" for r in rows),
                        "legacy_overviews": sum(r["legacy_atlas"] == "overview" for r in rows),
                        "reference_full_models": totals["full_reference"],
                        "reference_component_only_models": totals["component"],
                        "reference_models_with_binding": totals["full_reference"] + totals["component"],
                        "reference_not_migrated_models": totals["not_migrated"],
                        "registered_mechanism_families": len(mechanism_rows)},
            "models": rows,
            "mechanism_families": [{"family": name, "variants": sorted(family["variant_ids"]),
                                    "model_bindings": sorted(family["models"]), "full_model_bindings": sorted(family["full_models"])}
                                   for name, family in sorted(mechanism_rows.items())]}


def main():
    result = generate()
    target = ROOT / "data/reference/coverage.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
