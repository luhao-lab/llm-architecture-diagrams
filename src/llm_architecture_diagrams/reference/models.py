"""One explicit entry for source-bound executable text models.

The registry refuses unregistered models rather than selecting an approximate
family based on `model_type`. Its default Meta construction avoids allocating
real checkpoint-sized tensors. Pass an explicitly reduced configuration for
CPU experiments. Model-specific forward state formats remain explicit.
"""
from __future__ import annotations

import importlib
import json
from dataclasses import dataclass

from llm_architecture_diagrams.paths import ROOT
from .catalog import DENSE_MODELS


@dataclass(frozen=True)
class ModelBinding:
    model_id: str
    builder: str
    config_key: str | None = None

    def config(self, root=ROOT):
        raw = json.loads((root / "data/models" / self.model_id / "config.json").read_text())
        if self.config_key:
            for key in self.config_key.split("."):
                raw = raw[key]
        return raw


def registered_models(root=ROOT):
    bindings = {model: ModelBinding(model, "decoder:build_dense_decoder") for model in DENSE_MODELS}
    for path in sorted((root / "data/reference").glob("*_extended.json")):
        catalog = json.loads(path.read_text())
        for variant in catalog["variants"]:
            if variant.get("coverage") != "full_reference":
                continue
            if not variant.get("builder"):
                raise ValueError(f"Full reference {variant['id']} has no executable builder")
            for model in variant["models"]:
                if model in bindings:
                    raise ValueError(f"Ambiguous full model binding: {model}")
                bindings[model] = ModelBinding(model, variant["builder"], variant.get("config_key"))
    return bindings


def build_model(model_id, *, device="meta", dtype=None, config_overrides=None, **builder_options):
    """Instantiate a reviewed family with its bound config; weights are random.

    `config_overrides` are useful for synthetic mechanism experiments and
    invalidate any claim to running the original real-model dimensions. The
    builder still rejects unsupported mathematical switches. No pretrained
    weight loading, auto-download or remote code execution is performed here.
    """
    registry = registered_models()
    if model_id not in registry:
        raise ValueError(f"No full executable reference for {model_id!r}; see data/reference/coverage.json")
    binding = registry[model_id]
    config = binding.config()
    if config_overrides:
        if config_overrides.get("model_type", config["model_type"]) != config["model_type"]:
            raise ValueError("Cannot change the registered model family")
        config.update(config_overrides)
    module_name, function = binding.builder.split(":", 1)
    if not module_name.isidentifier() or not function.isidentifier():
        raise ValueError(f"Invalid registered builder: {binding.builder}")
    builder = getattr(importlib.import_module(f"{__package__}.{module_name}"), function)
    return builder(config, device=device, dtype=dtype, **builder_options)
