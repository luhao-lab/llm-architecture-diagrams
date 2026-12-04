"""Locate the separately versioned model dataset and site source."""
from __future__ import annotations

import json
import os
from pathlib import Path


def repository_root():
    configured = os.environ.get('LLM_DIAGRAMS_ROOT')
    if configured:
        return Path(configured).expanduser().resolve()
    cwd = Path.cwd().resolve()
    for candidate in (cwd, *cwd.parents, *Path(__file__).resolve().parents):
        if (candidate/'data/catalog.json').is_file():
            return candidate
    return cwd


ROOT = repository_root()
DATA = ROOT/'data'
MODELS = DATA/'models'
STATIC = ROOT/'site/static'
DIST = ROOT/'dist'
BENCHMARKS = ROOT/'benchmarks'
FIXTURES = ROOT/'examples/fixtures'


def model_directory(slug, root=ROOT):
    return root/'data/models'/slug


def source_snapshot(filename, root=ROOT):
    """Return a registered content-addressed upstream reference file."""
    index = json.loads((root/'data/upstream/index.json').read_text())
    return root/index[filename]['path']


def architecture_path(slug, root=ROOT):
    return model_directory(slug,root)/'architecture.json'


def config_path(slug, root=ROOT):
    folder=model_directory(slug,root)
    normalized=folder/'config.json'
    return normalized if normalized.is_file() else folder/'config.raw.json'
