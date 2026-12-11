"""Locate the separately versioned model dataset and site source."""
from __future__ import annotations

import hashlib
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
SITE_ASSETS = ('style.css', 'app.js', 'architecture-reader.css', 'architecture-reader.js')
DIST = ROOT/'dist'
BENCHMARKS = ROOT/'benchmarks'
FIXTURES = ROOT/'examples/fixtures'


def model_directory(slug, root=ROOT):
    return root/'data/models'/slug


def source_snapshot(filename, root=ROOT, *, sha256=None):
    """Return a registered content-addressed upstream reference file."""
    index = json.loads((root/'data/upstream/index.json').read_text())
    if sha256:
        record = next((item for item in index.values() if item['sha256'] == sha256), None)
        if record is None:
            raise KeyError(sha256)
        path=root/record['path']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=sha256:
            raise ValueError(f'Source snapshot digest mismatch: {path}')
        return path
    return root/index[filename]['path']


def architecture_path(slug, root=ROOT):
    return model_directory(slug,root)/'architecture.json'


def config_path(slug, root=ROOT):
    folder=model_directory(slug,root)
    normalized=folder/'config.json'
    return normalized if normalized.is_file() else folder/'config.raw.json'
