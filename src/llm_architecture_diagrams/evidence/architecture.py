"""Bind a reviewed architecture to its configuration and source revision."""
from __future__ import annotations

import hashlib
import json

from llm_architecture_diagrams.core.schema import SpecError
from llm_architecture_diagrams.paths import model_directory

PROVENANCE = {'evidence', 'claims', 'evidence_scope', 'available_level'}
MODES = {'adapter-replay', 'reviewed-spec'}


def semantic_payload(value):
    """Retain all computation, graph, shape and presentation fields in the contract."""
    if isinstance(value, dict):
        return {key: semantic_payload(item) for key, item in value.items() if key not in PROVENANCE}
    if isinstance(value, list):
        return [semantic_payload(item) for item in value]
    return value


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False).encode()).hexdigest()


def architecture_digest(spec):
    return json_digest(semantic_payload({'main': spec['main'], 'modules': spec['modules']}))


def make_review(config, spec, record, mode):
    if mode not in MODES:
        raise ValueError(f'Unknown architecture review mode: {mode}')
    review = {
        'version': 1,
        'mode': mode,
        'normalized_config_sha256': json_digest(config),
        'architecture_sha256': architecture_digest(spec),
        'configuration_sha256': record['configuration']['sha256'],
        'source_sha256': record['source_snapshot']['sha256'],
    }
    if record.get('bind_supplemental_sources'):
        review['source_bundle_sha256']=json_digest([record['source_snapshot']]+record.get('supplemental_snapshots',[]))
    return review


def verify_review(spec, row, root, record):
    if row['coverage'] != 'full':
        return None
    slug = row['id']
    folder = model_directory(slug, root)
    config = json.loads((folder / 'config.json').read_text())
    review = record.get('architecture_review', {})
    if review.get('mode') not in MODES:
        raise SpecError(f'{slug}: missing architecture review')
    if review != make_review(config, spec, record, review['mode']):
        raise SpecError(f'{slug}: architecture review is stale; review the config and specification')
    raw = json.loads((root / record['configuration']['path']).read_text())
    def logical_config(value):
        result = {key: item for key, item in value.items() if key not in {'_diagram', 'quantization_config'}}
        for key in ('text_config','llm_config'):
            if key in result:
                result[key] = logical_config(result[key])
        return result
    if logical_config(config) != logical_config(raw):
        raise SpecError(f'{slug}: normalized configuration differs from snapshot')
    if review['mode'] == 'adapter-replay':
        from llm_architecture_diagrams.adapters.builders import from_config
        replay = from_config(config)
        if architecture_digest(replay) != review['architecture_sha256']:
            raise SpecError(f'{slug}: reviewed adapter output differs from the architecture')
    return review.copy()


def benchmark_binding(slug, root):
    """Identify the actual model artifacts used when executing a reduced check."""
    folder = model_directory(slug, root)
    record = json.loads((folder / 'evidence.json').read_text())
    spec = json.loads((folder / 'architecture.json').read_text())
    row = json.loads((folder / 'model.json').read_text())
    review = verify_review(spec, row, root, record)
    for snapshot in [record['configuration'],record['source_snapshot']]+record.get('supplemental_snapshots',[]):
        actual = hashlib.sha256((root / snapshot['path']).read_bytes()).hexdigest()
        if actual != snapshot['sha256']:
            raise SpecError(f'{slug}: benchmark snapshot identity mismatch')
    keys=('normalized_config_sha256','architecture_sha256','configuration_sha256','source_sha256','source_bundle_sha256')
    return {key:review[key] for key in keys if key in review}
