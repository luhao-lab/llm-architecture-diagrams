"""Single registry entry point for all published model scopes."""
from __future__ import annotations

import json
import re
from pathlib import Path

from llm_architecture_diagrams.core.schema import validate_spec
from llm_architecture_diagrams.evidence.contract import annotate_evidence
from llm_architecture_diagrams.evidence.architecture import verify_review
from llm_architecture_diagrams.paths import ROOT, model_directory


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def read_catalog(root=ROOT):
    index=read_json(root/'data/catalog.json')
    if index.get('schema_version')!=1:
        raise ValueError('Unsupported model catalog version')
    ids=index['models']
    if len(ids)!=len(set(ids)) or any(not re.fullmatch(r'[a-z0-9_]+',slug) for slug in ids):
        raise ValueError('Catalog model IDs must be unique slugs')
    folders={p.name for p in (root/'data/models').iterdir() if p.is_dir()}
    if set(ids)!=folders:
        raise ValueError('Model catalog and per-model directories differ')
    rows=[]
    for slug in ids:
        row=read_json(model_directory(slug,root)/'model.json')
        if row['id']!=slug or row.get('coverage') not in {'full','overview'}:
            raise ValueError(f'{slug}: invalid model identity or coverage')
        rows.append(row)
    return rows


def load_model_spec(row, root=ROOT):
    folder=model_directory(row['id'],root)
    spec=validate_spec(read_json(folder/'architecture.json'))
    evidence=read_json(folder/'evidence.json')
    review=verify_review(spec,row,root,evidence)
    enriched=annotate_evidence(spec,row,root,evidence)
    if review:
        enriched["evidence_contract"]["architecture_review"]=review
    return validate_spec(enriched)


def load_catalog_specs(root=ROOT):
    rows=read_catalog(root)
    return rows,{row['id']:load_model_spec(row,root) for row in rows}
