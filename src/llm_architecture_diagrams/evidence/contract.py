"""Validate model-specific source identity and attach the evidence contract."""
from __future__ import annotations

import ast
import hashlib
import json
import re
from copy import deepcopy

FORWARD_SYMBOLS = {
    'modeling_llama.py': {'dense': 'LlamaMLP', 'gqa': 'LlamaAttention'},
    'modeling_qwen3.py': {'dense': 'Qwen3MLP', 'gqa': 'Qwen3Attention'},
    'modeling_deepseek_v3.py': {'dense': 'DeepseekV3MLP', 'moe': 'DeepseekV3MoE', 'mla': 'DeepseekV3Attention'},
    'modeling_nemotron_h.py': {'mamba': 'NemotronHMamba2Mixer', 'gqa': 'NemotronHAttention', 'moe': 'NemotronHMoE'},
}
CONFIG_FIELDS = {'hidden': 'hidden_size', 'layers': 'num_hidden_layers',
                 'vocab': 'vocab_size', 'context': 'max_position_embeddings'}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_source_links(value, replacements):
    if isinstance(value, list):
        for item in value:
            replace_source_links(item, replacements)
    elif isinstance(value, dict):
        url = value.get('url', '')
        base, separator, fragment = url.partition('#')
        if base in replacements:
            value['upstream_url'] = base
            value['url'] = replacements[base] + (separator+fragment if separator else '')
        for item in value.values():
            replace_source_links(item, replacements)


def forward_references(path, source, module_id):
    owner = FORWARD_SYMBOLS.get(path.name, {}).get(module_id)
    if not owner:
        return []
    tree=ast.parse(path.read_text())
    for cls in tree.body:
        if isinstance(cls,ast.ClassDef) and cls.name==owner:
            return [{'ref':f'{owner}.{method.name}','url':source['url'],
                     'start':method.lineno,'end':method.end_lineno,'sha256':digest(path)}
                    for method in cls.body if isinstance(method,ast.FunctionDef)
                    and method.name in ('__init__','forward')]
    return []


def checked_snapshot(root, record, slug):
    path=root/record['path']
    if not path.is_file() or digest(path)!=record['sha256']:
        raise ValueError(f'{slug}: snapshot identity mismatch for {record["path"]}')
    return path


def config_facts(spec, row, root, configuration):
    status=configuration['status']
    if status=='unavailable':
        return {'status':'unavailable','facts':[]}
    path=checked_snapshot(root,configuration,row['id'])
    config=json.loads(path.read_text())
    facts=[]
    text=config.get('text_config',{})
    for key,field in CONFIG_FIELDS.items():
        value=spec['main'].get(key)
        if value is None:
            continue
        if field in text and text[field]==value:
            location=f'text_config.{field}'
        elif field in config and config[field]==value:
            location=field
        else:
            location=None
        facts.append({'path':f'main.{key}','value':value,
                      'status':('config-verified' if status=='exact' else 'snapshot-matched') if location else 'unresolved',
                      'config_path':location})
    return {'status':status,'path':configuration['path'],'sha256':configuration['sha256'],
            'source_url':configuration['url'],'facts':facts}


def annotate_evidence(spec, row, root, record):
    """Attach explicit snapshot references without guessing a repository revision."""
    spec=deepcopy(spec)
    slug=row['id']
    overview=row['coverage']=='overview'
    snapshot=record.get('source_snapshot')
    source_path=checked_snapshot(root,snapshot,slug) if snapshot else None
    if source_path and (row.get('source_file')!=snapshot['path'] or row.get('source_sha256')!=snapshot['sha256']):
        raise ValueError(f'{slug}: model and source snapshot identities differ')
    for supplemental in record.get('supplemental_snapshots',[]):
        checked_snapshot(root,supplemental,slug)
    configuration=record['configuration']
    if configuration['status'] not in {'exact','adapted','unavailable'}:
        raise ValueError(f'{slug}: invalid configuration evidence status')
    replacements={}
    if configuration['status']!='unavailable':
        checked_snapshot(root,configuration,slug)
        source=next((s for s in spec['sources'] if 'config' in s['label'].lower()),None)
        if source is None:
            raise ValueError(f'{slug}: missing configuration source')
        old_url=source['url']
        source.update({key:value for key,value in configuration.items() if key not in {'path','status'}})
        if not overview:
            source['snapshot_path']=configuration['path']
        if old_url!=source['url']:
            replacements[old_url]=source['url']
    if source_path:
        for source in spec['sources']:
            url=source.get('url','')
            if '/blob/main/' in url and 'github.com/huggingface/transformers/' in url:
                replacements[url]=snapshot['url']
    replace_source_links(spec,replacements)
    if source_path:
        for item in spec['sources']:
            if item.get('url') == snapshot['url']:
                item['sha256'] = snapshot['sha256']
                item['snapshot_path'] = snapshot['path']
        source_lines = source_path.read_text().splitlines()
        symbols = {}
        for entry in ast.parse('\n'.join(source_lines)).body:
            if isinstance(entry, ast.FunctionDef):
                symbols[entry.name] = (entry.lineno, entry.end_lineno)
            if isinstance(entry, ast.ClassDef):
                for method in entry.body:
                    if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        symbols[f'{entry.name}.{method.name}'] = (method.lineno, method.end_lineno)
    source=spec['sources'][1] if not overview and len(spec['sources'])>1 else None
    scopes=record.get('module_scope',{})
    claims_by_module=record.get('claims',{})
    for module in spec['modules']:
        mid=module['id']
        if source_path and source and not module.get('evidence'):
            module['evidence']=forward_references(source_path,source,mid)
        scope=scopes.get(mid,'module' if module.get('evidence') else 'missing')
        if scope not in {'module','context','missing'} or (scope!='missing' and not module.get('evidence')):
            raise ValueError(f'{slug}/{mid}: invalid source evidence scope')
        module['evidence_scope']=scope
        module['available_level']=2 if overview else 3
        if mid in claims_by_module:
            node_ids={node['id'] for node in module['graph']['nodes']}
            for claim in claims_by_module[mid]:
                if not set(claim['targets'])<=node_ids:
                    raise ValueError(f'{slug}/{mid}: invalid claim target')
                if source_path:
                    cited=claim['evidence']
                    if cited['sha256']!=snapshot['sha256']:
                        raise ValueError(f'{slug}/{mid}: claim source identity differs')
                    start,end=cited['start'],cited['end']
                    if not 1<=start<=end<=len(source_lines):
                        raise ValueError(f'{slug}/{mid}: claim line range outside snapshot')
                    if cited.get('ref') and symbols.get(cited['ref'])!=(start,end):
                        raise ValueError(f'{slug}/{mid}: claim symbol and line range disagree')
            module['claims']=deepcopy(claims_by_module[mid])
    revisions=[{'url':s.get('url'),'status':'pinned' if re.search(r'/blob/[0-9a-f]{40}/',s.get('url','')) else 'reference-link'}
               for s in spec['sources']]
    spec['evidence_contract']={'version':1,'configuration':config_facts(spec,row,root,configuration),
                               'source_revisions':revisions,
                               'module_scope':{m['id']:m['evidence_scope'] for m in spec['modules']},
                               'scope':'Configuration matches and source navigation; module citations do not establish numerical equivalence.'}
    if snapshot:
        spec['evidence_contract']['source_snapshot']=deepcopy(snapshot)
    if record.get('supplemental_snapshots'):
        spec['evidence_contract']['supplemental_snapshots']=deepcopy(record['supplemental_snapshots'])
    return spec
