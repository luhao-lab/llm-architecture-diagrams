"""Publish the actual granularity and identity of architecture evidence."""
from __future__ import annotations

import ast
import hashlib
import json
import re
from copy import deepcopy
from pathlib import Path


REPOSITORY = 'https://github.com/luhao-lab/llm-architecture-diagrams'
# These reviewed source files and adapted configs already exist at this commit.
SNAPSHOT_REVISION = 'ec9fd15da16b732438520fad3acdf891c33ea282'

FORWARD_SYMBOLS = {
    'modeling_llama.py': {'dense': 'LlamaMLP', 'gqa': 'LlamaAttention'},
    'modeling_qwen3.py': {'dense': 'Qwen3MLP', 'gqa': 'Qwen3Attention'},
    'modeling_deepseek_v3.py': {'dense': 'DeepseekV3MLP', 'moe': 'DeepseekV3MoE', 'mla': 'DeepseekV3Attention'},
    'modeling_nemotron_h.py': {'mamba': 'NemotronHMamba2Mixer', 'gqa': 'NemotronHAttention', 'moe': 'NemotronHMoE'},
}

CONFIG_FIELDS = {'hidden': 'hidden_size', 'layers': 'num_hidden_layers',
                 'vocab': 'vocab_size', 'context': 'max_position_embeddings'}

# Reviewed node-level claims for Qwen4's distinctive text mechanisms. The
# line ranges refer to the checked-in source at SNAPSHOT_REVISION.
QWEN4_CLAIMS = {
    'gdn': [
        ('qkv_proj qkv_conv qkv_split', 526, 557, 'Fused QKV projection, causal convolution, then split and reshape.'),
        ('qkv', 404, 407, 'Repeat each Q/K head for its consecutive value heads.'),
        ('qk_norm', 414, 420, 'L2-normalize Q/K; scale Q by the square root of head dimension.'),
        ('ab_proj decay ab', 532, 561, 'Beta is sigmoid(b); log-decay is negative exp(A_log) times softplus(a + bias).'),
        ('delta', 424, 443, 'Initialize or read state, decay it, correct the value prediction, then read with Q.'),
        ('norm z mul', 111, 120, 'Normalize before applying the configured output-gate activation.'),
        ('out', 641, 648, 'Reshape gated value-head outputs and apply output projection.'),
    ],
    'qsa': [
        ('qproj qsplit', 1439, 1442, 'Split Q and gate within each head.'),
        ('q_norm q kv kv_split k_norm k_rope', 1444, 1449, 'Normalize Q and K, reshape V independently, and apply RoPE to Q/K.'),
        ('cache', 1451, 1452, 'Update the original token K/V cache.'),
        ('index_proj index_split index_q', 1325, 1333, 'Separate index Q/K projection and index Q normalization and RoPE.'),
        ('index_pool index_cache', 1335, 1353, 'Mean-pool groups, normalize pooled keys, use group-start RoPE, and retain cache/tail.'),
        ('index', 1355, 1359, 'ReLU of per-head scores summed across heads and scaled by the index width.'),
        ('select_top select', 1182, 1244, 'Select compression indices subject to the causal groups and tail.'),
        ('attn', 1462, 1483, 'Build the mask from selected indices and invoke attention with original K/V.'),
        ('sig mul o', 1485, 1488, 'Apply sigmoid gate to attention output before output projection.'),
    ],
    'hc': [
        ('norm mix_down mix_act mix_up mix_sig mix', 1509, 1515, 'Normalize, compute feature gates, and average gated streams.'),
        ('inject_lin inject', 1516, 1519, 'Injection weights are twice sigmoid of logits divided by stream count.'),
        ('op out', 1552, 1572, 'Apply attention or FFN and add the gated contribution to the prior streams.'),
    ],
    'ple': [
        ('shift xor hash ng', 855, 908, 'Build causal hashed n-gram indices and concatenate table lookups.'),
        ('k_lin k v qn q gate_dot gate_sqrt gate weighted', 977, 983, 'Project K/V, normalize stream queries and keys, scale and signed-root the dot product, then gate V.'),
        ('conv_norm conv delta', 984, 990, 'Normalize the gated values, apply optional padding mask and add the short causal convolution.'),
        ('sum', 1547, 1550, 'Apply PLE as a residual only when the layer has a PLE module.'),
    ],
    'moe': [
        ('r_logits r_softmax r_top r', 716, 725, 'Router projects, softmaxes, selects top-k, and conditionally renormalizes.'),
        ('dispatch expert_up expert_act expert_down exp', 680, 704, 'Dispatch and compute selected expert outputs, weighted by routing probabilities.'),
        ('shared_up shared_act shared_down', 662, 664, 'Shared expert uses gated MLP.'),
        ('shared_gate shared sum', 736, 747, 'Multiply the shared expert by its sigmoid gate, then add routed expert outputs.'),
    ],
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def immutable_link(path):
    return f'{REPOSITORY}/blob/{SNAPSHOT_REVISION}/{path}'


def replace_source_links(value, replacements):
    if isinstance(value, list):
        for item in value:
            replace_source_links(item, replacements)
    elif isinstance(value, dict):
        url = value.get('url', '')
        base, separator, fragment = url.partition('#')
        if base in replacements:
            linked = replacements[base]
            value['upstream_url'] = base
            value['url'] = linked + (separator+fragment if separator else '')
        for item in value.values():
            replace_source_links(item, replacements)


def forward_references(path, source, module_id):
    owner = FORWARD_SYMBOLS.get(path.name, {}).get(module_id)
    if not owner:
        return []
    tree = ast.parse(path.read_text())
    for cls in tree.body:
        if isinstance(cls, ast.ClassDef) and cls.name == owner:
            return [{'ref': f'{owner}.{method.name}', 'url': source['url'],
                     'start': method.lineno, 'end': method.end_lineno, 'sha256': digest(path)}
                    for method in cls.body if isinstance(method, ast.FunctionDef)
                    and method.name in ('__init__', 'forward')]
    return []


def config_facts(spec, row, root):
    relative = spec['sources'][0].get('snapshot_path',f'examples/configs/{row["id"]}.json')
    path = root/relative
    if not path.is_file():
        return {'status': 'unavailable', 'facts': []}
    config = json.loads(path.read_text())
    sha = digest(path)
    source = next((s for s in spec['sources'] if 'config' in s['label'].lower()), {})
    if row.get('coverage')=='overview' and source.get('sha256') and source['sha256']!=sha:
        raise ValueError(f'{row["id"]}: immutable configuration digest mismatch')
    # Overview configs are preserved byte-for-byte. Older full-atlas configs
    # contain adapter metadata and may have been normalized before storage.
    exact = source.get('sha256') == sha and not source.get('upstream_url')
    facts = []
    text = config.get('text_config', {})
    for key, field in CONFIG_FIELDS.items():
        value = spec['main'].get(key)
        if value is None:
            continue
        if field in text and text[field] == value:
            location = f'text_config.{field}'
        elif field in config and config[field] == value:
            location = field
        else:
            location = None
        facts.append({'path': f'main.{key}', 'value': value,
                      'status': ('config-verified' if exact else 'snapshot-matched') if location else 'unresolved',
                      'config_path': location})
    return {'status': 'exact' if exact else 'adapted', 'path': relative, 'sha256': sha,
            'source_url': source.get('url'), 'facts': facts}


def annotate_evidence(spec, row, root):
    """Keep citations and evidence status separate from mathematical claims."""
    spec = deepcopy(spec)
    overview = row.get('coverage') == 'overview'
    source_path = root/row['source_file'] if row.get('source_file') else None
    if source_path and digest(source_path)!=row.get('source_sha256'):
        raise ValueError(f'{row["id"]}: reference source digest mismatch')
    config_path = f'examples/configs/{row["id"]}.json'
    if not overview:
        raw_index=root/'examples/configs/raw/index.json'
        raw=json.loads(raw_index.read_text()).get(row['id']) if raw_index.is_file() else None
        if raw:
            if digest(root/raw['path'])!=raw['sha256']:
                raise ValueError(f'{row["id"]}: raw configuration digest mismatch')
            spec['sources'][0].update(url=raw['url'],sha256=raw['sha256'],snapshot_path=raw['path'])
        replacements = {}
        for source in spec['sources']:
            url = source.get('url', '')
            if '/blob/main/' in url and 'github.com/huggingface/transformers/' in url and source_path:
                replacements[url] = immutable_link(row['source_file'])
            elif source is spec['sources'][0] and not raw and (root/config_path).is_file():
                replacements[url] = immutable_link(config_path)
                source['upstream_sha256'] = source.get('sha256')
                source['sha256'] = digest(root/config_path)
                source['label'] = 'Reviewed config snapshot'
        replace_source_links(spec, replacements)
    source = spec['sources'][1] if not overview and len(spec['sources']) > 1 else None
    module_rows = {m['id']: m for m in row.get('modules', [])}
    for module in spec['modules']:
        if source_path and source and not module.get('evidence'):
            module['evidence'] = forward_references(source_path, source, module['id'])
        references = module.get('evidence', [])
        if not references:
            scope = 'missing'
        elif overview and not module_rows.get(module['id'], {}).get('evidence'):
            scope = 'context'
        else:
            scope = 'module'
        module['evidence_scope'] = scope
        module['available_level'] = 2 if overview else 3
        if row['id'] == 'qwen4_35b_a3b' and source_path:
            node_ids={node['id'] for node in module['graph']['nodes']}
            claims=[]
            for targets, start, end, statement in QWEN4_CLAIMS.get(module['id'], []):
                targets=targets.split()
                if not set(targets)<=node_ids:
                    raise ValueError(f"Invalid evidence node in {module['id']}: {targets}")
                claims.append({'targets':targets, 'statement':statement, 'status':'source-verified',
                               'evidence':{'url':immutable_link(row['source_file']), 'start':start,
                                           'end':end, 'sha256':digest(source_path)}})
            if claims:
                module['claims']=claims
    revisions=[{'url':s.get('url'), 'status':'pinned' if re.search(r'/blob/[0-9a-f]{40}/',s.get('url','')) else 'reference-link'}
               for s in spec['sources']]
    spec['evidence_contract'] = {'version': 1, 'configuration': config_facts(spec, row, root), 'source_revisions':revisions,
                                 'module_scope': {m['id']: m['evidence_scope'] for m in spec['modules']},
                                 'scope': 'Configuration matches and source navigation; module citations do not establish numerical equivalence.'}
    return spec
