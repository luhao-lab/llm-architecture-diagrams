"""Compact, source-backed model-card fields for the atlas."""
from __future__ import annotations

import json
import re
from collections import Counter

from llm_architecture_diagrams.paths import ROOT


def number(value):
    return f'{value:,}' if isinstance(value, int) else str(value)


def compact_context(value):
    if isinstance(value, int):
        for divisor, suffix in ((2**20, 'M'), (2**10, 'K')):
            if value >= divisor and value % divisor == 0:
                return f'{value // divisor}{suffix}'
    return number(value) if value else '—'


def metrics(item, main):
    """Keep published parameter qualifiers, including phase-specific active sizes."""
    parameters, *extra = (item.get('parameters') or '—').split(' · ')
    parameters_zh, *extra_zh = (item.get('parameters_zh') or parameters).split(' · ')
    fields = []
    phased = re.fullmatch(r'(.+) backbone / official (\S+) prefill / (\S+) decode active', parameters)
    active = re.fullmatch(r'(.+) / (\S+) active(.*)', parameters)
    supplemental = ' · '.join(extra)
    supplemental_zh = ' · '.join(extra_zh)
    if phased:
        backbone, prefill, decode = phased.groups()
        fields.extend([
            ('Backbone parameters', backbone, backbone, supplemental, supplemental_zh),
            ('Active parameters', f'{prefill} / {decode}', f'{prefill} / {decode}',
             'Official · Prefill / Decode', '官方披露 · Prefill / Decode'),
        ])
    elif active:
        total, size, qualifier = active.groups()
        total_zh = parameters_zh.split(' / ', 1)[0]
        fields.extend([
            ('Parameters', total, total_zh, supplemental, supplemental_zh),
            ('Active parameters', size, size, qualifier.strip(), qualifier.strip()),
        ])
    else:
        fields.append(('Parameters', parameters, parameters_zh, supplemental, supplemental_zh))
    context = item.get('context_display') or compact_context(main.get('context'))
    fields.extend((label, value, value, '', '') for label, value in (
        ('Layers / blocks', number(main.get('layers') or '—')),
        ('Hidden size', number(main.get('hidden') or '—')),
        ('Reported context' if 'report' in str(item.get('context_display', '')) else 'Configured context', context),
        ('Vocabulary size', number(main.get('vocab') or '—')),
    ))
    return fields


def reviewed_config(spec):
    configuration = spec.get('evidence_contract', {}).get('configuration', {})
    if configuration.get('status') not in {'exact', 'adapted'} or not configuration.get('path'):
        return {}
    path = ROOT / configuration['path']
    if not path.is_file():
        return {}
    config = json.loads(path.read_text(encoding='utf-8'))
    return config.get('text_config', config)


def dimension(value, label):
    if value == 1 and label == 'Layers':
        label = 'Layer'
    return f'{number(value)} {label}' if value is not None else None


def brief_module(module, config, include_layers=False):
    """Select architecture-defining dimensions from the declared operator contract."""
    cost = module.get('cost') or {}
    kind = module['kind']
    operator = cost.get('kind')
    fields = []
    if kind == 'attention':
        heads = cost.get('heads')
        kv_heads = 1 if operator == 'shared_mqa' else cost.get('kv_heads')
        if heads is not None and kv_heads is not None:
            fields.append(f'{heads} Q / {kv_heads} KV Heads')
        else:
            fields.append(dimension(heads, 'Q Heads'))
        if operator == 'mla':
            fields.append(dimension(cost.get('kvrank'), 'KV latent dim'))
        else:
            fields.append(dimension(cost.get('head_dim'), 'Head Dim'))
    elif kind == 'expert':
        experts = cost.get('experts')
        shared = config.get('n_shared_experts', config.get('num_shared_experts'))
        if shared is None and any(node.get('label', '').startswith('Shared expert ') or
                                  node.get('label') == 'Shared expert'
                                  for node in module.get('graph', {}).get('nodes', [])):
            shared = 1
        if experts is not None:
            fields.append(f'{experts} + {shared} Experts' if
                          isinstance(shared, int) and shared > 0 and cost.get('shared_width') and
                          cost.get('shared_branch') != 'dense' else f'{experts} Experts')
        if cost.get('topk') is not None:
            fields.append(f'Top-{cost["topk"]}')
        fields.append(dimension(cost.get('width'), 'Expert Dim'))
    elif kind == 'dense':
        fields.append(dimension(cost.get('width'), 'FFN Dim'))
    elif operator == 'gdn':
        if cost.get('key_heads') is not None and cost.get('value_heads') is not None:
            fields.append(f'{cost["key_heads"]} K / {cost["value_heads"]} V Heads')
        if cost.get('key_dim') is not None and cost.get('value_dim') is not None:
            fields.append(f'{cost["key_dim"]} / {cost["value_dim"]} Head Dim')
    elif operator in {'kda', 'mamba'}:
        fields.extend((dimension(cost.get('heads'), 'Heads'), dimension(cost.get('head_dim'), 'Head Dim')))
        if operator == 'mamba':
            fields.append(dimension(cost.get('state_size'), 'State Dim'))
    elif operator in {'mhc', 'ihc', 'residual_streams'}:
        fields.append(dimension(cost.get('streams'), 'Residual Streams'))
    elif operator == 'inkling_attnres':
        fields.append(dimension(cost.get('block_size'), 'Layers / Block'))
    elif module['id'] == 'engram':
        fields.append(dimension(cost.get('layers'), 'Layers'))
        if config.get('engram_max_ngram_size'):
            fields.append(f'2–{config["engram_max_ngram_size"]} Gram')
    elif module['id'] == 'ple':
        fields.append(dimension(cost.get('layers'), 'Layers'))
        fields.append(dimension(cost.get('embedding_dim') or cost.get('width'), 'Embedding Dim'))
    elif operator == 'short_conv':
        fields.append(dimension(cost.get('kernel'), 'Kernel'))
    fields = [field for field in fields if field]
    if include_layers:
        count = cost.get('parameter_layers', cost.get('layers'))
        if isinstance(count, int):
            fields.append(dimension(count, 'Weight layers' if 'parameter_layers' in cost else 'Layers'))
    return ' · '.join(fields) or module.get('count') or ''


def components(spec):
    """Group actual mechanisms rather than inventing the same six modules for every model."""
    main = spec['main']
    execution = main.get('execution', {})
    nodes = {node['id']: node for node in main.get('graph', {}).get('nodes', [])}
    config = reviewed_config(spec)
    groups = {key: [] for key in ('backbone', 'attention', 'ffn', 'recurrent', 'residual', 'memory', 'output')}
    unit = execution.get('unit', '')
    if 'encoder' in nodes and 'decoder' in nodes:
        encoder = re.search(r'(\d+) layers', nodes['encoder']['label'])
        decoder = re.search(r'(\d+) layers', nodes['decoder']['label'])
        detail = (f'{encoder[1]} Encoder + {decoder[1]} Decoder' if encoder and decoder
                  else f'{nodes["encoder"]["label"]} · {nodes["decoder"]["label"]}')
        groups['backbone'].append(('Causal Encoder–Decoder',
                                   detail, None))
    elif execution.get('parameter_sharing'):
        groups['backbone'].append(('Shared Loop',
                                   f'{execution["independent_parameter_layers"]} parameter layers · {execution["executed_layers"]} execution layers', None))
    else:
        motif = execution.get('motif', {})
        if isinstance(motif, dict) and motif.get('runs'):
            pattern = ' + '.join(f'{run["count"]} {run["label"]}' for run in motif['runs'])
            detail = f'{pattern} × {motif["repeats"]}'
        elif execution.get('layer_types'):
            counts = Counter(execution['layer_types'])
            detail = ' · '.join(f'{count} {name.replace("_", " ")}' for name, count in counts.items()) if len(counts) > 1 else ''
        else:
            detail = main.get('schedule', ['', ''])[1] if len(main.get('schedule', [])) > 1 else ''
        title = 'Decoder-only' if main['kind'] == 'decoder' or 'decoder' in unit else 'Text backbone'
        groups['backbone'].append((title, detail, None))
    modules = spec.get('modules', [])
    for module in modules:
        kind = module['kind']
        module_id = module['id']
        if module_id in {'engram', 'ple'} or kind in {'embedding', 'memory'}:
            category = 'memory'
        elif module_id in {'mhc', 'ihc', 'hc', 'attnres', 'residual_gate'}:
            category = 'residual'
        elif kind == 'attention':
            category = 'attention'
        elif kind == 'recurrent':
            category = 'recurrent'
        elif kind in {'dense', 'expert'}:
            category = 'ffn'
        else:
            continue
        include_layers = kind in {'attention', 'recurrent', 'dense', 'expert'} and (
            len([m for m in modules if m['kind'] == kind]) > 1 or
            (module.get('cost') or {}).get('layers') != main.get('layers'))
        title = module.get('short_title') or module['title']
        detail = brief_module(module, config, include_layers)
        groups[category].append((title, detail, module_id))
    # A report-only overview may disclose a compact layer recipe but omit operator costs.
    for category, key in (('attention', 'attention'), ('ffn', 'ffn')):
        if len(groups[category]) == 1 and not groups[category][0][1]:
            title, _, module_id = groups[category][0]
            summary = main.get(key, {}).get('sub') or nodes.get(key, {}).get('sub', '')
            groups[category][0] = (title, summary, module_id)
    tied = main.get('tied_embeddings', execution.get('embedding_head_shared'))
    if 'head' in nodes or main['kind'] == 'decoder':
        norm = next((node['label'].replace('Final ', '') for node in nodes.values()
                     if node.get('label', '').startswith('Final ') and 'Norm' in node['label']), '')
        title = f'{norm} + LM Head' if norm else 'LM Head'
        detail = 'Tied embeddings' if tied is True else 'Untied embeddings' if tied is False else ''
        groups['output'].append((title, detail, None))
    labels = {'backbone': 'Backbone', 'attention': 'Attention', 'ffn': 'Feed Forward',
              'recurrent': 'Recurrent / state', 'residual': 'Residual', 'memory': 'Memory',
              'output': 'Output'}
    return [(category, labels[category], entries) for category, entries in groups.items() if entries]
