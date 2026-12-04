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


# Directly configured operator dimensions. Derived dimensions (such as the
# total shared-expert width or number of recurrent layers) are reviewed via
# adapter replay or the explicit specification rather than guessed aliases.
COST_FIELDS = {
    'shared_mqa': {'heads':('num_attention_heads',),'head_dim':('head_dim',),'qrank':('q_lora_rank',),'output_groups':('o_groups',),'output_rank':('o_lora_rank',),'window':('sliding_window',),'index_topk':('index_topk',)},
    'kv_compressor': {'head_dim':('head_dim',)},
    'engram': {'streams':('hc_mult',),'embedding_dim':('engram_head_dim',)},
    'v41_indexer': {'qrank':('q_lora_rank',),'index_heads':('index_n_heads',),'index_head_dim':('index_head_dim',),'main_head_dim':('head_dim',),'topk':('index_topk',)},
    'v4_indexer': {'qrank':('q_lora_rank',),'index_heads':('index_n_heads',),'index_head_dim':('index_head_dim',),'topk':('index_topk',)},
    'ihc': {'streams': ('hc_mult',)},
    'mhc': {'streams': ('hc_mult',), 'sinkhorn_steps': ('hc_sinkhorn_iters',)},
    'compressed_dsa_indexer': {'qrank': ('q_lora_rank',), 'index_heads': ('index_n_heads',), 'index_head_dim': ('index_head_dim',), 'group_size': ('index_kpool',)},
    'inkling_attention': {'heads': ('num_attention_heads',), 'kv_heads': ('num_key_value_heads',), 'head_dim': ('head_dim',), 'rel_dim': ('d_rel',), 'kernel': ('sconv_kernel_size',)},
    'inkling_postconv': {'kernel': ('sconv_kernel_size',)},
    'inkling_attnres': {'block_size': ('n_layers_per_attn_res_block',)},
    'gqa': {'heads': ('num_attention_heads',), 'kv_heads': ('num_key_value_heads',),
            'head_dim': ('head_dim',)},
    'grouped_index_attention': {'heads': ('num_attention_heads',), 'kv_heads': ('num_key_value_heads',),
                                'head_dim': ('head_dim',), 'index_heads': ('indexer_n_heads',),
                                'index_head_dim': ('indexer_head_dim',), 'group_size': ('indexer_compress_ratio',)},
    'gdn': {'key_heads': ('linear_num_key_heads',), 'value_heads': ('linear_num_value_heads',),
            'key_dim': ('linear_key_head_dim',), 'value_dim': ('linear_value_head_dim',), 'kernel': ('linear_conv_kernel_dim',)},
    'ffn': {'width': ('intermediate_size',)},
    'moe': {'experts': ('num_experts', 'n_routed_experts', 'num_local_experts'),
            'topk': ('num_experts_per_tok', 'top_k_experts'), 'width': ('moe_intermediate_size', 'expert_intermediate_size')},
    'residual_streams': {'streams': ('hc_count',), 'bottleneck': ('hc_lowrank',)},
    'ngram_embedding': {'embedding_dim': ('ple_embed_dim',), 'kernel': ('ple_conv_kernel_size',)},
    'per_layer_embedding': {'width': ('hidden_size_per_layer_input',), 'table_rows': ('vocab_size_per_layer_input',)},
    'mamba': {'heads': ('mamba_num_heads',), 'head_dim': ('mamba_head_dim',),
              'groups': ('n_groups',), 'state_size': ('ssm_state_size',), 'kernel': ('conv_kernel',)},
    'mla': {'heads': ('num_attention_heads',), 'qrank': ('q_lora_rank',), 'kvrank': ('kv_lora_rank',),
            'nope': ('qk_nope_head_dim',), 'rope': ('qk_rope_head_dim',), 'value_dim': ('v_head_dim',)},
    'dsa_indexer': {'index_heads': ('index_n_heads',), 'index_head_dim': ('index_head_dim',)},
}


def operator_facts(spec, raw, status):
    text_key = next((key for key in ('text_config','llm_config') if key in raw),None)
    config = raw[text_key] if text_key else raw
    prefix = text_key+'.' if text_key else ''
    model_kind=config.get('model_type',raw.get('model_type'))
    facts = []
    for module in spec['modules']:
        cost = module.get('cost', {})
        fields = dict(COST_FIELDS.get(cost.get('kind'), {}))
        fields['hidden'] = ('hidden_size',)
        if cost.get('kind') == 'moe':
            if cost.get('heterogeneous'):
                fields.pop('experts', None); fields.pop('topk', None); fields.pop('width', None)
            fields['shared_width'] = ('shared_expert_intermediate_size', 'moe_shared_expert_intermediate_size')
            if config.get('model_type') in {'gemma4_text','llama4_text'}:
                fields['shared_width'] = ('intermediate_size',)
            if config.get('model_type')=='llama4_text':
                fields['width']=('intermediate_size',)
            if config.get('model_type')=='ergo':
                fields['shared_width']=('shared_intermediate_size',)
            if 'latent_dim' in cost:
                fields['latent_dim']=('moe_latent_size',)
        if cost.get('kind')=='ffn' and config.get('model_type')=='llama4_text':
            fields['width']=('intermediate_size_mlp',)
        if cost.get('kind')=='ffn' and config.get('model_type')=='ergo':
            fields['width']=('first_dense_intermediate_size',)
        if model_kind in {'inkling2','inkling2_text','inkling2_loop_text'}:
            if cost.get('kind')=='moe':fields['width']=('intermediate_size',)
            if cost.get('kind')=='inkling_attention' and module['id']=='local_gqa':
                fields.update(heads=('swa_num_attention_heads',),kv_heads=('swa_num_key_value_heads',),head_dim=('swa_head_dim',))
        if model_kind=='glm5_next_text' and cost.get('kind')=='moe':
            fields['width']=('moe_intermediate_size',)
        if model_kind=='ernie5_5_moe' and cost.get('kind')=='mla':
            fields.update(heads=('hybrid_mla_num_attention_heads',),qrank=('hybrid_mla_q_lora_rank',),kvrank=('hybrid_mla_kv_lora_rank',),nope=('hybrid_mla_qk_nope_head_dim',),rope=('hybrid_mla_qk_rope_head_dim',),value_dim=('hybrid_mla_v_head_dim',))
        if model_kind=='kimi_linear' and cost.get('kind')=='moe':fields['topk']=('num_experts_per_token',)
        if model_kind=='minimax_m3_vl':
            if cost.get('kind')=='ffn':fields['width']=('dense_intermediate_size',)
            if cost.get('kind')=='moe':
                fields['width']=('intermediate_size',)
                fields['shared_width']=('shared_intermediate_size',)
        if module['id']=='global_gqa' and (model_kind or '').startswith('gemma'):
            if config.get('attention_k_eq_v') and config.get('num_global_key_value_heads') is not None:
                fields['kv_heads']=('num_global_key_value_heads',)
            fields['head_dim']=('global_head_dim',)
        if model_kind=='mimo_v2' and cost.get('kind')=='gqa':
            swa='swa_' if module['id']=='local_gqa' else ''
            fields.update(heads=(swa+'num_attention_heads',),kv_heads=(swa+'num_key_value_heads',),
                          head_dim=(swa+'head_dim',),value_dim=(swa+'v_head_dim',))
        for key, aliases in fields.items():
            if key not in cost:
                continue
            configured = [(field, config[field]) for field in aliases if field in config]
            if not configured:
                continue
            matches = [field for field, value in configured if value == cost[key]]
            facts.append({'path': f'modules.{module["id"]}.cost.{key}', 'value': cost[key],
                          'status': ('config-verified' if status == 'exact' else 'snapshot-matched') if matches else 'unresolved',
                          'config_path': prefix + matches[0] if matches else None})
        derived = []
        layer_types = config.get('layer_types', [])
        if layer_types and set(layer_types) <= {'linear_attention', 'full_attention'} and raw.get('model_type')!='sensenova_loop':
            kind = cost.get('kind')
            layer_type = 'linear_attention' if kind == 'gdn' else 'full_attention' if kind in {'gqa', 'grouped_index_attention'} else None
            if layer_type:
                derived.append(('layers', layer_types.count(layer_type), 'layer_types', f'count({layer_type})'))
        if layer_types and module['id'] in {'local_gqa','global_gqa'}:
            layer_type='sliding_attention' if module['id']=='local_gqa' else 'full_attention'
            derived.append(('layers',layer_types.count(layer_type),'layer_types',f'count({layer_type})'))
        if model_kind=='kimi_linear':
            linear=config['linear_attn_config'];l=config['num_hidden_layers'];first=config['first_k_dense_replace']
            if cost.get('kind')=='kda':
                derived.extend([('layers',len(linear['kda_layers']),'linear_attn_config.kda_layers','count KDA layers'),('heads',linear['num_heads'],'linear_attn_config.num_heads','KDA head count'),('head_dim',linear['head_dim'],'linear_attn_config.head_dim','KDA head width'),('kernel',linear['short_conv_kernel_size'],'linear_attn_config.short_conv_kernel_size','short convolution')])
            if cost.get('kind')=='mla':derived.append(('layers',len(linear['full_attn_layers']),'linear_attn_config.full_attn_layers','count MLA layers'))
            if cost.get('kind') in {'moe','ffn'}:derived.append(('layers',l-first if cost['kind']=='moe' else first,'first_k_dense_replace','count FFN types'))
        if raw.get('model_type')=='sensenova_loop':
            loop=raw['loop_settings'];mhc=raw['mhc'];l=config['num_hidden_layers'];start,end,repeat=(loop[k] for k in ('start','end','eval_count'))
            order=list(range(start))+list(range(start,end))*repeat+list(range(end,l))
            if cost.get('kind') in {'gdn','gqa'}:
                typ='linear_attention' if cost['kind']=='gdn' else 'full_attention'
                derived.extend([('layers',sum(layer_types[i]==typ for i in order),'layer_types','count executed visits'),('parameter_layers',layer_types.count(typ),'layer_types','count physical layers')])
            if cost.get('kind')=='ffn':derived.extend([('layers',len(order),'num_hidden_layers','count executed visits'),('parameter_layers',l,'num_hidden_layers','count physical layers')])
            if cost.get('kind')=='mhc':derived.extend([('layers',2*(end-start)*repeat,'num_hidden_layers','two wrappers per core visit'),('parameter_layers',2*(end-start),'num_hidden_layers','two wrappers per physical core layer'),('streams',mhc['streams'],'num_hidden_layers','top-level mhc.streams')])
        if model_kind=='ernie5_5_moe':
            l=config['num_hidden_layers'];ratios=config['compress_ratios'][:l];kind=cost.get('kind')
            if kind in {'shared_mqa','kv_compressor','mla','dsa_indexer'}:
                derived.append(('layers',ratios.count(128) if kind in {'shared_mqa','kv_compressor'} else ratios.count(-2),'compress_ratios','count exact target-layer ratios'))
            if kind=='mla':derived.append(('topk',config['index_topk']+config['sliding_window'],'index_topk','older Top-K + local window'))
            if kind=='mhc':derived.append(('layers',2*l,'num_hidden_layers','two wrappers per layer'))
            if kind in {'moe','ffn'}:derived.append(('layers',l-config['first_k_dense_replace'] if kind=='moe' else config['first_k_dense_replace'],'first_k_dense_replace','count decoder FFN types'))
        if model_kind=='deepseek_v4':
            from collections import Counter
            counts=Counter(config['compress_ratios'][:config['num_hidden_layers']])
            if cost.get('kind')=='shared_mqa':derived.append(('layer_groups',[{'layers':n,'ratio':r,'compressed':bool(r)} for r,n in sorted(counts.items())],'compress_ratios','count exact text-layer ratios'))
            if cost.get('kind')=='kv_compressor':derived.append(('layer_groups',[{'layers':n,'ratio':r,'coff':2 if r==4 else 1} for r,n in sorted(counts.items()) if r],'compress_ratios','complete compressed layers and overlap widths'))
            if cost.get('kind')=='v4_indexer':derived.append(('layers',counts[4],'compress_ratios','count ratio-4 layers'))
            if cost.get('kind')=='mhc':derived.append(('layers',2*config['num_hidden_layers'],'num_hidden_layers','two wrappers per layer'))
        if model_kind=='deepseek_v41_text':
            from collections import Counter
            l=config['num_hidden_layers'];ratios=config['compress_ratios'][:l];kv=config['kv_source_layer_ids'];idx=config['index_source_layer_ids']
            counts=Counter(ratios)
            if cost.get('kind')=='shared_mqa':derived.append(('layer_groups',[{'layers':n,'ratio':r,'compressed':bool(r),'indexed':bool(r)} for r,n in sorted(counts.items())],'compress_ratios','count exact local/global modes'))
            if cost.get('kind')=='kv_compressor':
                derived.append(('layer_groups',[{'layers':n,'ratio':r,'coff':1,'projections':1 if r==1 else 2} for r,n in sorted(Counter(ratios[i] for i in kv).items())],'kv_source_layer_ids','global bank owners by ratio'))
            if cost.get('kind')=='v41_indexer':
                groups=Counter((ratios[i],i in kv) for i in idx)
                derived.append(('layer_groups',[{'layers':n,'ratio':r,'owns_k':own,'candidate_source':r==1 and own,'uses_candidates':r==1 and not own} for (r,own),n in sorted(groups.items())],'index_source_layer_ids','index sources and key ownership'))
            if cost.get('kind')=='mhc':derived.append(('layers',2*l,'num_hidden_layers','two wrappers per layer'))
            if cost.get('kind')=='engram':derived.extend([('layers',len(config['engram_layer_ids']),'engram_layer_ids','count memory layers'),('hash_columns',(config['engram_max_ngram_size']-1)*config['engram_n_heads'],'engram_max_ngram_size','n-gram sizes × heads'),('table_rows',sum(config['engram_num_embeddings']),'engram_num_embeddings','sum independent table rows')])
        if model_kind=='bailing_hybrid':
            l,group,first=config['num_hidden_layers'],config['layer_group_size'],config['first_k_dense_replace']
            full=sum((i+1)%group==0 or i>=l//group*group for i in range(l))
            if cost.get('kind')=='kda':
                derived.extend([('layers',l-full,'layer_group_size','count KDA layers'),('heads',config['num_attention_heads'],'num_attention_heads','direct KDA heads'),('head_dim',config['head_dim'],'head_dim','direct KDA dimensions'),('kernel',config['short_conv_kernel_size'],'short_conv_kernel_size','direct kernel width')])
            if cost.get('kind')=='mla':derived.append(('layers',full,'layer_group_size','count periodic MLA layers'))
            if cost.get('kind') in {'moe','ffn'}:derived.append(('layers',l-first if cost['kind']=='moe' else first,'first_k_dense_replace','count decoder FFN types'))
        if model_kind=='hy_v4':
            if cost.get('kind')=='ihc':derived.append(('layers',2*config['num_hidden_layers'],'num_hidden_layers','two sublayer wrappers per layer'))
            if cost.get('kind')=='dsa_indexer':derived.append(('layers',config['indexer_types'].count('full'),'indexer_types','count independent indexers'))
            if cost.get('kind') in {'moe','ffn'}:derived.append(('layers',config['mlp_layer_types'].count('sparse' if cost['kind']=='moe' else 'dense'),'mlp_layer_types','count matching feedforward'))
        if model_kind=='nemotron_h_puzzle' and cost.get('heterogeneous'):
            from collections import Counter
            groups=Counter((b['n_routed_experts'],b['num_experts_per_tok'],b['moe_intermediate_size']) for b in config['block_configs'] if b['block_type']=='moe')
            expected=[{'layers':v,'experts':n,'topk':k,'width':w} for (n,k,w),v in sorted(groups.items())]
            derived.append(('layer_groups',expected,'block_configs','group exact per-block overrides'))
        if model_kind in {'inkling2','inkling2_text','inkling2_loop_text'}:
            l=config['num_hidden_layers']; loop=config.get('loop_config',{}); start=loop.get('core_start',0); end=loop.get('core_end',l); passes=loop.get('num_passes',1)
            order=list(range(start))+list(range(start,end))*passes+list(range(end,l))
            if cost.get('kind')=='inkling_attention':
                local=set(config['local_layer_ids']); owned=sum((i in local)==(module['id']=='local_gqa') for i in range(l)); visits=sum((i in local)==(module['id']=='local_gqa') for i in order)
                derived.extend([('parameter_layers',owned,'local_layer_ids','count unique layers'),('layers',visits,'local_layer_ids','count executed visits')])
            if cost.get('kind') in {'inkling_postconv','inkling_attnres','moe'}:
                derived.extend([('parameter_layers',l,'num_hidden_layers','unique layers'),('layers',len(order),'num_hidden_layers','executed layer order')])
            if cost.get('kind')=='inkling_loop_message':
                derived.extend([('parameter_layers',end-start,'loop_config','core_end − core_start'),('layers',(end-start)*(passes-1),'loop_config','core layers × extra passes'),('rank',loop['gate_rank'],'loop_config.gate_rank','gate rank')])
        if model_kind=='glm5_next_text':
            kda_count=config['layer_types'].count('linear_attention'); full=config['num_hidden_layers']-kda_count
            if cost.get('kind')=='kda':
                nested=config['linear_attn_config']
                derived.extend([('layers',kda_count,'layer_types','count(linear_attention)'),('heads',nested['num_heads'],'linear_attn_config.num_heads','configuration alias'),('head_dim',nested['head_dim'],'linear_attn_config.head_dim','configuration alias'),('kernel',nested['short_conv_kernel_size'],'linear_attn_config.short_conv_kernel_size','configuration alias')])
            if cost.get('kind') in {'compressed_dsa_indexer','mla'}:
                derived.extend([('layers',full,'layer_types','count(indexed layers)'),('topk_groups',config['index_topk']//config['index_kpool'],'index_topk','index_topk / index_kpool')])
            if cost.get('kind')=='mhc':derived.append(('layers',2*config['num_hidden_layers'],'num_hidden_layers','two wrappers per decoder layer'))
            if cost.get('kind') in {'moe','ffn'}:
                expected=config['mlp_layer_types'].count('sparse' if cost['kind']=='moe' else 'dense')
                derived.append(('layers',expected,'mlp_layer_types','count matching feedforward'))
        if model_kind=='mimo_v2' and module['id'] in {'local_gqa','global_gqa'}:
            flag=1 if module['id']=='local_gqa' else 0
            derived.append(('layers',config['hybrid_layer_pattern'].count(flag),'hybrid_layer_pattern',f'count({flag})'))
        if model_kind=='mistral_large4_text' and cost.get('kind')=='dsa_indexer':
            derived.append(('layers',config['indexer_types'].count('full'),'indexer_types','count(full)'))
        blocks=config.get('layers_block_type',[])
        if blocks:
            names={'mamba':{'mamba','linear_attention'},'gqa':{'attention','full_attention'},'moe':{'moe'}}
            if cost.get('kind') in names:
                derived.append(('layers',sum(x in names[cost['kind']] for x in blocks),'layers_block_type',f'count({cost["kind"]} blocks)'))
        if config.get('model_type')=='llama4_text':
            if cost.get('kind')=='moe':
                derived.append(('layers',len(config['moe_layers']),'moe_layers','len(moe_layers)'))
            if cost.get('kind')=='ffn':
                derived.append(('layers',config['num_hidden_layers']-len(config['moe_layers']),'moe_layers','num_hidden_layers − len(moe_layers)'))
        if cost.get('kind') == 'grouped_index_attention' and all(field in config for field in ('indexer_budget', 'indexer_compress_ratio')):
            derived.append(('topk_groups', config['indexer_budget']//config['indexer_compress_ratio'],
                            'indexer_budget', 'indexer_budget / indexer_compress_ratio'))
        if cost.get('kind') == 'ngram_embedding' and 'ple_layer_ids' in config:
            derived.append(('layers', len(config['ple_layer_ids']), 'ple_layer_ids', 'len(ple_layer_ids)'))
        if cost.get('kind') == 'residual_streams' and 'hc_count' in config:
            derived.append(('layers', 2*config['num_hidden_layers'], 'num_hidden_layers', '2 sublayers per decoder layer'))
        if model_kind=='minimax_m3_vl' and cost.get('kind')=='block_indexer':
            sparse=config['sparse_attention_config']
            for key,field in [('index_heads','sparse_num_index_heads'),('index_head_dim','sparse_index_dim'),
                              ('block_size','sparse_block_size'),('topk_blocks','sparse_topk_blocks')]:
                derived.append((key,sparse[field],'sparse_attention_config.'+field,'configuration alias'))
            derived.append(('layers',sum(sparse['sparse_attention_freq']),'sparse_attention_config.sparse_attention_freq','sum(flags)'))
        for key, expected, field, derivation in derived:
            if key in cost:
                facts.append({'path': f'modules.{module["id"]}.cost.{key}', 'value': cost[key],
                              'status': ('config-verified' if status == 'exact' else 'snapshot-matched') if expected == cost[key] else 'unresolved',
                              'config_path': prefix + field, 'derivation': derivation})
    return facts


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
    if record.get('license_path'):
        license_path=root/record['license_path']
        if not license_path.is_file() or digest(license_path)!=record['license_sha256']:
            raise ValueError(f'{slug}: upstream license identity mismatch')
    return path


def config_facts(spec, row, root, configuration):
    status=configuration['status']
    if status=='unavailable':
        return {'status':'unavailable','facts':[]}
    path=checked_snapshot(root,configuration,row['id'])
    config=json.loads(path.read_text())
    facts=[]
    text_key=next((key for key in ('text_config','llm_config') if key in config),None)
    text=config[text_key] if text_key else {}
    for key,field in CONFIG_FIELDS.items():
        value=spec['main'].get(key)
        if value is None:
            continue
        if field in text and text[field]==value:
            location=f'{text_key}.{field}'
        elif field in config and config[field]==value:
            location=field
        elif key=='context' and (text or config).get('model_max_length')==value:
            location=(text_key+'.' if text_key else '')+'model_max_length'
        elif key=='layers' and len((text or config).get('layers_block_type',[]))==value:
            location=(text_key+'.' if text_key else '')+'layers_block_type'
        else:
            location=None
        facts.append({'path':f'main.{key}','value':value,
                      'status':('config-verified' if status=='exact' else 'snapshot-matched') if location else 'unresolved',
                      'config_path':location})
    if row['coverage']=='full':
        if 'logits_vocab' in spec['main']:
            value=spec['main']['logits_vocab']; location=(text_key+'.' if text_key else '')+'unpadded_vocab_size'
            facts.append({'path':'main.logits_vocab','value':value,'status':('config-verified' if status=='exact' else 'snapshot-matched') if (text or config).get('unpadded_vocab_size')==value else 'unresolved','config_path':location})
        facts.extend(operator_facts(spec,config,status))
        unresolved = [fact['path'] for fact in facts if fact['status']=='unresolved']
        if unresolved:
            raise ValueError(f'{row["id"]}: config facts disagree: {", ".join(unresolved)}')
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
    source_indexes = {}
    if source_path:
        # A wrapper can delegate individual mechanisms to another pinned file.
        for entry in [snapshot]+record.get('supplemental_snapshots',[]):
            path=checked_snapshot(root,entry,slug)
            for item in spec['sources']:
                if item.get('url') == entry['url']:
                    item['sha256'] = entry['sha256']
                    item['snapshot_path'] = entry['path']
            if path.suffix != '.py':
                continue
            source_lines=path.read_text().splitlines()
            symbols={}
            for symbol in ast.parse('\n'.join(source_lines)).body:
                if isinstance(symbol, ast.FunctionDef):
                    symbols[symbol.name]=(symbol.lineno,symbol.end_lineno)
                if isinstance(symbol, ast.ClassDef):
                    for method in symbol.body:
                        if isinstance(method,(ast.FunctionDef,ast.AsyncFunctionDef)):
                            symbols[f'{symbol.name}.{method.name}']=(method.lineno,method.end_lineno)
            source_indexes[entry['sha256']]=(len(source_lines),symbols,entry['url'])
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
                    if cited['sha256'] not in source_indexes:
                        raise ValueError(f'{slug}/{mid}: claim source identity differs')
                    line_count,symbols,url=source_indexes[cited['sha256']]
                    if cited.get('url')!=url:
                        raise ValueError(f'{slug}/{mid}: claim source URL differs')
                    start,end=cited['start'],cited['end']
                    if not 1<=start<=end<=line_count:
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
