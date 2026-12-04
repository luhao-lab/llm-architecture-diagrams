"""More source-reviewed text backbones with architecture-specific mechanisms."""
from __future__ import annotations

from copy import deepcopy

from llm_architecture_diagrams.adapters.builders import (
    annotate_edges, cache_state, dense_ffn, e, fmt, gqa, graph, input_node, mla, n,
    nemotron_from_config,
)
from llm_architecture_diagrams.adapters.catalog import routed_moe
from llm_architecture_diagrams.adapters.expanded import (
    attach, edge, local_rope, node, reference, serial_main, window_groups,
)
from llm_architecture_diagrams.core.schema import SpecError
from llm_architecture_diagrams.core.semantic_graph import tensor

FAMILIES = {'mistral4', 'llama4_text', 'ergo'}


def softmax_router(module, scale, *, epsilon=None):
    node(module, 'weights')['sub'] = f'Normalize × {scale:g}'
    module['learning_detail']['lines'][0] = 'Softmax over all expert logits; select Top-K probabilities.'
    module['learning_detail']['lines'].insert(1, 'Gather selected probabilities, normalize their sum'
        + (f' + {epsilon:g}' if epsilon else '') + f', multiply by {scale:g}.')


def mistral(c, source):
    d, l, h = (c[k] for k in ('hidden_size', 'num_hidden_layers', 'num_attention_heads'))
    if c['first_k_dense_replace'] or c['n_group'] != 1 or c['topk_group'] != 1 or not c['norm_topk_prob'] or c.get('sliding_window'):
        raise SpecError('Mistral4 adapter covers normalized single-group, all-MoE, full MLA')
    a = mla(d, h, c['q_lora_rank'], c['kv_lora_rank'], c['qk_nope_head_dim'],
            c['qk_rope_head_dim'], c['v_head_dim'], l)
    node(a, 'qexpand').update(label='RMSNorm + Q up projection')
    node(a, 'cache').update(label='KV RMSNorm + K RoPE', sub=f"Cache {c['kv_lora_rank']} + {c['qk_rope_head_dim']} values")
    node(a, 'qrot').update(label='Split Q: NoPE + RoPE', sub='Position-dependent Q scale')
    rope = c['rope_parameters']
    a['figure_detail']['lines'] = [f"Q scale = 1 + {rope['llama_4_scaling_beta']:g} log(1 + floor(pos / {rope['original_max_position_embeddings']:,}))"]
    a['learning_detail'] = {'title': 'Compressed KV and query scaling', 'lines': [
        'Normalize the compressed KV latent and rotate its shared positional key before writing the cache.',
        'Expand normalized cached latent into per-head nonrotary K and V; broadcast the cached positional key.',
        'The query is low-rank projected, normalized, expanded, split, rotated and concatenated.',
        a['figure_detail']['lines'][0], 'The source also applies YaRN attention score scaling.']}
    attach(a, source, ['Mistral4Attention.__init__','Mistral4Attention.forward','Mistral4Attention.expand_kv','get_llama_4_attn_scale'], [
        (['cache','expand'], 'Cache normalized latent and rotated positional key before K/V expansion.', 'Mistral4Attention.forward'),
        (['expand'], 'Expand nonrotary K and V; broadcast positional K to all heads.', 'Mistral4Attention.expand_kv'),
        (['qrot'], 'Multiply Q by the position-dependent scale.', 'get_llama_4_attn_scale')])
    m = routed_moe(d,l,c['n_routed_experts'],c['num_experts_per_tok'],c['moe_intermediate_size'],
                   c['n_shared_experts']*c['moe_intermediate_size'],'softmax')
    softmax_router(m, c['routed_scaling_factor'], epsilon=1e-20)
    m['figure_detail']['lines'] = ['All-expert softmax → Top-K → normalize · shared SwiGLU']
    attach(m, source, ['Mistral4TopkRouter.forward','Mistral4MoE.forward','Mistral4Experts.forward'], [
        (['logits','scores','select','weights'],'Softmax all experts, select and renormalize original probabilities.','Mistral4TopkRouter.forward'),
        (['shared','sum'],'Add the shared expert output to the weighted routed result.','Mistral4MoE.forward')])
    main = serial_main(c, ['full_attention']*l, ('MLA','Compressed KV cache', ['mla']),
        ('Sparse MoE', f"{c['num_experts_per_tok']} / {c['n_routed_experts']} + shared", ['moe']),
        ffn_types=['moe']*l)
    main['evidence'] = [reference(source,'Mistral4DecoderLayer.forward'),reference(source,'Mistral4Model.forward')]
    return main,[a,m]


def llama_moe(c, source, count):
    d, width, experts, k = (c[key] for key in ('hidden_size','intermediate_size','num_local_experts','num_experts_per_tok'))
    ns = [input_node(d), n('router','Router logits',1,.18,.30,f'{fmt(d)} → {experts}'),
          n('select',f'Top-{k} logits',2,.18,.30),
          n('sigmoid','Sigmoid selected logits',3,.18,.30,'Other experts = 0'),
          n('scale','Scale expert input',4,.52,.34,'sⱼ × x','key'),
          n('expert','Routed SwiGLU',5,.52,.34,f'{fmt(d)} → {fmt(width)} → {fmt(d)}'),
          n('shared','Shared SwiGLU',2,.86,.25,f'Width {fmt(width)}'),
          n('sum','Sum routed + shared',6,.60,.58,role='key'),
          n('out','MoE output',7,.60,.55,f'[B,T,{fmt(d)}]',shape='text')]
    es = [e('x','router',from_frac=.15),e('router','select'),e('select','sigmoid'),
          e('x','scale',from_frac=.55),e('sigmoid','scale',label='sⱼ'),
          e('scale','expert'),e('expert','sum',to_frac=.30),e('x','shared',from_frac=.95),
          e('shared','sum',route='right',to_port='right'),e('sum','out')]
    annotate_edges(es,{('router','select'):[tensor('logits','B','T',experts)],
        ('select','sigmoid'):[tensor('selected logits','B','T',k)],
        ('sigmoid','scale'):[tensor('weights','B','T',k)],
        ('scale','expert'):[tensor('scaled routed input','B','T',k,d)],
        ('expert','sum'):[tensor('routed outputs','B','T',k,d)],
        **{pair:[tensor('hidden','B','T',d)] for pair in [('x','router'),('x','scale'),('x','shared'),('shared','sum'),('sum','out')]}})
    m = {'id':'moe','title':'Input-gated sparse MoE','kind':'expert','count':f'{count} layers',
         'graph':graph(ns,es), 'states':[],
         'cost':{'kind':'moe','layers':count,'hidden':d,'experts':experts,'topk':k,'width':width,
                 'shared_width':width,'shared_gate':False,'projections':3,'routing_weight_location':'input'},
         'figure_detail':{'lines':['Expert weights scale the input before the nonlinear FFN.']},
         'learning_detail':{'title':'Input-gated routing','lines':[
             'Select Top-K raw logits, sigmoid only the selected logits, set other expert scores to zero.',
             'y = shared(x) + Σ Eⱼ(sⱼ × x). The nonlinear expert receives the scaled input.',
             'The reference can evaluate zero-masked rows; the cost counts active logical experts.']}}
    return attach(m,source,['Llama4Router.forward','Llama4TextMoe.forward','Llama4TextExperts.forward'],[
        (['router','select','sigmoid'],'Select raw logits, apply sigmoid with zeros for other experts.','Llama4Router.forward'),
        (['scale','expert','sum','shared'],'Multiply inputs by router scores before SwiGLU; sum expert and shared outputs.','Llama4TextMoe.forward')])


def llama(c,source):
    d,l,q,kv,hd=(c[key] for key in ('hidden_size','num_hidden_layers','num_attention_heads','num_key_value_heads','head_dim'))
    if c['use_qk_norm'] or not c['attn_temperature_tuning'] or not c['attention_chunk_size']:
        raise SpecError('Reviewed Llama4 128-expert path requires chunked RoPE, global NoPE temperature tuning')
    flags=c['no_rope_layers']
    types=['chunked_attention' if flag else 'full_attention' for flag in flags]
    if len(types)!=l or c.get('layer_types',types)!=types:
        raise SpecError('Llama4 attention schedule differs from reviewed source')
    chunk, full=types.count('chunked_attention'),types.count('full_attention')
    width=c['attention_chunk_size']
    a=gqa(d,q,kv,hd,l)
    local_rope(a,'RoPE chunked · NoPE global')
    a['title']='Chunked / global GQA'
    a['cost']['layer_groups']=[{'layers':chunk,'chunk_size':width},{'layers':full}]
    a['states']=[dict(cache_state('cache',kv,hd,window=width),id='chunk_kv',label='Chunked K/V',layer_count=chunk,logical=True),
                 dict(cache_state('cache',kv,hd),id='global_kv',label='Global K/V',layer_count=full,logical=True)]
    node(a,'attn')['sub']=f'{chunk} chunked · {full} global'
    for group in a['abstraction']['groups']:
        if group['id']=='attn':
            group['sub']=f'{chunk} chunked · {full} global · {q} Q / {kv} KV'
    a['figure_detail']={'lines':[f'Chunked causal mask resets every {width:,} tokens.',
        f'Global Q scale = 1 + {c["attn_scale"]:g} log(1 + floor((pos + 1) / {c["floor_scale"]:,}))']}
    a.pop('overview_detail',None)
    a['detail']={'title':'Chunked and global attention','lines':a['figure_detail']['lines']+[
        'RoPE is used in chunked layers; global attention has NoPE and position-dependent query scaling.',
        'Chunked cache uses a bounded sliding storage layer; logical upper bound shown.']}
    attach(a,source,['Llama4TextAttention.__init__','Llama4TextAttention.forward','Llama4TextModel.forward'],[
        (['rope','attn'],'RoPE for the chunked path; global queries instead receive position-dependent scaling.','Llama4TextAttention.forward'),
        (['attn'],'Select chunked or full causal mask per layer.','Llama4TextModel.forward')])
    moe_types=['moe' if i in c['moe_layers'] else 'dense' for i in range(l)]
    count=moe_types.count('moe')
    m=llama_moe(c,source,count)
    f=dense_ffn(d,c['intermediate_size_mlp'],l-count); f['overview']=False
    attach(f,source,['Llama4TextMLP.__init__','Llama4TextMLP.forward'],[
        (['gate','up','silu','multiply','down'],'Dense SwiGLU MLP.','Llama4TextMLP.forward')])
    main=serial_main(c,types,('Attention',f'Chunk {width:,} / global',['gqa']),
        ('Dense FFN or MoE',f'{l-count} dense · {count} routed + shared',['dense','moe']),ffn_types=moe_types)
    main['graph']['groups'][0]['label_right']=f'{chunk} chunked · {full} global · {l-count} dense / {count} MoE'
    main['evidence']=[reference(source,'Llama4TextDecoderLayer.forward'),reference(source,'Llama4TextModel.forward')]
    return main,[a,m,f]


def relu_moe(d,l,experts,k,width,shared,scale,source,prefix,*,latent=None,expert_norm=False,expert_symbol=None):
    m=routed_moe(d,l,experts,k,width,shared,'sigmoid_bias',scale=scale,normalizer_eps=1e-20)
    ns,es=m['graph']['nodes'],m['graph']['edges']
    routed_dim=latent or d
    node(m,'up').update(label='Up projection',sub=f'{fmt(routed_dim)} → {fmt(width)}')
    node(m,'act').update(label='ReLU²',sub='max(x, 0)²')
    node(m,'down')['sub']=f'{fmt(width)} → {fmt(routed_dim)}'
    node(m,'shared').update(label='Shared ReLU² expert',sub=f'Width {fmt(shared)}'+(' · RMSNorm' if expert_norm else ''))
    m['cost']['projections']=2
    routed_members=m['abstraction']['groups'][1]['members']
    m['abstraction']['groups'][1].update(label=f'{k} routed ReLU² experts',sub=f'width {fmt(width)} · weighted sum')
    if latent:
        # The shared branch must leave the full-width input before latent projection.
        node(m,'shared')['rank']=1
        node(m,'expert_in')['sub']=f'Top {k}/{experts} · latent {fmt(latent)}'
        node(m,'merge')['sub']='Weighted latent output'
        ns.append(n('latent_in','Down to latent',1,.54,.29,f'{fmt(d)} → {fmt(latent)}','key'))
        ns.append(n('latent_out','Restore hidden width',node(m,'merge')['rank']+1,.54,.29,f'{fmt(latent)} → {fmt(d)}','key'))
        for key in ('sum','out'):
            node(m,key)['rank']+=1
        es.remove(edge(m,'x','expert_in'))
        es.remove(edge(m,'merge','sum'))
        es.extend([e('x','latent_in',from_frac=.65,tensors=[tensor('hidden','B','T',d)]),
            e('latent_in','expert_in',tensors=[tensor('latent','B','T',latent)]),
            e('merge','latent_out',tensors=[tensor('latent','B','T',latent)]),
            e('latent_out','sum',to_port='left',tensors=[tensor('hidden','B','T',d)])])
        routed_members.extend(['latent_in','latent_out'])
        m['cost']['latent_dim']=latent
        m['title']='Latent Mixture of Experts'
        m['abstraction']['groups'][1]['sub']=f'{fmt(d)} → {fmt(latent)} → experts → {fmt(d)}'
    if expert_norm:
        node(m,'merge')['sub']='Per-expert RMSNorm → weighted sum'
    annotate_edges(es,{('expert_in','up'):[tensor('routed','B','T',k,routed_dim)],
        ('up','act'):[tensor('intermediate','B','T',k,width)],
        ('down','merge'):[tensor('expert output','B','T',k,routed_dim)]})
    m['learning_detail']['lines']=[m['learning_detail']['lines'][0], m['learning_detail']['lines'][-3],
        'Routed and shared experts use squared ReLU between two linear projections.']
    if latent:
        m['learning_detail']['lines'] += ['Router and shared expert receive full hidden x.',
            'Shared down-projection → routed experts → weighted sum → shared up-projection.']
    if expert_norm:
        m['learning_detail']['lines'].append('Normalize each expert output before weighting; normalize the shared expert output before addition.')
    m['figure_detail']={'lines':[f'Sigmoid routing · unbiased weights × {scale:.4g}',f'ReLU² FFN · width {fmt(width)}'+(f' · latent {fmt(latent)}' if latent else '')]}
    expert_symbol = expert_symbol or prefix+'Experts.forward'
    return attach(m,source,[prefix+'TopkRouter.forward',expert_symbol,prefix+'MoE.forward'],[
        (['logits','scores','select','weights'],'Bias affects selection; gather original sigmoid probabilities, normalize and scale.',prefix+'TopkRouter.forward'),
        (['up','act','down'],'Two linear projections with squared ReLU.',expert_symbol),
        (['shared','sum']+(['latent_in','latent_out'] if latent else []),'Add the full-width shared expert to the routed result; latent projections surround routed experts when configured.',prefix+'MoE.forward')])


def ergo(c,source):
    d,l,q,kv,hd=(c[key] for key in ('hidden_size','num_hidden_layers','num_attention_heads','num_key_value_heads','head_dim'))
    if c.get('moe_latent_size') or c.get('global_attention_scale') is not None or not c['moe_expert_output_rms_norm']:
        raise SpecError('Unreviewed Ergo variant')
    types=['full_attention' if (i+1)%c['global_attention_every_n_layers']==0 else 'sliding_attention' for i in range(l)]
    a=gqa(d,q,kv,hd,l,qk_norm=True)
    window_groups(a,types,c['local_attention_window']);local_rope(a,'RoPE local · NoPE global')
    for item in a['graph']['nodes']:
        if item['rank']>=1:
            item['rank']+=1
    a['graph']['nodes'].append(n('fused','Fused QKV projection',1,.5,.78,f'{fmt(d)} → {fmt((q+2*kv)*hd)}'))
    a['graph']['edges']=[item for item in a['graph']['edges'] if item['from']!='x']
    a['graph']['edges'].append(e('x','fused',tensors=[tensor('hidden','B','T',d)]))
    for key,name,heads in [('qproj','Q slice',q),('kproj','K slice',kv),('vproj','V slice',kv)]:
        node(a,key).update(label=name,sub=f'{heads} × {hd}')
        node(a,key).pop('runtime',None)
        a['graph']['edges'].append(e('fused',key,tensors=[tensor('projection','B','T',heads,hd)]))
    a.pop('runtime_path',None)
    a['figure_detail']['lines'].append(f'One fused QKV projection: {fmt(d)} → {fmt((q+2*kv)*hd)}')
    attach(a,source,['ErgoAttention.__init__','ErgoAttention.forward','ErgoModel.forward'],[
        (['qproj','kproj','vproj'],'Split a fused QKV projection into query, key and value heads.','ErgoAttention.forward'),
        (['qnorm','knorm','rope'],'Per-head Q/K normalization before optional RoPE.','ErgoAttention.forward'),
        (['attn'],'Select local sliding or full causal attention.','ErgoModel.forward')])
    dense=c['num_dense_blocks']; m=relu_moe(d,l-dense,c['num_experts'],c['num_experts_per_tok'],
        c['moe_intermediate_size'],c['shared_intermediate_size'],c['moe_routed_scaling_factor'],source,'Ergo',expert_norm=True)
    m['evidence'].append(reference(source,'ErgoSharedExpert.forward'))
    width=c['first_dense_intermediate_size']
    f={'id':'dense','title':'Squared-ReLU FFN','kind':'dense','count':f'{dense} layer','overview':False,
       'graph':graph([input_node(d),n('up','Up projection',1,.5,.70,f'{fmt(d)} → {fmt(width)}'),
          n('relu','ReLU²',2,.5,.52,role='key'),n('down','Down projection',3,.5,.70,f'{fmt(width)} → {fmt(d)}')],
          [e('x','up'),e('up','relu'),e('relu','down')]),'states':[],
       'cost':{'kind':'ffn','layers':dense,'hidden':d,'width':width,'projections':2}}
    attach(f,source,['ErgoMLP.forward'],[(['up','relu','down'],'Dense up projection, squared ReLU, down projection.','ErgoMLP.forward')])
    gate={'id':'residual_gate','title':'Learned residual gate','kind':'other','count':f'{2*l} sublayers',
      'graph':graph([n('branch','Normalized branch h',0,.22,.40,shape='text'),n('residual','Residual x',0,.78,.38,shape='text'),
          n('a','Scale branch by a',1,.22,.40,'a = sigmoid(w)'),n('b','Scale residual by b',1,.78,.40,'b = √(1+a) exp(−softplus(w)/2)'),
          n('merge','a ⊙ h + b ⊙ x',2,.5,.76,role='key'),n('out','Updated residual',3,.5,.62,shape='text')],
          [e('branch','a'),e('residual','b'),e('a','merge',to_frac=.22),e('b','merge',to_frac=.78),e('merge','out')]),'states':[],
      'figure_detail':{'lines':['w is a learned D-vector; independent per sublayer.','Stable b = √(1 + a) exp(−softplus(w)/2).']},
      'learning_detail':{'title':'Feature-wise residual mixing','lines':['The gate parameter w is input-independent and trained.',
        'Stable residual gain: b = √(1 + a) × exp(−softplus(w) / 2).',
        'a² + b² = 1 elementwise. The stable formula avoids cancellation near a = 1.']}}
    attach(gate,source,['ErgoResidualGate.__init__','ErgoResidualGate.forward'],[
        (['a','b','merge'],'Learned feature-wise branch and residual gains.','ErgoResidualGate.forward')])
    main=serial_main(c,types,('Attention','Local RoPE / global NoPE',['gqa']),
                     ('ReLU² FFN or MoE',f'{dense} dense · {l-dense} MoE',['dense','moe']),post=True,
                     ffn_types=['dense']*dense+['moe']*(l-dense))
    for x in main['graph']['nodes']:
        if x['id'] in ('sum1','sum2'):
            x.update(label='Gated residual',shape='box',width=.65,kind='other',role='strong',refs=['residual_gate'])
            if x['id']=='sum2':
                x['expansion_refs']=[]
    main['evidence']=[reference(source,'ErgoDecoderLayer.forward'),reference(source,'ErgoModel.forward')]
    return main,[a,m,f,gate]


def nemotron(config,source,*,expert_symbol=None):
    c=deepcopy(config)
    types=c['layers_block_type']
    aliases={'mamba':'M','linear_attention':'M','moe':'E','attention':'*','full_attention':'*'}
    c['hybrid_override_pattern']=''.join(aliases[x] for x in types)
    c['num_hidden_layers']=len(types)
    if c.get('n_group',1)!=1 or not c.get('norm_topk_prob',True):
        raise SpecError('Unreviewed Nemotron routing group')
    latent=c.get('moe_latent_size')
    c['moe_latent_size']=None
    base=nemotron_from_config(c,{},'Nemotron')
    main=base['main']; b,a,_=base['modules']
    m=relu_moe(c['hidden_size'],types.count('moe'),c['n_routed_experts'],c['num_experts_per_tok'],
        c['moe_intermediate_size'],c['moe_shared_expert_intermediate_size'],c['routed_scaling_factor'],
        source,'NemotronH',latent=latent,expert_symbol=expert_symbol)
    m['count']=f"{types.count('moe')} blocks"
    if latent:
        for stage in main['graph']['nodes']:
            for row in stage.get('pattern_rows',[]):
                for item in row['items']:
                    if item['code']=='E':
                        item['label']='LatentMoE'
    main['execution']['layer_types']=[{'M':'linear_attention','*':'full_attention','E':'moe'}[char] for char in c['hybrid_override_pattern']]
    main['evidence']=[reference(source,'NemotronHBlock.forward'),reference(source,'NemotronHModel.forward')]
    a['states'][0]['logical']=True
    attach(a,source,['NemotronHAttention.__init__','NemotronHAttention.forward'],[
        (['qproj','kproj','vproj','attn'],'NoPE grouped-query attention; cache K/V.','NemotronHAttention.forward')])
    attach(b,source,['NemotronHMamba2Mixer.__init__','NemotronHMamba2Mixer.forward'],[
        (['proj','conv','ssm','norm','out'],'Project, causal convolution, selective state-space scan, gated normalization and output.','NemotronHMamba2Mixer.forward')])
    if c.get('mamba_ssm_cache_dtype')=='float32':
        b['states'][1]['dtype']='fp32_reference'
        b['figure_detail']['lines'].append('Declared SSM cache precision: FP32.')
    return main,[b,a,m]


def build(config, name=None):
    from llm_architecture_diagrams.core.schema import validate_spec
    c=config.get('text_config',config.get('llm_config',config))
    meta=config['_diagram']
    source={'label':meta['source_label'],'url':meta['source_url'],'sha256':meta['source_sha256']}
    if c['model_type']=='nemotron_h':
        main,modules=nemotron(c,source)
    else:
        main,modules={'mistral4':mistral,'llama4_text':llama,'ergo':ergo}[c['model_type']](c,source)
    return validate_spec({'schema_version':1,'title':name or meta['name'],'subtitle':meta['subtitle'],
        'parameter_summary':meta.get('parameters',''),'summary':f"{main['layers']} layers · D = {fmt(main['hidden'])}",
        'main':main,'modules':modules,'sources':[{'label':meta['config_label'],'url':meta['config_url']},source],
        'footnote':'Reviewed text backbone; auxiliary MTP, multimodal encoders, checkpoint weights and hardware kernels are outside this scope.'})
