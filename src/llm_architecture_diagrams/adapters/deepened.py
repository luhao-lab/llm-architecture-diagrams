"""Source-reviewed shared KV, layer embeddings and sparse-attention families."""
from __future__ import annotations

from llm_architecture_diagrams.adapters.builders import (
    annotate_edges, cache_state, dense_ffn, e, fmt, gqa, graph, input_node, mla, n,
)
from llm_architecture_diagrams.adapters.catalog import routed_moe
from llm_architecture_diagrams.adapters.expanded import (
    attach, edge, ffn, gemma_attention, node, reference, serial_main,
)
from llm_architecture_diagrams.adapters.advanced import softmax_router
from llm_architecture_diagrams.core.schema import SpecError, validate_spec
from llm_architecture_diagrams.core.semantic_graph import tensor

FAMILIES={'mimo_v2','mistral_large4_text','minimax_m3_vl'}


def gemma_shared_attention(c,source,full,producer,consumers,source_layer):
    count=producer+consumers
    a=gemma_attention(c,source,"Gemma4",full,count)
    cache=node(a,'cache')
    cache.update(label='Own K/V bank',sub=f'{producer} producer layers',lane=.55,width=.33)
    a['graph']['nodes'].append(n('shared_kv','Earlier K/V bank',cache['rank'],.86,.25,
                                f'From layer {source_layer+1}','key'))
    attn=node(a,'attn')
    a['graph']['edges'].append(e('shared_kv','attn',to_frac=.88,
        tensors=[tensor('shared K','B',a['cost']['kv_heads'],'S',a['cost']['head_dim']),
                 tensor('shared V','B',a['cost']['kv_heads'],'S',a['cost']['head_dim'])]))
    for group in a['abstraction']['groups']:
        if group['id']=='attn':
            group['members'].append('vnorm')
            group['label']='GQA · own or reused KV'
            group['sub']=f'{producer} own · {consumers} reuse'
    own_edges={('x','kproj'),('x','vproj'),('kproj','knorm'),('knorm','rope'),
               ('rope','cache'),('vproj','vnorm'),('vnorm','cache'),('cache','attn')}
    for item in a['graph']['edges']:
        pair=(item['from'],item['to'])
        if pair in own_edges:
            item['when']={'kv_projection_count':2}
        elif pair==('shared_kv','attn'):
            item['when']={'kv_projection_count':0}
    a['cost']['layer_groups']=[
        {'layers':producer,'kv_projection_count':2,**({'window':c['sliding_window']} if not full else {})},
        {'layers':consumers,'kv_projection_count':0,**({'window':c['sliding_window']} if not full else {})}]
    a['states'][0]['layer_count']=producer
    a['states'][0]['logical']=True
    a['title']=('Global' if full else 'Local')+' GQA · KV sharing'
    a['figure_detail']={'lines':[f'{producer} own K/V banks · {consumers} Q-only consumers',
        f'Reuse last same-type producer (layer {source_layer+1}).']}
    a['learning_detail']={'title':'Cross-layer KV sharing','lines':[
        f'The last same-type producer is layer {source_layer+1} (one-based).',
        'Each consumer still computes its own Q and output projection.',
        'Q RMSNorm with learned gain, half-rotation RoPE; score scale = 1.0.',
        'Consumers omit K/V projection and normalization parameters.',
        'Store the active full K/V tensors for consumers during this forward.',
        'The persistent local cache remains window-bounded; global cache grows.' if not full else
        'Only independent producing layers own persistent global cache banks.']}
    a['detail']={'title':'KV producer and consumer','lines':a['learning_detail']['lines']}
    return attach(a,source,['Gemma4TextAttention.__init__','Gemma4TextAttention.forward'],[
        (['qproj','qnorm','rope','out'],'Every layer computes normalized rotated Q and an output projection.','Gemma4TextAttention.forward'),
        (['kproj','vproj','cache','shared_kv'],'Independent layers compute K and V, consumers read the last same-type producer and have no K/V projection weights.','Gemma4TextAttention.forward')])


def gemma_ple(c,source):
    d,l,p,v=(c[key] for key in ('hidden_size','num_hidden_layers','hidden_size_per_layer_input','vocab_size_per_layer_input'))
    types=c['layer_types'];start=l-c['num_kv_shared_layers']
    if c['attention_k_eq_v'] or c.get('enable_moe_block') or c.get('use_double_wide_mlp') or not 0<start<l or not p:
        raise SpecError('Reviewed Gemma PLE variant has distinct K/V, dense GeGLU and a shared suffix')
    producer={kind:max(i for i in range(start) if types[i]==kind) for kind in ('sliding_attention','full_attention')}
    local=gemma_shared_attention(c,source,False,types[:start].count('sliding_attention'),types[start:].count('sliding_attention'),producer['sliding_attention'])
    full=gemma_shared_attention(c,source,True,types[:start].count('full_attention'),types[start:].count('full_attention'),producer['full_attention'])
    # The local panel represents the shared projection/reuse mechanism once.
    full['overview']=False
    local['overview_level']=3
    local['figure_detail']['lines'].append(f"Global: {full['cost']['head_dim']}D · {types[:start].count('full_attention')} own / {types[start:].count('full_attention')} reuse")

    f=ffn(c,l,activate=c['hidden_activation']);f['overview']=False
    attach(f,source,['Gemma4TextMLP.forward'],[(['gate','up','silu','multiply','down'],'Tanh GELU gating and up projection.','Gemma4TextMLP.forward')])
    packed=l*p
    ns=[n('ids','Token IDs [B,T]',0,.18,.31,shape='text'),n('embed','Scaled input embedding',0,.50,.30,f'[B,T,{fmt(d)}]',shape='text'),
        n('lookup','Packed token lookup',1,.18,.31,f'{fmt(v)} × {fmt(packed)} · ×√{p}'),
        n('project','Packed projection',1,.55,.42,f'{fmt(d)} → {fmt(packed)} · /√{d}'),
        n('norm','Reshape + RMSNorm',2,.55,.41,f'[B,T,{l},{p}]'),
        n('bank','Combine PLE bank',3,.40,.66,'(token + projection) / √2','key'),
        n('slice','Slice for layer i',4,.40,.39,f'[B,T,{p}]'),
        n('x','Layer hidden x',4,.83,.28,f'[B,T,{fmt(d)}]',shape='text'),
        n('gate','Linear + GELU (tanh)',5,.81,.32,f'{fmt(d)} → {p}'),
        n('mul','×',6,.53,shape='op'),
        n('restore','Restore hidden width',7,.53,.52,f'{p} → {fmt(d)}'),
        n('post','RMSNorm',8,.53,.42),
        n('sum','+',9,.53,shape='op'),n('out','Updated hidden',10,.53,.55,f'[B,T,{fmt(d)}]',shape='text')]
    es=[e('ids','lookup'),e('embed','project'),e('project','norm'),
        e('lookup','bank',to_frac=.15),e('norm','bank',to_frac=.80),
        e('bank','slice'),e('slice','mul',to_port='left'),e('x','gate'),
        e('gate','mul',to_port='right'),e('mul','restore'),e('restore','post'),e('post','sum'),
        e('x','sum',route='right',from_port='right',to_port='right',residual=True),e('sum','out')]
    annotate_edges(es,{('ids','lookup'):[tensor('token IDs','B','T')],('embed','project'):[tensor('embedding','B','T',d)],
        ('lookup','bank'):[tensor('identity bank','B','T',l,p)],('project','norm'):[tensor('packed projection','B','T',packed)],
        ('norm','bank'):[tensor('normalized projection','B','T',l,p)],('bank','slice'):[tensor('PLE bank','B','T',l,p)],
        ('slice','mul'):[tensor('layer PLE','B','T',p)],('x','gate'):[tensor('hidden','B','T',d)],
        ('gate','mul'):[tensor('gate','B','T',p)],('mul','restore'):[tensor('gated PLE','B','T',p)],
        **{pair:[tensor('hidden','B','T',d)] for pair in [('restore','post'),('post','sum'),('x','sum'),('sum','out')]}})
    ple={'id':'ple','title':'Per-layer input embeddings (PLE)','kind':'other','count':f'{l} layers',
         'graph':graph(ns,es),'overview_level':3,'states':[],'cost':{'kind':'per_layer_embedding','layers':l,'hidden':d,'width':p,'table_rows':v},
         'abstraction':{'groups':[
             {'id':'prepare','members':['lookup','project','norm','bank'],'label':'Packed PLE bank','sub':f'{l} × {p} per token','lane':.40,'width':.72,'role':'key'},
             {'id':'inject','members':['gate','mul','restore','post','sum'],'label':'Gated PLE injection','sub':f'{p} → {fmt(d)} · residual add','lane':.55,'width':.72,'role':'key'}]},
         'figure_detail':{'lines':['Prepare from input embedding once; slice each layer.','GELU (tanh) gate × layer input → projection → RMSNorm → add.']},
         'learning_detail':{'title':'Token identity and projected input','lines':[
             'Packed token lookup scales each PLE vector by √P.',
             'Project the scaled input embedding to L × P, divide by √D and normalize each slice.',
             'Combine token and projection banks with 1/√2 (when both are supplied).',
             'After the FFN residual, multiply GELU_tanh(W_gate x) by that layer’s PLE vector.',
             'Project P → D, RMSNorm and add the original x.',
             f'Packed embedding table: {v:,} × {packed:,} ≈ {v*packed/1e9:.3f}B learned scalars.']}}
    attach(ple,source,['Gemma4TextModel.__init__','Gemma4TextModel.get_per_layer_inputs','Gemma4TextModel.project_per_layer_inputs','Gemma4TextDecoderLayer.forward'],[
        (['lookup'],'Packed scaled token lookup, reshaped to a layer bank.','Gemma4TextModel.get_per_layer_inputs'),
        (['project','norm','bank'],'Project input embeddings, normalize per-layer and combine with token identity.','Gemma4TextModel.project_per_layer_inputs'),
        (['slice','gate','mul','restore','post','sum'],'Inject the selected layer input after FFN through a gated residual branch.','Gemma4TextDecoderLayer.forward')])
    main=serial_main(c,types,('Attention','Local / global · own or shared KV',['local_gqa','global_gqa']),
        ('GeGLU FFN',f"Width {fmt(c['intermediate_size'])}",['geglu']),post=True,
        embedding=[('embscale','Scale embedding',f'× √{d:,}')],
        head_suffix=[('softcap','Tanh soft cap',f"cap {c['final_logit_softcapping']:g}")],
        layer_suffix=[('ple','Per-layer input injection',f'Prepared {l} × {p} PLE bank'),('layer_scale','Layer scalar','Checkpoint buffer')])
    node({'graph':main['graph']},'ple').update(refs=['ple'],kind='other',role='strong')
    main['graph']['groups'][0]['label_right']=f'{start} own KV · {l-start} reuse'
    main['execution']['kv_source_layers']=[i if i<start else producer[types[i]] for i in range(l)]
    main['evidence']=[reference(source,'Gemma4TextModel.forward'),reference(source,'Gemma4TextDecoderLayer.forward')]
    return main,[local,full,f,ple]


def mimo_attention(c,source,local,count):
    d=c['hidden_size'];prefix='swa_' if local else ''
    q,kv,hd,vd=(c[prefix+key] for key in ('num_attention_heads','num_key_value_heads','head_dim','v_head_dim'))
    rope=int(hd*c['partial_rotary_factor']);scale=c['attention_value_scale']
    sink=c['add_swa_attention_sink_bias'] if local else c['add_full_attention_sink_bias']
    window=c['sliding_window'] if local else None
    ns=[input_node(d),n('qkv','Fused QKV projection',1,.5,.87,f'{fmt(d)} → {fmt(q*hd+kv*(hd+vd))}'),
        n('q','Q slice',2,.17,.27,f'{q} × {hd}'),n('k','K slice',2,.50,.28,f'{kv} × {hd}'),n('v','V slice',2,.84,.26,f'{kv} × {vd}'),
        n('rope','Partial RoPE on Q/K',3,.33,.54,f'{rope} / {hd} dims'),
        n('value_scale','Scale V',3,.84,.25,f'× {scale:g}'),
        n('cache','K/V cache',4,.56,.40,f'K {hd}D · V {vd}D','key'),
        n('attn','Sliding-window GQA' if local else 'Global GQA',5,.50,.78,
          f'Window {window:,} · {q//kv}:1 sharing' if local else f'{q//kv}:1 sharing · full causal','key'),
        n('out','Output projection',6,.50,.65,f'{fmt(q*vd)} → {fmt(d)}')]
    es=[e('x','qkv'),e('qkv','q',from_frac=.15),e('qkv','k'),e('qkv','v',from_frac=.85),
        e('q','rope',to_frac=.2),e('k','rope',to_frac=.8),e('v','value_scale'),
        e('rope','cache',from_frac=.8,to_frac=.25),e('value_scale','cache',to_frac=.84),
        e('rope','attn',from_frac=.2,to_frac=.15,label='Q'),e('cache','attn',to_frac=.75),e('attn','out')]
    if sink:
        ns.append(n('sink','Fixed sink bias',4,.88,.21,f'{q} scalars'))
        es.append(e('sink','attn',to_frac=.90,kind='control',label='sink'))
    annotate_edges(es,{('x','qkv'):[tensor('hidden','B','T',d)],
        ('qkv','q'):[tensor('Q','B','T',q,hd)],('qkv','k'):[tensor('K','B','T',kv,hd)],('qkv','v'):[tensor('V','B','T',kv,vd)],
        ('q','rope'):[tensor('Q','B','T',q,hd)],('k','rope'):[tensor('K','B','T',kv,hd)],('v','value_scale'):[tensor('V','B','T',kv,vd)],
        ('rope','cache'):[tensor('K','B',kv,'T',hd)],('value_scale','cache'):[tensor('scaled V','B',kv,'T',vd)],
        ('rope','attn'):[tensor('Q','B',q,'T',hd)],('cache','attn'):[tensor('K','B',kv,'S',hd),tensor('V','B',kv,'S',vd)],
        ('attn','out'):[tensor('attention output','B','T',q*vd)]})
    a={'id':'local_gqa' if local else 'global_gqa','title':'Sliding GQA + attention sink' if sink else 'Global asymmetric GQA',
       'kind':'attention','count':f'{count} layers','graph':graph(ns,es),
       'states':[dict(cache_state('cache',kv,hd,window=window),id='key',label='K cache',count=1,logical=True),
                 dict(cache_state('cache',kv,vd,window=window),id='value',label='V cache',count=1,logical=True)],
       'cost':{'kind':'gqa','layers':count,'hidden':d,'heads':q,'kv_heads':kv,'head_dim':hd,'value_dim':vd,
              **({'window':window} if local else {})},
       'figure_detail':{'lines':[f'Q/K {hd}D · V {vd}D · V scale {scale:g}',
            'Sink adds a denominator logit; discard its probability.' if sink else 'Global cache grows with context.']},
       'learning_detail':{'title':'Asymmetric grouped-query attention','lines':[
            f'Fused QKV split widths: {q*hd:,}, {kv*hd:,}, {kv*vd:,}.',
            f'Partial RoPE on {rope} Q/K coordinates. V is scaled by {scale:g} before cache write.',
            'Attention scale = 1/√QK head dimension.',
            'Append one frozen sink logit per query head, softmax, discard sink probability, then multiply by V.' if sink else 'No sink logit in global layers.']}}
    attach(a,source,['MiMoV2Attention.__init__','MiMoV2Attention.forward','MiMoV2Attention._forward_attention','eager_attention_forward'],[
        (['qkv','q','k','v'],'Fused projection split into asymmetric Q/K/V shapes.','MiMoV2Attention.forward'),
        (['value_scale','rope','cache'],'Scale V and rotate Q/K before cache update.','MiMoV2Attention._forward_attention'),
        (['attn']+(['sink'] if sink else []),'Eager softmax includes a sink when configured, then strips its probability before AV.','eager_attention_forward')])
    return a


def mimo(c,source):
    d,l=c['hidden_size'],c['num_hidden_layers']
    flags=c['hybrid_layer_pattern'];types=['sliding_attention' if x else 'full_attention' for x in flags]
    mf=c['moe_layer_freq'];dense=mf.count(0)
    if (len(flags)!=l or len(mf)!=l or c['attention_projection_layout']!='fused_qkv' or c['scoring_func']!='sigmoid'
        or c['topk_method']!='noaux_tc' or c['n_group']!=1 or c['n_shared_experts'] or not c['norm_topk_prob']):
        raise SpecError('Unreviewed MiMo variant')
    local=mimo_attention(c,source,True,types.count('sliding_attention'));full=mimo_attention(c,source,False,types.count('full_attention'))
    full['overview']=False
    local['figure_detail']['lines'].append(f"Global: {full['cost']['heads']} Q / {full['cost']['kv_heads']} KV · no sink")
    local['figure_detail']['lines'].append(f"RoPE base: local {c['swa_rope_theta']:g}, global {c['rope_theta']:g}")

    scale=c.get('routed_scaling_factor') or 1.
    m=routed_moe(d,l-dense,c['n_routed_experts'],c['num_experts_per_tok'],c['moe_intermediate_size'],0,
                  'sigmoid_bias',scale=scale,normalizer_eps=1e-20)
    m['learning_detail']['lines'].append('The pinned noaux_tc router raises in training mode; this is the inference forward.')
    attach(m,source,['MiMoV2MoEGate.forward','MiMoV2MoE.moe','MiMoV2MoE.forward'],[
        (['logits','scores','select','weights'],'Inference-only sigmoid router with correction bias for selection and original normalized weights.','MiMoV2MoEGate.forward'),
        (['expert_in','up','act','down','merge'],'Weighted routed MLP results sum at each original token.','MiMoV2MoE.moe')])
    f=dense_ffn(d,c['intermediate_size'],dense);f['overview']=False
    attach(f,source,['MiMoV2MLP.forward'],[(['gate','up','silu','multiply','down'],'Dense SwiGLU.','MiMoV2MLP.forward')])
    main=serial_main(c,types,('Attention',f'{types.count("sliding_attention")} local · {types.count("full_attention")} global',['local_gqa','global_gqa']),
        ('Dense FFN or MoE',f'{dense} dense · {l-dense} MoE',['dense','moe']),ffn_types=['moe' if x else 'dense' for x in mf])
    main['execution']['training_scope']='Inference-only router in pinned reference; training view is a logical forward estimate.'
    main['evidence']=[reference(source,'MiMoV2DecoderLayer.forward'),reference(source,'MiMoV2Model.__init__'),reference(source,'MiMoV2Model.forward')]
    return main,[local,full,m,f]


def mistral_indexer(c,source,count):
    d,h,hd,k=(c[key] for key in ('hidden_size','index_n_heads','index_head_dim','index_topk'))
    ns=[input_node(d),n('q','Input LayerNorm + index Q',1,.18,.31,f'{fmt(d)} → {h} × {hd}'),
        n('k','Index K + LayerNorm',1,.50,.29,f'{fmt(d)} → {hd}'),
        n('weight','Head weights',1,.84,.27,f'{fmt(d)} → {h}'),
        n('qscale','Learned position scale',2,.18,.31,'aₕ log(pos + 1) + bₕ'),
        n('krope','Optional interleaved RoPE',3,.36,.59,'Q/K · RoPE layers'),
        n('ws','Scale weights',2,.84,.27,f'/√{h}'),
        n('keys','Compact valid index K',4,.50,.32,'Cache valid-token ranks','key'),
        n('score','ReLU dot-product scores',5,.35,.60,f'qₕ·k / √{hd}'),
        n('sum','Weighted head sum',6,.53,.59,'Σₕ wₕ ReLU(qₕ·k / √D)','key'),
        n('topk',f'Causal Top-{k:,}',7,.53,.61,'Valid rank interval · packed mask'),
        n('out','Physical token IDs',8,.53,.58,f'[B,T,{k:,}] · −1 invalid',shape='text')]
    es=[e('x','q',from_frac=.12),e('x','k'),e('x','weight',from_frac=.92),
        e('q','qscale'),e('qscale','krope',to_frac=.18),e('k','krope',to_frac=.82),
        e('krope','keys',from_frac=.8),e('krope','score',from_frac=.2,to_frac=.15),
        e('keys','score',to_frac=.8),e('weight','ws'),e('score','sum',to_frac=.2),
        e('ws','sum',route='right',to_port='right'),e('sum','topk'),e('topk','out')]
    annotate_edges(es,{('x','q'):[tensor('hidden','B','T',d)],('x','k'):[tensor('hidden','B','T',d)],
        ('x','weight'):[tensor('hidden','B','T',d)],('q','qscale'):[tensor('index Q','B','T',h,hd)],
        ('qscale','krope'):[tensor('scaled Q','B','T',h,hd)],('k','krope'):[tensor('index K','B','T',hd)],
        ('krope','keys'):[tensor('index K','B','T',hd)],('krope','score'):[tensor('index Q','B','T',h,hd)],
        ('keys','score'):[tensor('compact K','B','S',hd)],('weight','ws'):[tensor('weights','B','T',h)],
        ('score','sum'):[tensor('head scores','B','T',h,'S')],('ws','sum'):[tensor('scaled weights','B','T',h)],
        ('sum','topk'):[tensor('scores','B','T','S')],('topk','out'):[dict(tensor('physical IDs','B','T',k),dtype='int32')]})
    index={'id':'indexer','title':'DSA indexer · compute or reuse','kind':'index','count':f'{count} computed layers',
       'graph':graph(ns,es),'states':[{'id':'index_keys','node':'keys','kind':'kv','shape':['B','S',hd],
            'dtype':'activation','capacity':'growing','count':1,'logical':True}],
       'cost':{'kind':'dsa_indexer','layers':count,'hidden':d,'qrank':d,'index_heads':h,'index_head_dim':hd},
       'figure_detail':{'lines':[f'{count} indexers compute IDs · {c["num_hidden_layers"]-count} reuse previous IDs',
          'Compacted key ranks → physical token IDs; −1 denotes invalid.']},
       'learning_detail':{'title':'Position scaling and valid-token indexing','lines':[
          'Direct Q projection from LayerNorm(x); learned per-head a log(pos+1)+b.',
          'Normalize K; optional interleaved RoPE, then compact valid keys.',
          'Score all compact keys by ReLU(q·k / √D), then sum using weights / √H.',
          'Cumulative counts: diff = 0 marks padding; diff > 1 marks packed boundary.',
          'Valid rank interval: latest packed boundary (count−1) ≤ rank < query count.',
          'Mask scores outside the interval; take Top-K valid ranks, pad with −1.',
          'Physical ID = searchsorted(counts, rank, right=True) − 1 + counts[0].',
          'A shared indexer layer consumes the previous full indexer’s IDs.']}}
    attach(index,source,['MistralLarge4TextIndexer.forward','MistralLarge4TextSoftmaxScaling.forward',
                          'prepare_indexer_keys','select_indexer_tokens'],[
        (['q','qscale','krope'],'Direct Q from normalized hidden and learned position scale.','MistralLarge4TextIndexer.forward'),
        (['keys'],'Compact valid-token K entries before cache update.','prepare_indexer_keys'),
        (['score','sum'],'FP32 dot products, ReLU, head weighting and reduction.','MistralLarge4TextIndexer.forward'),
        (['topk','out'],'Causal packed-sequence rank selection and conversion to physical indices.','select_indexer_tokens')])
    return index


def mistral_large(c,source):
    d,l,h=(c[key] for key in ('hidden_size','num_hidden_layers','num_attention_heads'))
    flags=c['no_rope_layers'];kv_src=c['kv_source_layers'];idx=c['indexer_types']
    if len(flags)!=l or len(kv_src)!=l or len(idx)!=l or set(idx)-{'full','shared'} or set(c['layer_types'])!={'indexed_attention'}:
        raise SpecError('Invalid Mistral Large 4 schedule')
    if c['n_group']!=1 or c['topk_group']!=1 or any(source_idx>i or kv_src[source_idx]!=source_idx or flags[source_idx]!=flags[i] for i,source_idx in enumerate(kv_src)):
        raise SpecError('Unreviewed Mistral Large 4 sharing or routing pattern')
    kr,nope,rope,vd,k=(c[key] for key in ('kv_lora_rank','qk_nope_head_dim','qk_rope_head_dim','v_head_dim','index_topk'))
    rope_prod=sum(bool(flag) and kv_src[i]==i for i,flag in enumerate(flags))
    nope_prod=sum(not flag and kv_src[i]==i for i,flag in enumerate(flags))
    reuse=sum(source_idx!=i for i,source_idx in enumerate(kv_src))
    if rope_prod!=sum(flags) or len({kv_src[i] for i in range(l) if kv_src[i]!=i})!=1:
        raise SpecError('Reviewed Mistral Large 4 has one NoPE source bank')
    source_idx=next(kv_src[i] for i in range(l) if kv_src[i]!=i)
    a=mla(d,h,0,kr,nope,rope,vd,l)
    a['title']='Indexed MLA · cross-layer KV reuse'
    node(a,'q').update(label='Direct Q projection',sub=f'{fmt(d)} → {fmt(h*(nope+rope))}')
    node(a,'qrot').update(label='Optional RoPE + Q scale',sub='aₕ log(pos + 1) + bₕ',lane=.35,width=.31)
    node(a,'cache').update(label='Own compressed KV',sub=f'{kr}+{rope} RoPE / {kr} NoPE',lane=.53,width=.32)
    a['graph']['nodes'].append(n('shared','Shared NoPE latent',node(a,'cache')['rank'],.85,.24,
                                    f'From layer {source_idx+1}','key'))
    a['graph']['edges'].append(e('shared','expand',to_frac=.87,tensors=[tensor('shared latent','B','S',kr)]))
    node(a,'expand')['sub']=f'Each layer: latent → {h} K/V heads'
    node(a,'attn').update(label='Selected-token MLA',sub=f'Top {k:,} tokens · {h} heads')
    a['graph']['nodes'].append(n('ids','DSA index IDs',3,.10,.18,f'Top {k:,}',shape='text'))
    a['graph']['edges'].append(e('ids','attn',to_port='left',kind='control'))
    for item in a['graph']['edges']:
        pair=(item['from'],item['to'])
        if pair in {('x','kv'),('kv','cache'),('cache','expand')}:
            item['when']={'kv_down_projection':True}
            for value in item.get('tensors',[]):
                if value['name']=='RoPE key':
                    value['when']={'rope':rope}
        elif pair==('shared','expand'):
            item['when']={'kv_down_projection':False}
        elif pair==('ids','attn'):
            item['tensors']=[dict(tensor('physical IDs','B','T',k),dtype='int32')]
    a['cost'].update(topk=k,layer_groups=[
        {'layers':rope_prod,'nope':nope,'rope':rope,'kv_down_projection':True},
        {'layers':nope_prod,'nope':nope+rope,'rope':0,'kv_down_projection':True},
        {'layers':reuse,'nope':nope+rope,'rope':0,'kv_down_projection':False}])
    a['states']=[{'id':'rope_latent','node':'cache','kind':'kv','label':'RoPE KV bank',
        'shape':['B','S',kr+rope],'dtype':'activation','capacity':'growing','count':1,'logical':True,'layer_count':rope_prod},
        {'id':'nope_latent','node':'cache','kind':'kv','label':'NoPE KV bank','shape':['B','S',kr],
        'dtype':'activation','capacity':'growing','count':1,'logical':True,'layer_count':nope_prod}]
    a['figure_detail']={'lines':[f'{rope_prod} RoPE own · {nope_prod} NoPE own · {reuse} NoPE reuse',
        f'NoPE latent from layer {source_idx+1}; K/V up projections remain per layer.']}
    a.pop('overview_detail',None)
    a['detail']={'title':'Source and consumer cache','lines':a['figure_detail']['lines']}
    a['learning_detail']={'title':'Compressed KV ownership','lines':[
        f'RoPE producers cache normalized {kr}D latent + {rope}D rotated shared key.',
        f'NoPE producers cache only the {kr}D latent; consumers read layer {source_idx+1}.',
        'Every layer retains direct Q, latent K/V expansion and output projection weights.',
        'NoPE expands all Q/K dimensions as nonrotary; RoPE layers append the shared rotary key.',
        'Select original token indices via DSA; logical cache banks retain their history.']}
    attach(a,source,['MistralLarge4TextAttention.__init__','MistralLarge4TextAttention.forward','MistralLarge4TextAttention.expand_kv'],[
        (['q','qrot'],'Direct query projection and learned position scaling.','MistralLarge4TextAttention.forward'),
        (['cache','shared'],'Write own normalized compressed latent or reuse earlier NoPE bank.','MistralLarge4TextAttention.forward'),
        (['expand','attn','ids'],'Every layer expands K/V and applies selected-token DSA attention.','MistralLarge4TextAttention.forward')])
    index=mistral_indexer(c,source,idx.count('full'))
    ff=c['mlp_layer_types'];dense=ff.count('dense')
    m=routed_moe(d,l-dense,c['n_routed_experts'],c['num_experts_per_tok'],c['moe_intermediate_size'],
                 c['n_shared_experts']*c['moe_intermediate_size'],'softmax')
    softmax_router(m,c['routed_scaling_factor'],epsilon=1e-20)
    m['overview']=False
    attach(m,source,['MistralLarge4TextTopkRouter.forward','MistralLarge4TextMoE.forward','MistralLarge4TextExperts.forward'],[
        (['logits','scores','select','weights'],'All-expert softmax, normalized selected probabilities.','MistralLarge4TextTopkRouter.forward'),
        (['shared','sum'],'Add shared SwiGLU output.','MistralLarge4TextMoE.forward')])
    f=dense_ffn(d,c['intermediate_size'],dense);f['overview']=False
    attach(f,source,['MistralLarge4TextMLP.forward'],[(['gate','up','silu','multiply','down'],'Dense SwiGLU.','MistralLarge4TextMLP.forward')])
    main=serial_main(c,c['layer_types'],('Indexed MLA','KV / indexer sharing',['mla','indexer']),
        ('Dense FFN or MoE',f'{dense} dense · {l-dense} MoE',['dense','moe']),ffn_types=ff,
        head_suffix=[('softcap','Tanh soft cap',f"cap {c['final_logit_softcapping']:g}")])
    main['graph']['groups'][0]['label_right']=f'{l-reuse} KV owners · {reuse} reuse | {idx.count("full")} indexers'
    main['execution'].update(kv_source_layers=kv_src,indexer_types=idx,rope_layers=flags)
    main['evidence']=[reference(source,'MistralLarge4TextDecoderLayer.forward'),reference(source,'MistralLarge4TextModel.forward')]
    return main,[a,index,m,f]


def minimax_indexer(c,source,count):
    d=c['hidden_size'];s=c['sparse_attention_config']
    ih,hd,block,budget,local=(s[key] for key in ('sparse_num_index_heads','sparse_index_dim','sparse_block_size','sparse_topk_blocks','sparse_local_block'))
    ns=[input_node(d),n('q','Index Q + RMSNorm',1,.23,.41,f'{fmt(d)} → {ih} × {hd}'),
        n('k','Index K + RMSNorm',1,.76,.42,f'{fmt(d)} → {hd}'),
        n('rope','Partial RoPE on Q/K',2,.50,.68),
        n('keys','Index key cache',3,.75,.40,f'[B,S,{hd}]','key'),
        n('score','Causal index dot products',4,.50,.76,f'{ih} index heads · all valid keys'),
        n('pool','Max-pool token scores per block',5,.50,.77,f'{block} physical KV slots','key'),
        n('local','Prioritize visible local block',6,.50,.68,f'Current + {local-1} previous'),
        n('topk',f'Top {budget} blocks',7,.50,.67,'Per KV group','key'),
        n('out','Expand blocks to token IDs',8,.50,.73,f'≤ {budget*block:,} slots · −1 invalid',shape='text')]
    es=[e('x','q',from_frac=.15),e('x','k',from_frac=.85),e('q','rope',to_frac=.25),e('k','rope',to_frac=.75),
        e('rope','keys',from_frac=.8),e('rope','score',from_frac=.2,to_frac=.18),e('keys','score',to_frac=.82),
        e('score','pool'),e('pool','local'),e('local','topk'),e('topk','out')]
    annotate_edges(es,{('x','q'):[tensor('hidden','B','T',d)],('x','k'):[tensor('hidden','B','T',d)],
        ('q','rope'):[tensor('index Q','B',ih,'T',hd)],('k','rope'):[tensor('index K','B',1,'T',hd)],
        ('rope','keys'):[tensor('index K','B','T',hd)],('rope','score'):[tensor('index Q','B',ih,'T',hd)],
        ('keys','score'):[tensor('index K','B','S',hd)],('score','pool'):[tensor('scores','B',ih,'T','S')],
        ('pool','local'):[tensor('block scores','B',ih,'T','NB')],('local','topk'):[tensor('block scores','B',ih,'T','NB')],
        ('topk','out'):[dict(tensor('block IDs','B',ih,'T',budget),dtype='int64')]})
    m={'id':'indexer','title':'MiniMax block-max indexer','kind':'index','count':f'{count} layers','graph':graph(ns,es),
       'states':[{'id':'index_keys','node':'keys','kind':'kv','shape':['B','S',hd],'dtype':'activation','capacity':'growing','count':1,'logical':True}],
       'cost':{'kind':'block_indexer','layers':count,'hidden':d,'index_heads':ih,'index_head_dim':hd,'block_size':block,'topk_blocks':budget},
       'figure_detail':{'lines':[f'{budget} × {block} selected KV slots per group.',
          'Max of all token index scores in a block; local block within budget.']},
       'learning_detail':{'title':'Physical blocks and causal selection','lines':[
          'Index Q has one head per KV group; index K is shared.',
          'Dot-product all visible index keys, with no head-weighted sum.',
          'Mask future/padding keys, pad incomplete blocks to −∞, max-pool within each block.',
          'Blocks anchored to physical KV slots, not valid-token ranks.',
          'Query positions = (arange(len(counts)) + counts[0])[-T:] − 1.',
          'Slot validity: diff(counts) at physical slot minus prefix; clip to last slot.',
          'For visible local blocks in range, set block score to +∞.',
          'Top min(budget, num_blocks) IDs; masked scores become −1.',
          'Expand block b to b × block_size + offsets.',
          'Mask invalid/future/padding expanded IDs to −1; each mask is shared by Q heads in that KV group.']}}
    return attach(m,source,['MiniMaxM3VLIndexer.__init__','MiniMaxM3VLIndexer.forward','select_topk_indices'],[
        (['q','k','rope','keys'],'Project, normalize, rotate and cache shared index K.','MiniMaxM3VLIndexer.forward'),
        (['score','pool','local','topk','out'],'Causal masked dot products, physical block max pooling, local priority and Top-K expansion.','MiniMaxM3VLIndexer.forward')])


def minimax(c,source):
    d,l,q,kv,hd=(c[key] for key in ('hidden_size','num_hidden_layers','num_attention_heads','num_key_value_heads','head_dim'))
    s=c['sparse_attention_config'];flags=s['sparse_attention_freq'];mf=c['moe_layer_freq'];indexed=sum(flags);dense=mf.count(0)
    if not (len(flags)==len(mf)==l and s['sparse_score_type']=='max' and s['sparse_local_block']==1
            and s['sparse_num_index_heads']==kv and c['use_gemma_norm'] and c['qk_norm_type']=='per_head'
            and not c['attention_output_gate'] and c['hidden_act']=='swigluoai' and c['scoring_func']=='sigmoid'):
        raise SpecError('Unreviewed MiniMax M3 variant')
    a=gqa(d,q,kv,hd,l,qk_norm=True,rope_dim=c['rotary_dim'])
    a['title']='Full / block-sparse grouped-query attention' if indexed<l else 'Block-sparse grouped-query attention'
    node(a,'qnorm')['label']='Q zero-centered RMSNorm';node(a,'knorm')['label']='K zero-centered RMSNorm'
    node(a,'attn').update(label='Block-sparse GQA' if indexed==l else 'Full / block-sparse GQA',
        sub=f'{indexed} indexed · {l-indexed} full')
    # Index selection is an optional control input, distinct from stored main K/V.
    node(a,'cache').update(lane=.57,width=.34)
    a['graph']['nodes'].append(n('ids','Block IDs',node(a,'cache')['rank'],.88,.21,
                               f'{s["sparse_topk_blocks"]} / group',shape='text'))
    a['graph']['edges'].append(e('ids','attn',to_frac=.90,kind='control',when={'indexed':True},
        tensors=[dict(tensor('block IDs','B',kv,'T',s['sparse_topk_blocks']),dtype='int64')]))
    for group in a['abstraction']['groups']:
        if group['id']=='attn':
            group['label']='Full / block-sparse GQA' if indexed<l else 'Block-sparse GQA'
            group['sub']=f'{q} Q · {kv} KV · {s["sparse_topk_blocks"]} blocks/group'
    a['cost']['layer_groups']=([{'layers':l-indexed,'indexed':False}] if indexed<l else [])+[
        {'layers':indexed,'indexed':True,'block_size':s['sparse_block_size'],'topk_blocks':s['sparse_topk_blocks']}]
    a['figure_detail']={'lines':[f'{s["sparse_topk_blocks"]} × {s["sparse_block_size"]} slots/group · separate indexer',
        'Original K/V cache grows; selection restricts visible keys.']}
    a.pop('overview_detail',None)
    a['learning_detail']={'title':'Block-sparse attention and cache','lines':[
        'Zero-centered Q/K norm: RMSNorm(x) × (1+w), then partial RoPE.',
        'The indexer chooses blocks independently for every KV group.',
        'Repeat each group’s mask across its Q heads; use the original K/V cache.',
        'Full-attention layers omit block selection. The current block is prioritized within the budget.']}
    a['detail']={'title':'KV cache and block selection','lines':a['learning_detail']['lines']}
    attach(a,source,['MiniMaxM3VLAttention.__init__','MiniMaxM3VLAttention.forward','MiniMaxM3VLRMSNorm.forward'],[
        (['qnorm','knorm','rope'],'Zero-centered per-head normalization and rotary position transform.','MiniMaxM3VLAttention.forward'),
        (['cache','ids','attn'],'Cache all original K/V and restrict attention via group-wise selected blocks.','MiniMaxM3VLAttention.forward')])
    index=minimax_indexer(c,source,indexed)
    m=routed_moe(d,l-dense,c['num_local_experts'],c['num_experts_per_tok'],c['intermediate_size'],
        c['shared_intermediate_size'],'sigmoid_bias',clamp=c['swiglu_limit'],alpha=c['swiglu_alpha'])
    m['overview']=False
    node(m,'act')['sub']='Gate then up · split halves'
    node(m,'shared').update(label='Shared clipped SwiGLU',sub=f"Width {fmt(c['shared_intermediate_size'])}")
    node(m,'weights')['sub']='Normalize selected scores'
    ns,es=m['graph']['nodes'],m['graph']['edges']
    ns.append(n('scale','Scale routed output',node(m,'merge')['rank']+1,.54,.30,f'× {c["routed_scaling_factor"]:g}'))
    for key in ('sum','out'):node(m,key)['rank']+=1
    es.remove(edge(m,'merge','sum'));es.extend([e('merge','scale'),e('scale','sum',to_port='left')])
    m['abstraction']['groups'][1]['members'].append('scale')
    m['learning_detail']['lines']=[
        'Sigmoid scores; bias changes selection only. Normalize original selected probabilities.',
        'Split gate/up projection in contiguous halves.',
        f'Clamp gate above at {c["swiglu_limit"]:g}, clamp up to ±{c["swiglu_limit"]:g}.',
        f'Activated = (up + 1) × gate × sigmoid({c["swiglu_alpha"]:g} × gate).',
        f'Scale the summed routed result by {c["routed_scaling_factor"]:g}, then add shared clipped FFN.']
    m['figure_detail']={'lines':['Clipped SwiGLU: (up + 1) × gate × sigmoid(1.702 × gate)',
                                f'Route with sigmoid; scale routed sum × {c["routed_scaling_factor"]:g}']}
    attach(m,source,['MiniMaxM3VLTopKRouter.forward','MiniMaxM3VLExperts._apply_gate','MiniMaxM3VLSparseMoeBlock.forward'],[
        (['logits','scores','select','weights'],'Bias-based sigmoid selection and normalized original weights.','MiniMaxM3VLTopKRouter.forward'),
        (['act'],'Split gate/up and use clipped activation.','MiniMaxM3VLExperts._apply_gate'),
        (['merge','scale','shared','sum'],'Scale expert sum, then add shared FFN.','MiniMaxM3VLSparseMoeBlock.forward')])
    width=c['dense_intermediate_size']
    f={'id':'dense','title':'Dense clipped SwiGLU','kind':'dense','count':f'{dense} layers','overview':False,
       'graph':graph([input_node(d),n('up','Gate/up projection',1,.5,.72,f'{fmt(d)} → 2 × {fmt(width)}'),
          n('act','Clipped SwiGLU',2,.5,.70,'Split gate/up · (up + 1) × gated SiLU','key'),
          n('down','Down projection',3,.5,.67,f'{fmt(width)} → {fmt(d)}')],
          [e('x','up'),e('up','act'),e('act','down')]),
       'states':[],'cost':{'kind':'ffn','layers':dense,'hidden':d,'width':width,'projections':3},
       'learning_detail':{'lines':m['learning_detail']['lines'][1:4]}}
    attach(f,source,['MiniMaxM3VLDenseMLP.forward'],[(['up','act','down'],'Dense clipped gate/up activation and down projection.','MiniMaxM3VLDenseMLP.forward')])
    types=['indexed_attention' if x else 'full_attention' for x in flags]
    main=serial_main(c,types,('Attention','Block-sparse / full GQA',['gqa','indexer']),
        ('Clipped FFN or MoE',f'{dense} dense · {l-dense} MoE',['dense','moe']),
        norm='Zero-centered RMSNorm',ffn_types=['moe' if x else 'dense' for x in mf])
    main['graph']['groups'][0]['label_right']=f'{indexed} indexed · {l-indexed} full | {dense} dense · {l-dense} MoE'
    main['evidence']=[reference(source,'MiniMaxM3VLDecoderLayer.forward'),reference(source,'MiniMaxM3VLTextModel.forward')]
    return main,[a,index,m,f]


def build(config,name=None):
    c=config.get('text_config',config);meta=config['_diagram']
    kind=c.get('model_type',config.get('model_type'))
    source={'label':meta['source_label'],'url':meta['source_url'],'sha256':meta['source_sha256']}
    main,modules={'mimo_v2':mimo,'mistral_large4_text':mistral_large,'minimax_m3_vl':minimax}[kind](c,source)
    foot='Reviewed text backbone; multimodal encoders, auxiliary heads, checkpoint weights and hardware kernels excluded.'
    if kind=='mimo_v2':
        foot+=' Pinned router supports inference only.'
    return validate_spec({'schema_version':1,'title':name or meta['name'],'subtitle':meta['subtitle'],
        'parameter_summary':meta.get('parameters',''),'summary':f"{main['layers']} layers · D = {fmt(main['hidden'])}",
        'main':main,'modules':modules,'sources':[{'label':meta['config_label'],'url':meta['config_url']},source],
        'footnote':foot})
