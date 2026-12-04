"""Pinned variants with non-uniform expert geometry and different cache contracts."""
from collections import Counter
from copy import deepcopy

from llm_architecture_diagrams.adapters.builders import annotate_edges, dense_ffn, e, fmt, graph, mla, n
from llm_architecture_diagrams.adapters.catalog import _fused_phi, routed_moe
from llm_architecture_diagrams.adapters.expanded import attach, node, reference
from llm_architecture_diagrams.adapters.recurrent import glm_kda
from llm_architecture_diagrams.adapters.advanced import nemotron
from llm_architecture_diagrams.core.schema import SpecError, validate_spec
from llm_architecture_diagrams.core.semantic_graph import tensor

FAMILIES = {'bailing_hybrid', 'phi4mm', 'hy_v4', 'nemotron_h_puzzle'}


def decoder(c, source, prefix, types, ffns, attention, ffn, pattern=None):
    d,l,v=c['hidden_size'],c['num_hidden_layers'],c['vocab_size']
    tied=c.get('tie_word_embeddings',False)
    main={'kind':'decoder','hidden':d,'layers':l,'vocab':v,'context':c['max_position_embeddings'],
          'tied_embeddings':tied,'attention':attention,'ffn':ffn,
          'execution':{'unit':'decoder layer','independent_parameter_layers':l,'executed_layers':l,
                       'parameter_sharing':False,'layer_types':types,'ffn_types':ffns,'embedding_head_shared':tied},
          'evidence':[reference(source,prefix+'DecoderLayer.forward'),reference(source,prefix+'Model.forward')]}
    if pattern:
        main['layer_pattern']=pattern
    return main


def ling_kda(c,source,layers):
    h,hd,k=c['num_attention_heads'],c['head_dim'],c['short_conv_kernel_size']
    m=glm_kda({'hidden_size':c['hidden_size'],'linear_attn_config':{'num_heads':h,'head_dim':hd,
        'short_conv_kernel_size':k,'gate_lower_bound':c['kda_lower_bound']}},None,layers)
    d=c['hidden_size']; width=h*hd
    node(m,'qkv').update(label='Q / K / V linear',sub=f'3 × {fmt(width)}')
    node(m,'f').update(label='Forget projection',sub=f'{fmt(d)} → {fmt(width)}')
    node(m,'z').update(label='Readout projection',sub=f'{fmt(d)} → {fmt(width)}')
    for group in m['abstraction']['groups']:
        if group['id'] in {'fdecay','zgate'}: group['sub']=f'D → {width:,}'+(' · sigmoid' if group['id']=='zgate' else '')
    m['cost']['direct_gates']=True
    m['states'][:1]=[dict(m['states'][0],id='qkv_conv',shape=['B',width,k],count=3)]
    m['learning_detail']['lines']=[
        'Q, K and V have separate causal short convolutions. Forget and readout gates are direct linear projections.',
        'The pinned wrapper delegates the recurrence to Flash Linear Attention; the equations describe its logical reference, not a tested hardware kernel.',
        f'g = {c["kda_lower_bound"]:g} × sigmoid(exp(A_log) × (f + dt_bias)); A_log per head, dt_bias per key coordinate.',
        'Cache keys carry the recurrent matrix; cache values carry the three convolution states.',
        'The source chooses fused recurrent mode for T ≤ 64, otherwise chunk mode; training requires chunk mode. It resets attention_mask to None.',
        'RMSNorm per value head and sigmoid feature gate precede the output linear.']
    p='BailingMoeV3KimiDeltaAttention.forward'
    return attach(m,source,['BailingMoeV3KimiDeltaAttention.__init__',p],[
        (['qkv','conv','norm','f','decay','beta','state','z','gate','readout','mul','out'],
         'Separate projections and convolutions, direct gates, normalized KDA and recurrent/conv state cache.',p)])


def gated_mla(c,source,layers,*,expanded):
    d,h,qr,kr,nope,rope,vd=(c[key] for key in ('hidden_size','num_attention_heads','q_lora_rank','kv_lora_rank','qk_nope_head_dim','qk_rope_head_dim','v_head_dim'))
    a=mla(d,h,qr,kr,nope,rope,vd,layers)
    ns,es=a['graph']['nodes'],a['graph']['edges']
    a['title']='Head-gated MLA' if expanded else 'Elementwise-gated sparse MLA'
    if expanded:
        # The published Ling forward expands both vectors before updating its cache.
        node(a,'cache').update(label='Latent RMSNorm + K RoPE',sub=f'{kr} latent · {rope} rotary')
        node(a,'expand').update(rank=3,label='Expand K/V',sub=f'{h} heads · K {nope+rope} / V {vd}')
        ns.append(n('expanded_cache','Expanded K/V cache',4,.75,.42,f'{h} × ({nope+rope} + {vd})','key'))
        es=[edge for edge in es if (edge['from'],edge['to'])!=('expand','attn')]
        es.extend([e('expand','expanded_cache',tensors=[tensor('K','B',h,'T',nope+rope),tensor('V','B',h,'T',vd)]),
           e('expanded_cache','attn',to_frac=.8,tensors=[tensor('K','B',h,'S',nope+rope),tensor('V','B',h,'S',vd)])])
        for edge in es:
            if (edge['from'],edge['to'])==('cache','expand'):
                edge['tensors']=[tensor('KV latent','B','T',kr),tensor('RoPE key','B','T',rope)]
        node(a,'attn').update(rank=5,label='Causal attention');node(a,'out')['rank']=7
        a['states']=[{'id':key.lower(),'node':'expanded_cache','kind':'kv','shape':['B',h,'S',dim],'dtype':'activation','capacity':'growing','count':1} for key,dim in [('K',nope+rope),('V',vd)]]
        a['cost']['cache_layout']='expanded'; a['detail_anchor']='expanded_cache'
        a['figure_detail']={'lines':['KV low-rank projection, followed by expanded K/V cache.',f'{h} heads · K {nope+rope} dims · V {vd} dims.']}
        a.pop('overview_detail',None); a.pop('detail',None)
    else:
        node(a,'cache').update(label='Latent norm + K RoPE cache')
        node(a,'attn').update(label='Selected-token attention',sub=f'Top-{c["index_topk"]:,} · learned softmax sink')
        ns.append(n('ids','DSA token IDs',3,.08,.15,shape='text'))
        node(a,'qrot').update(lane=.40,width=.31);node(a,'expand').update(lane=.78,width=.34)
        es.append(e('ids','attn',kind='control',to_frac=.1,tensors=[dict(tensor('index IDs','B','T',c['index_topk']),dtype='int32')]))
        node(a,'out')['rank']=6;a['cost']['topk']=c['index_topk']
        a['figure_detail']['lines']=['Shared rotary key and normalized KV latent are stored before expansion.','Index IDs can be reused across layers; each layer keeps its own latent cache.']
    gate_width=h if expanded else h*vd
    for identifier,lane,width in [('q',.24,.40),('qexpand',.24,.40),('kv',.64,.34),('cache',.64,.34),('expand',.64,.34),('expanded_cache',.64,.34)]:
        if any(item['id']==identifier for item in ns):node(a,identifier).update(lane=lane,width=width)
    node(a,'qrot').update(lane=.24 if expanded else .34,width=.40 if expanded else .29)
    if not expanded:node(a,'expand').update(lane=.65,width=.30)
    ns.append(n('gate','Linear + sigmoid',1,.91,.16,f'{h} scalars' if expanded else f'{h} × {vd}'))
    rank=node(a,'attn')['rank']+1
    ns.append(n('mul','×',rank,.50,shape='op'))
    es=[edge for edge in es if (edge['from'],edge['to'])!=('attn','out')]
    es.extend([e('x','gate',from_frac=.96,tensors=[tensor('hidden','B','T',d)]),
               e('gate','mul',from_port='top',to_port='right',tensors=[tensor('gate','B','T',h) if expanded else tensor('gate','B','T',h,vd)]),
               e('attn','mul',tensors=[tensor('AV','B','T',h,vd)]),e('mul','out',tensors=[tensor('AV','B','T',h*vd)])])
    a['graph']['edges']=es;a['cost']['gate_width']=gate_width;a['overview_level']=2
    owner='BailingMoeV3MultiLatentAttention' if expanded else 'HYV4VLAttention'
    a['learning_detail']={'title':'KV representation and gated readout','lines':[
        'Q uses a direct projection.' if qr is None else f'Q down projection → RMSNorm → per-head expansion (rank {qr}).',
        f'Interleaved RoPE on {rope} rotary coordinates; concatenate with {nope} non-rotary coordinates.',
        'RMSNorm(z) = gain × z / √(mean(z²)+ε). Only the KV latent receives RMSNorm; split the shared rotary key, rotate it, expand K(noRoPE)/V from the latent, broadcast rotary K to all heads and concatenate. Reference cache is updated after per-head expansion of K and V.' if expanded else 'Reference cache stores the normalized latent and shared rotary key before per-head expansion.',
        'Gate = sigmoid(W_g x) in FP32 then activation dtype. One scalar per query head multiplies every value coordinate.' if expanded else 'Independent featurewise sigmoid gates multiply the attention output before the output projection.',
        f'Attention: softmax(QKᵀ / √{nope+rope} + causal mask) V. Current queries see past and causal current keys. Text-only path.' if expanded else 'Text-only causal path; no vision encoding.']}
    if expanded:
        variant='Adjacent even/odd pair rotation; output remains interleaved.' if source['url'].endswith('_vl.py') else 'Reorder adjacent pairs into two half-blocks, then apply half-rotation; result stays in half-block layout.'
        a['learning_detail']['lines'].insert(2,variant)
    if not expanded:a['learning_detail']['lines'].append('Pinned config class replaces the checkpoint KV-head field with the Q-head count; the expanded K/V head count is 64 for Hy4. The learned per-head sink adds a softmax logit with zero value.')
    return attach(a,source,[owner+'.__init__',owner+'.forward'],[(list(item['id'] for item in ns),'Forward projections, cache representation, causal attention and sigmoid gate.',owner+'.forward')])


def ling(c,source):
    d,l,group,first=(c[key] for key in ('hidden_size','num_hidden_layers','layer_group_size','first_k_dense_replace'))
    if (l%group or not c['no_kda_lora'] or not c['kda_safe_gate'] or c['gated_attention_proj_granularity_type']!='head_wise'
            or c['num_attention_heads']!=c['num_key_value_heads'] or not c.get('rope_interleave',True)
            or c.get('num_shared_experts',1)!=1 or c.get('rope_scaling') is not None):
        raise SpecError('Unreviewed Ling checkpoint configuration')
    types=['full_attention' if (i+1)%group==0 or i>=l//group*group else 'linear_attention' for i in range(l)]
    full=types.count('full_attention');rec=l-full
    a=gated_mla(c,source,full,expanded=True);kda=ling_kda(c,source,rec)
    m=routed_moe(d,l-first,c['num_experts'],c['num_experts_per_tok'],c['moe_intermediate_size'],c['moe_shared_expert_intermediate_size'],
         'sigmoid_bias',scale=c['routed_scaling_factor'],groups=c['n_group'],top_groups=c['topk_group'],normalizer_eps=1e-20)
    node(m,'act').update(label='SwiGLU · optional clip',sub='Clip after SiLU');node(m,'shared')['sub']+= ' · optional clip'
    limits=[]
    for key,tag in [('expert_swiglu_limit_list','Routed'),('share_expert_swiglu_limit_list','Shared')]:
        values=c[key]
        if len(values)!=l:raise SpecError('Ling clip schedule length mismatch')
        for cap in sorted(set(values)-{0}):
            ids=[str(i+1) for i,x in enumerate(values) if x==cap]
            limits.append(f'{tag}: layers {", ".join(ids)} · cap {cap}')
    m['learning_detail']['lines'][-1:] = ['Partition experts in contiguous groups of E/groups; group score is the sum of its two highest corrected scores. Router linear and sigmoid use FP32. Only selected groups remain eligible.', 'For Top-1, use the original sigmoid score times scale without normalization; for Top-K > 1, normalize selected scores with ε = 1e−20.', 'Let g = SiLU(W_gate x), u = W_up x. For nonzero cap C, E(x) = W_down[min(g,C) × clamp(u,−C,C)]. Zero cap disables clipping.']+limits
    m['figure_detail']['lines'].append('Layer-dependent clipping after SiLU; routed/shared caps can differ.')
    attach(m,source,['BailingMoeV3Gate.forward','BailingMoeV3Gate.group_limited_topk','BailingMoeV3MLP.forward','BailingMoeV3SparseMoeBlock.forward'],[
        (['logits','scores','select','weights'],'Group-limited corrected scores select experts; original scores give weights.','BailingMoeV3Gate.forward'),
        (['up','act','down'],'Apply SiLU before optional per-layer clipping.','BailingMoeV3MLP.forward'),
        (['merge','shared','sum'],'Sum weighted routed experts and shared expert.','BailingMoeV3SparseMoeBlock.forward')])
    f=dense_ffn(d,c['intermediate_size'],first);attach(f,source,['BailingMoeV3MLP.forward'],[(['gate','up','silu','multiply','down'],'Dense layers use unclipped SwiGLU.','BailingMoeV3MLP.forward')])
    main=decoder(c,source,'BailingMoeV3',types,['dense']*first+['moe']*(l-first),
        {'label':'Hybrid attention','sub':f'{rec} KDA · {full} head-gated MLA','kind':'attention','refs':['kda','mla']},
        {'label':'SwiGLU FFN','sub':f'{first} dense · {l-first} MoE','kind':'expert','refs':['moe','dense']},
        {'runs':[{'label':'KDA','count':group-1,'kind':'recurrent'},{'label':'MLA','count':1,'kind':'attention'}],
         'repeats':l//group,'summary':f'{rec} KDA · {full} MLA','annotation':['Cache','KDA state · expanded K/V']})
    return main,[a,kda,m,f]


def phi(c,source):
    d,l,h,kv=c['hidden_size'],c['num_hidden_layers'],c['num_attention_heads'],c['num_key_value_heads'];hd=d//h;rd=int(hd*c['partial_rotary_factor'])
    r=c['rope_scaling'];original=c['original_max_position_embeddings'];target=c['max_position_embeddings']
    if r['type'] not in {'longrope','su','yarn'} or len(r['short_factor'])!=rd//2 or len(r['long_factor'])!=rd//2 or c['sliding_window']<target:
        raise SpecError('Unreviewed Phi multimodal text attention')
    inter=c['intermediate_size']
    a,f=_fused_phi(d,h,kv,hd,inter,l,rope_dim=rd)
    # Q/K/V are slices of a single linear result, with no extra projection.
    for identifier,channels in [('qproj',h*hd),('kproj',kv*hd),('vproj',kv*hd)]:
        node(a,identifier)['sub']=f'{fmt(channels)} channels'
    hidden=tensor('hidden','B','T',d)
    inter_shape=tensor('intermediate','B','T',inter)
    annotate_edges(f['graph']['edges'],{
        ('x','gate_up'):[hidden],('gate_up','gate'):[inter_shape],('gate_up','up'):[inter_shape],
        ('gate','mul'):[inter_shape],('up','mul'):[inter_shape],('mul','down'):[inter_shape],('down','out'):[hidden]})
    node(a,'rope').update(label='Partial LongRoPE',sub=f'{rd} of {hd} dims')
    a['title']='Fused GQA with partial LongRoPE'
    a['abstraction']['groups'][0].update(label='Partial LongRoPE',sub=f'{rd} / {hd} dimensions')
    a['learning_detail']={'title':'LongRoPE frequency selection','lines':[
        'One fused linear projects Q, K and V; slice before reshaping. Rotate the configured first rotary coordinates; the remaining coordinates pass through.',
        f'Choose short factors if sequence length ≤ {original:,}, long factors otherwise; each rotary frequency has its own factor.',
        f'Position length defaults to max(position_ids)+1. Target length {target:,}; rotary scaling multiplies both cosine and sine.',
        'Amplitude = 1 when target length ≤ original length. Duplicate each angle vector by concatenation [angles, angles]. For the rotary slice r=[r₁,r₂], rotate_half(r)=[−r₂,r₁]. Apply r·cos + rotate_half(r)·sin.',
        'Cached K already contains its applied rotary transform; the reference does not retroactively re-rotate old keys when switching factors.'],
        'equations':[{'label':'Frequency','formula':'ωᵢ = 1 / (factorᵢ × θ^(2i / d_rot))'},
                     {'label':'Amplitude','formula':'a = √(1 + ln(L_target / L_original) / ln(L_original))'}]}
    a['figure_detail']['lines']=[f'LongRoPE: {rd}/{hd} dims · short/long threshold {original:,}.']
    attach(a,source,['Phi4MMAttention.forward','Phi4MMLongRoPEScaledRotaryEmbedding.forward','apply_rotary_pos_emb'],[
        (['qkv','qproj','kproj','vproj','cache','attn','out'],'Fused QKV slices, partial rotary and KV cache.','Phi4MMAttention.forward'),
        (['rope'],'Per-frequency short/long factors and amplitude.','Phi4MMLongRoPEScaledRotaryEmbedding.forward')])
    attach(f,source,['Phi4MMMLP.forward'],[(['gate_up','gate','up','mul','down'],'Fused gate/up projection, slice then SiLU multiply.','Phi4MMMLP.forward')])
    main=decoder(c,source,'Phi4MM',['full_attention']*l,['dense']*l,
        {'label':'Grouped-query attention','sub':f'{h} Q · {kv} KV · partial LongRoPE','kind':'attention','refs':['gqa']},
        {'label':'SwiGLU FFN','sub':f'Intermediate {fmt(c["intermediate_size"])}','kind':'dense','refs':['dense']})
    main['evidence'].append(reference(source,'Phi4MMForCausalLM.forward'))
    return main,[a,f]


def hy_indexer(c,source,count):
    d,h,hd,qr,k,rope=(c[key] for key in ('hidden_size','index_n_heads','index_head_dim','q_lora_rank','index_topk','qk_rope_head_dim'))
    ns=[n('q0','Normalized Q latent',0,.19,.30,f'{qr}',shape='text'),n('x','Hidden x',0,.72,.47,f'{d}',shape='text'),
        n('q','Index Q projection',1,.19,.30,f'{h} × {hd}'),n('k','Index K + LayerNorm',1,.50,.30,f'1 × {hd}'),
        n('weight','Head weights',1,.84,.27,f'{h} · scaled linear'),
        n('rope','Partial RoPE on Q / K',2,.35,.62,f'Last {rope} of {hd} dims'),
        n('cache','Index key bank',3,.64,.36,f'One raw key / token','key'),
        n('score','ReLU(QKᵀ)',4,.30,.50,'All valid keys'),n('sum','Weighted head sum',5,.50,.70,'Σ wₕ·ReLU(qₕ·k)','key'),
        n('select','Causal Top-K token IDs',6,.50,.70,f'{k:,} · pad unavailable with −1','key'),n('out','Used by current / shared layers',7,.50,.75,shape='text')]
    es=[e('q0','q'),e('x','k',from_frac=.35),e('x','weight',from_frac=.86),e('q','rope',to_frac=.18),e('k','rope',to_frac=.82),
        e('rope','cache',from_frac=.80),e('rope','score',from_frac=.18,to_frac=.27),e('cache','score',to_frac=.83),
        e('score','sum'),e('weight','sum',from_port='top',from_frac=.95,to_port='right'),e('sum','select'),e('select','out')]
    annotate_edges(es,{('q0','q'):[tensor('q latent','B','T',qr)],('x','k'):[tensor('hidden','B','T',d)],('x','weight'):[tensor('hidden','B','T',d)],
        ('q','rope'):[tensor('q','B','T',h,hd)],('k','rope'):[tensor('k','B','T',1,hd)],('rope','cache'):[tensor('k','B','T',hd)],
        ('rope','score'):[tensor('q','B','T',h,hd)],('cache','score'):[tensor('k','B','S',hd)],('score','sum'):[tensor('scores','B','T',h,'S')],
        ('weight','sum'):[tensor('weights','B','T',h)],('sum','select'):[tensor('scores','B','T','S')],('select','out'):[dict(tensor('IDs','B','T',k),dtype='int32')]})
    m={'id':'indexer','title':'Cross-layer DSA indexer','kind':'index','count':f'{count} independent indexers','overview_level':2,'graph':graph(ns,es),
       'states':[{'id':'index_key','node':'cache','kind':'kv','shape':['B','S',hd],'dtype':'activation','capacity':'growing','count':1,'logical':True}],
       'cost':{'kind':'dsa_indexer','hidden':d,'layers':count,'qrank':qr,'index_heads':h,'index_head_dim':hd},
       'figure_detail':{'lines':[f'{count} indexers; only token IDs are shared across other layers.',f'One {hd}-dimensional index key per valid token.']},
       'learning_detail':{'title':'Shared token selection','lines':['Query uses the already normalized MLA Q latent; index key has FP32 LayerNorm then activation dtype.',
            'Index weights are linear (no softmax), scaled by 1/√H and 1/√d_index. ReLU is applied to raw QK before head reduction.',
            'The indexer runs under no_grad, and selection is causal. Index-key bank is separate from compressed MLA K/V.']}}
    return attach(m,source,['HYV4VLIndexer.__init__','HYV4VLIndexer.forward'],[(list(x['id'] for x in ns),'Detached index score computation, raw token key cache and selection.','HYV4VLIndexer.forward')])


def hy_ihc(c,source):
    d,h,l=c['hidden_size'],c['hc_mult'],c['num_hidden_layers'];eps=c['hc_eps'];mag=c['hc_magnitude']
    ns=[n('x','Residual streams',0,.50,.70,f'[B,T,{h},{fmt(d)}]',shape='text'),n('proj','Flatten → FP32 linear × RMS scale',1,.5,.80,f'{h*d:,} → {2*h}'),
        n('pre','Pre gate',2,.23,.36,'σ(scale·logit + bias)+ε'),n('post','Post gate',2,.74,.36,f'{mag:g}σ(scale·logit+bias)+ε'),
        n('collapse','Weighted stream sum',3,.23,.43,f'{h}D → D'),n('core','RMSNorm + sublayer',4,.23,.43,'Attention or FFN','key'),
        n('expand','Post-scaled output',5,.40,.55,f'D → {h}D'),n('sum','+',6,.5,shape='op'),n('out','Updated streams',7,.5,.66,f'[B,T,{h},{fmt(d)}]',shape='text')]
    es=[e('x','proj'),e('proj','pre',from_frac=.25),e('proj','post',from_frac=.75),e('x','collapse',route='left',from_port='left',to_port='left'),e('pre','collapse'),
        e('collapse','core'),e('core','expand',to_frac=.22),e('post','expand',to_frac=.85),e('expand','sum'),e('x','sum',route='right',from_port='right',to_port='right',residual=True),e('sum','out')]
    streams=tensor('streams','B','T',h,d);hidden=tensor('hidden','B','T',d);gates=tensor('gates','B','T',h)
    annotate_edges(es,{('x','proj'):[streams],('proj','pre'):[gates],('proj','post'):[gates],('x','collapse'):[streams],('pre','collapse'):[gates],
        ('collapse','core'):[hidden],('core','expand'):[hidden],('post','expand'):[gates],('expand','sum'):[streams],('x','sum'):[streams],('sum','out'):[streams]})
    m={'id':'ihc','title':'Independent Hyper-Connection','kind':'other','count':f'{2*l} sublayer wrappers','graph':graph(ns,es),'states':[],
       'cost':{'kind':'ihc','hidden':d,'streams':h,'layers':2*l},
       'figure_detail':{'lines':[f'{h} streams · independent pre/post gates · original residual streams unchanged.'],'equations':[
           {'label':'Collapse','formula':'u = Σᵢ preᵢ xᵢ'},{'label':'Update','formula':'x′ᵢ = xᵢ + postᵢ F(RMSNorm(u))'}]},
       'learning_detail':{'title':'Stream read, write, and final head','lines':[
          f'Flatten streams, perform FP32 linear and multiply by rsqrt(mean(flat²)+RMS epsilon). Split {2*h} logits into pre/post of {h} each.',
          f'Each gate has learned scalar scale and per-stream bias. Pre = sigmoid + {eps:g}; post = {mag:g} × sigmoid + {eps:g}.',
          'Collapse by sum; run RMSNorm and attention/FFN; broadcast through post gate, add original stream independently in FP32 and cast back.',
          f'Final hyper-head has its own {h} × {h*d:,} weights, one scale and {h} biases. Pre-weighted sum, then final RMSNorm; no post gate.']}}
    return attach(m,source,['HYV4VLHyperConnection.forward','HYV4VLDecoderLayer.forward','HYV4VLHyperHead.forward'],[
        (['x','proj','pre','post','collapse'],'FP32 projection, pre/post gates and weighted sum.','HYV4VLHyperConnection.forward'),
        (['core','expand','sum','out'],'Post gate multiplies core result; add each original residual stream.','HYV4VLDecoderLayer.forward')])


def hy(c,source):
    d,l,v,h=c['hidden_size'],c['num_hidden_layers'],c['vocab_size'],c['hc_mult'];idx=c['indexer_types'];ffns=c['mlp_layer_types']
    if len(idx)!=l or idx[0]!='full' or set(idx)-{'full','shared'} or len(ffns)!=l or set(ffns)!={'dense','sparse'} or not c['enable_ihc'] or c['gating_type']!='elementwise' or not c['gated_mla'] or not c['learnable_sink'] or c['n_group']!=1:
        raise SpecError('Unreviewed Hy4 checkpoint')
    full=idx.count('full');first=ffns.count('dense')
    a=gated_mla(c,source,l,expanded=False);index=hy_indexer(c,source,full);hc=hy_ihc(c,source)
    m=routed_moe(d,l-first,c['n_routed_experts'],c['num_experts_per_tok'],c['moe_intermediate_size'],c['moe_intermediate_size']*c['n_shared_experts'],
        'sigmoid_bias',scale=c['routed_scaling_factor'],normalizer_eps=1e-20)
    node(m,'act').update(label='Clipped SwiGLU',sub='Clamp raw gate / up');m['abstraction']['groups'][1]['label']=f'{c["num_experts_per_tok"]} routed clipped SwiGLU experts'
    cap=c['swiglu_limit'];m['learning_detail']['lines'][-1]=f'Routed: E(x) = W_down[SiLU(min(W_gate x,{cap:g})) × clamp(W_up x,−{cap:g},{cap:g})]. Shared and dense experts use ordinary SwiGLU.'
    attach(m,source,['HYV4VLTopkRouter.forward','HYV4VLExperts._apply_gate','HYV4VLMoE.forward'],[
        (['logits','scores','select','weights'],'Biased selection, normalized unbiased sigmoid weights.','HYV4VLTopkRouter.forward'),
        (['up','act','down'],'Clamp raw gate and up before SiLU/product.','HYV4VLExperts._apply_gate'),
        (['merge','shared','sum'],'Add shared expert output.','HYV4VLMoE.forward')])
    f=dense_ffn(d,c['intermediate_size'],first);attach(f,source,['HYV4VLMLP.forward'],[(['gate','up','silu','multiply','down'],'Ordinary dense SwiGLU.','HYV4VLMLP.forward')])
    labels=[('tokens','Token IDs [B,T]',None),('embed','Token embedding',f'D = {fmt(d)}'),('streams','Replicate embedding',f'{h} residual streams'),
        ('hc1','iHC collapse',f'{h}D → D'),('norm1','RMSNorm',None),('attention','Sparse MLA + DSA',f'{full} new · {l-full} shared selections'),
        ('hc2','iHC gated residual add',f'D → {h}D'),('hc3','iHC collapse',f'{h}D → D'),('norm2','RMSNorm',None),
        ('ffn','SwiGLU FFN',f'{first} dense · {l-first} MoE'),('hc4','iHC gated residual add',f'D → {h}D'),
        ('head_collapse','Hyper-head · weighted sum',f'{h}D → D'),('final','Final RMSNorm',None),('head','LM head',f'{fmt(d)} → {fmt(v)}'),('logits',f'Logits [B,T,{fmt(v)}]',None)]
    ids=[x[0] for x in labels];ns=[n(i,label,rank,.50,.73,sub,shape='text' if i in {'tokens','logits'} else 'box') for rank,(i,label,sub) in enumerate(labels)]
    refs={'hc1':(['ihc'],'other'),'hc3':(['ihc'],'other'),'attention':(['mla','indexer'],'attention'),'ffn':(['moe','dense'],'expert')}
    for item in ns:
        if item['id'] in refs:links,kind=refs[item['id']];item.update(refs=links,kind=kind,role='strong')
    stream=tensor('streams','B','T',h,d);hidden=tensor('hidden','B','T',d)
    es=[e(a,b,tensors=[tensor('IDs','B','T') if a=='tokens' else tensor('logits','B','T',v) if a=='head' else stream if a in {'streams','hc2','hc4'} else hidden]) for a,b in zip(ids,ids[1:])]
    es.extend([e('streams','hc2',route='right',from_port='right',to_port='right',tensors=[stream]),e('hc2','hc4',route='right',from_port='right',to_port='right',tensors=[stream])])
    main={'kind':'graph','hidden':d,'layers':l,'vocab':v,'context':c['max_position_embeddings'],'tied_embeddings':False,
        'execution':{'unit':'decoder layer','independent_parameter_layers':l,'executed_layers':l,'parameter_sharing':False,'layer_types':['indexed_attention']*l,'ffn_types':ffns,'embedding_head_shared':False,'residual_streams':h,'indexer_types':idx},
        'graph':graph(ns,es,spine=ids,groups=[{'label':f'{l} independent layers','label_right':f'{full} new index selections','nodes':ids[3:11]}]),
        'abstraction':{'groups':[{'id':'attn_wrap','members':['hc1','norm1','attention','hc2'],'label':'Sparse MLA + DSA','sub':f'{full} indexers · {l-full} reuse','wrapper':{'ref':'ihc','body':'attention','contract':f'{h}D → {h}D'},'width':.75},
             {'id':'ffn_wrap','members':['hc3','norm2','ffn','hc4'],'label':'SwiGLU FFN','sub':f'{first} dense · {l-first} MoE','wrapper':{'ref':'ihc','body':'ffn','contract':f'{h}D → {h}D'},'width':.75}],
             'bundles':[['streams->hc1','streams->hc2'],['hc2->hc3','hc2->hc4']]},
        'evidence':[reference(source,'HYV4VLTextModel.forward'),reference(source,'HYV4VLDecoderLayer.forward')]}
    return main,[a,index,hc,m,f]


def bolt(c,source):
    blocks=c['block_configs'];types=c['layers_block_type']
    if [b['block_type'] for b in blocks]!=types or any(set(b)!={'block_type'} for b in blocks if b['block_type']!='moe'):
        raise SpecError('Unreviewed per-block override')
    groups=Counter((b['n_routed_experts'],b['num_experts_per_tok'],b['moe_intermediate_size']) for b in blocks if b['block_type']=='moe')
    if not groups:raise SpecError('Missing heterogeneous MoE blocks')
    nmin,nmax=min(g[0] for g in groups),max(g[0] for g in groups);wmin,wmax=min(g[2] for g in groups),max(g[2] for g in groups)
    topks={g[1] for g in groups}
    if len(topks)!=1:raise SpecError('Heterogeneous active expert counts require an explicit per-layer graph')
    k=topks.pop();normalized=dict(c,n_routed_experts=nmax,num_experts_per_tok=k,moe_intermediate_size=wmax)
    main,modules=nemotron(normalized,source,expert_symbol='NemotronHMLP.forward')
    m=modules[-1];m['cost']['layer_groups']=[{'layers':count,'experts':ne,'topk':tk,'width':w} for (ne,tk,w),count in sorted(groups.items())]
    m['cost']['heterogeneous']=True
    # The canonical graph is representative; every tensor uses the actual per-layer E/W variables.
    for edge in m['graph']['edges']:
        for t in edge.get('tensors',[]):
            t['shape']=['E' if isinstance(x,int) and x==nmax else 'W' if isinstance(x,int) and x==wmax else x for x in t['shape']]
    node(m,'logits')['sub']=f'{fmt(c["hidden_size"])} → E';node(m,'select')['sub']=f'Top {k} / E';node(m,'expert_in')['sub']=f'Top {k}/E · latent {c["moe_latent_size"]}'
    node(m,'up')['sub']=f'{c["moe_latent_size"]} → W';node(m,'down')['sub']=f'W → {c["moe_latent_size"]}'
    m['abstraction']['groups'][0]['label']=f'Router · Top {k}/E'
    m['figure_detail']['lines']=[f'{k} experts / token; E = {nmin}–{nmax}, W = {wmin:,}–{wmax:,}.',f'Latent {c["moe_latent_size"]} · shared full-width expert {c["moe_shared_expert_intermediate_size"]:,}.']
    m['learning_detail']['lines'] += ['E and W vary by block (1-based indices); the same graph applies to each group.'] + [f'E={ne}, W={w}: '+', '.join(str(i+1) for i,b in enumerate(blocks) if b.get('n_routed_experts')==ne and b.get('moe_intermediate_size')==w) for ne,_,w in sorted(groups)]
    m['learning_illustration']={'kind':'moe',**m['cost'],'experts':nmax,'width':wmax,'example_geometry':True}
    b=modules[0];b['states'][1]['dtype']='activation'
    b['figure_detail']['lines']=[x for x in b['figure_detail']['lines'] if 'Declared SSM cache precision' not in x]+['Pinned generation cache passes model dtype; SSM state follows that dtype.']
    b['learning_detail']={'title':'Mamba cache precision','lines':['The raw checkpoint requests FP32 SSM cache. The pinned reference constructor allocates both convolution and SSM state using its dtype argument; generate passes model dtype. Logical cache estimates therefore follow activation dtype.']}
    b['evidence'].append(reference(source,'NemotronHHybridDynamicCache.__init__'));b['evidence'].append(reference(source,'NemotronHForCausalLM.prepare_inputs_for_generation'))
    main['execution']['block_configs']=blocks
    return main,modules


def build(config,name=None):
    c=config.get('text_config',config.get('llm_config',config));meta=config['_diagram']
    source={'label':meta['source_label'],'url':meta['source_url'],'sha256':meta['source_sha256']}
    main,modules={'bailing_hybrid':ling,'phi4mm':phi,'hy_v4':hy,'nemotron_h_puzzle':bolt}[c['model_type']](c,source)
    return validate_spec({'schema_version':1,'title':name or meta['name'],'subtitle':meta['subtitle'],'parameter_summary':meta.get('parameters',''),
        'summary':f'{main["layers"]} layers · D = {fmt(main["hidden"])}','main':main,'modules':modules,
        'sources':[{'label':meta['config_label'],'url':meta['config_url']},source],
        'footnote':'Reviewed text-only reference backbone; multimodal encoders, auxiliary prediction heads and hardware kernels are outside this scope.'})
