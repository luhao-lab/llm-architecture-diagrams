"""Reviewed inference-only and shared-weight text backbones."""
from llm_architecture_diagrams.adapters.builders import annotate_edges,dense_ffn,e,fmt,gdn,gqa,graph,n
from llm_architecture_diagrams.adapters.catalog import routed_moe
from llm_architecture_diagrams.adapters.expanded import attach,node,reference
from llm_architecture_diagrams.adapters.recurrent import glm_kda,glm_mhc
from llm_architecture_diagrams.core.schema import SpecError,validate_spec
from llm_architecture_diagrams.core.semantic_graph import tensor


def kimi_mla(c,source,layers):
    d,h,kr,nope,shared,vd=(c[k] for k in ('hidden_size','num_attention_heads','kv_lora_rank','qk_nope_head_dim','qk_rope_head_dim','v_head_dim'))
    width=nope+shared
    ns=[n('x','Hidden input',0,.5,.64,f'[B,T,{fmt(d)}]',shape='text'),n('q','Direct Q projection',1,.20,.34,f'{h} × {nope}+{shared}'),
        n('kv','KV latent + shared K tail',1,.68,.50,f'{kr}+{shared}'),n('expand','Latent RMSNorm → K/V up',2,.68,.50,f'{h} × ({nope}+{vd})'),
        n('cache','Expanded K/V cache',3,.68,.50,f'K {h}×{width} · V {h}×{vd}','key'),
        n('attn','Causal MLA · NoPE',4,.45,.75,f'QK scale 1/√{width}','key'),n('out','Output projection',5,.45,.58,f'{h*vd:,} → {d:,}')]
    es=[e('x','q',from_frac=.15),e('x','kv',from_frac=.85),e('kv','expand'),e('expand','cache'),
        e('q','attn',to_frac=.18),e('cache','attn',to_frac=.82),e('attn','out')]
    annotate_edges(es,{('x','q'):[tensor('hidden','B','T',d)],('x','kv'):[tensor('hidden','B','T',d)],
        ('kv','expand'):[tensor('KV latent','B','T',kr),tensor('shared K tail','B','T',shared)],
        ('expand','cache'):[tensor('expanded K','B',h,'T',width),tensor('expanded V','B',h,'T',vd)],
        ('q','attn'):[tensor('Q','B',h,'T',width)],('cache','attn'):[tensor('K','B',h,'S',width),tensor('V','B',h,'S',vd)],('attn','out'):[tensor('AV','B','T',h*vd)]})
    m={'id':'mla','title':'NoPE MLA · expanded KV','kind':'attention','count':f'{layers} layers','graph':graph(ns,es),
       'states':[{'id':key,'node':'cache','kind':'kv','shape':['B',h,'S',dim],'dtype':'activation','capacity':'growing','count':1} for key,dim in [('k',width),('v',vd)]],
       'cost':{'kind':'mla','layers':layers,'hidden':d,'heads':h,'qrank':None,'kvrank':kr,'nope':nope,'rope':shared,'value_dim':vd,'cache_layout':'expanded','no_position_encoding':True},
       'figure_detail':{'lines':[f'No rotary transform: the {shared}-dimensional K tail is shared across heads.',f'Cache stores K {width} and V {vd} per head, after expansion.']},
       'learning_detail':{'title':'NoPE and expanded reference cache','lines':[f'Direct Q projection and reshape to {h} heads; use all {width} dimensions for scores.',
           f'Split KV linear output into {kr} latent values and a {shared}-dimensional shared K tail. RMSNorm only the latent; expand to per-head K prefix and V.',
           'RMSNorm(z) = gain × z / √(mean(z²)+ε); broadcast the shared K tail across heads and concatenate. No RoPE despite qk_rope_head_dim field name.',
           'Cache expanded K and V separately before attention. Fused attention may pad V to QK width after the update; return original V width.']}}
    return attach(m,source,['KimiMLAAttention.__init__','KimiMLAAttention.forward'],[(list(x['id'] for x in ns),'Direct Q, NoPE, expanded reference K/V cache and output projection.','KimiMLAAttention.forward')])


def kimi_kda(c,source,layers):
    linear=c['linear_attn_config'];h,hd,k=[linear[x] for x in ('num_heads','head_dim','short_conv_kernel_size')]
    q={'hidden_size':c['hidden_size'],'linear_attn_config':{'num_heads':h,'head_dim':hd,'short_conv_kernel_size':k,'gate_lower_bound':-5}}
    m=glm_kda(q,None,layers)
    node(m,'decay').update(label='Log decay g',sub='−exp(A_log)·softplus(f+dt)')
    m['states'][:1]=[dict(m['states'][0],id='qkv_conv',shape=['B',h*hd,k],count=3)]
    m['learning_detail']['lines']=[
        'Q/K/V use separate short causal convolutions with SiLU. Forget/readout use independent two-linear bottlenecks.',
        'Unbounded log-decay g = −exp(A_log) × softplus(f + dt_bias); one A_log per head and one dt_bias per key coordinate.',
        'The wrapper delegates gate, recurrence and output norm to FLA; the installed FLA revision is unspecified. Equations describe the logical recurrent reference.',
        'The source accepts a 2-D padding mask, unpads via indices/cu_seqlens, and pads output back. T ≤ 64 selects recurrent mode; training requires chunk mode.',
        'Keep three convolution histories and one recurrent matrix per KDA layer; per-head RMSNorm × sigmoid of the output bottleneck before projection.']
    return attach(m,source,['KimiDeltaAttention.__init__','KimiDeltaAttention.forward'],[(list(x['id'] for x in m['graph']['nodes']),'KDA projection, state, two-linear gates, and delegated FLA recurrence.','KimiDeltaAttention.forward')])


def kimi(c,source):
    d,l,first=c['hidden_size'],c['num_hidden_layers'],c['first_k_dense_replace'];linear=c['linear_attn_config']
    full=set(linear['full_attn_layers']);rec=set(linear['kda_layers'])
    if full|rec!=set(range(1,l+1)) or full&rec or not c['mla_use_nope'] or c['q_lora_rank'] is not None or c['num_expert_group']!=1 or c['moe_layer_freq']!=1 or c['moe_router_activation_func']!='sigmoid' or not c['moe_renormalize']:
        raise SpecError('Unreviewed Kimi Linear configuration')
    a=kimi_mla(c,source,len(full));k=kimi_kda(c,source,len(rec))
    m=routed_moe(d,l-first,c['num_experts'],c['num_experts_per_token'],c['moe_intermediate_size'],c['num_shared_experts']*c['moe_intermediate_size'],'sigmoid_bias',scale=c['routed_scaling_factor'],normalizer_eps=1e-20)
    node(m,'scores').update(label='Sigmoid + correction bias',sub='In-place update · FP32')
    node(m,'select').update(label=f'Top-{c["num_experts_per_token"]} corrected scores',sub='Single expert group')
    node(m,'weights').update(label='Gather corrected scores',sub=f'Normalize × {c["routed_scaling_factor"]:g}')
    m['abstraction']['groups'][0]['sub']='Sigmoid · in-place score bias'
    m['figure_detail']['lines']=['Corrected scores used for both expert selection and weights in this pinned implementation.',f'{c["num_experts_per_token"]} / {c["num_experts"]} routed · always-on shared expert']
    m['learning_detail']['lines']=['Compute sigmoid scores in FP32. scores_for_choice is a view of scores: += e_score_correction_bias updates the original tensor in-place.',
         'Select Top-K corrected scores in the single configured expert group; gather weights from the same corrected scores. Normalize if K > 1 using sum + 1e−20, then multiply by route scale.',
         'Routed and shared expert = W_down[SiLU(W_gate x) × W_up x]. No clipping.',
         'The pinned router asserts evaluation mode and routed dispatch is no-grad. Source training implementation is not supplied.']
    attach(m,source,['KimiMoEGate.forward','KimiBlockSparseMLP.forward','KimiSparseMoeBlock.forward','KimiSparseMoeBlock.moe_infer'],[
        (['logits','scores','select','weights'],'In-place bias mutates the scores used to gather weights.','KimiMoEGate.forward'),
        (['up','act','down'],'Unclipped routed SwiGLU.','KimiBlockSparseMLP.forward'),(['merge','shared','sum'],'Weighted routed outputs plus shared expert.','KimiSparseMoeBlock.forward')])
    f=dense_ffn(d,c['intermediate_size'],first);attach(f,source,['KimiMLP.forward'],[(['gate','up','silu','multiply','down'],'Dense SwiGLU.','KimiMLP.forward')])
    main={'kind':'decoder','hidden':d,'layers':l,'vocab':c['vocab_size'],'context':c['model_max_length'],'tied_embeddings':c['tie_word_embeddings'],
       'attention':{'label':'Hybrid attention','sub':f'{len(rec)} KDA · {len(full)} NoPE MLA','kind':'attention','refs':['kda','mla']},
       'ffn':{'label':'SwiGLU FFN','sub':f'{first} dense · {l-first} MoE','kind':'expert','refs':['moe','dense']},
       'schedule':['Layer pattern','3 KDA → 1 NoPE MLA','6 repeats + 2 KDA → 1 MLA'],
       'execution':{'unit':'decoder layer','independent_parameter_layers':l,'executed_layers':l,'parameter_sharing':False,'layer_types':['full_attention' if i in full else 'linear_attention' for i in range(1,l+1)],'ffn_types':['dense']*first+['moe']*(l-first),'embedding_head_shared':c['tie_word_embeddings']},
       'evidence':[reference(source,'KimiDecoderLayer.forward'),reference(source,'KimiLinearModel.forward'),reference(source,'KimiLinearForCausalLM.forward')]}
    return main,[a,k,m,f]


def sense_router(c,settings,source,owned,visits):
    h=settings['streams'];d=c['hidden_size'];steps=settings['iterations']
    m=glm_mhc({'hidden_size':d,'hc_mult':h,'hc_sinkhorn_iters':steps},None,visits)
    m.update(title='Loop-core mHC',count=f'{2*owned} weight sets · {2*visits} visits')
    m['cost']['parameter_layers']=2*owned
    node(m,'weights').update(label='FP32 RMSNorm + affine',sub=f'{h*d:,} → {2*h+h*h}; learned bias')
    node(m,'pre')['sub']='σ(logits)';node(m,'post')['sub']='2σ(logits)'
    node(m,'comb')['sub']=f'{steps} log-space Sinkhorn pairs';node(m,'mix')['sub']='mix @ x'
    m['abstraction']['groups'][1]['sub']='post ⊙ core + mix @ x'
    m['figure_detail']['lines']=[f'{h} streams inside the loop core. Expand at its first layer and mean-reduce at its last layer each pass.',f'Log-space row/column Sinkhorn ({steps} iterations).']
    m['learning_detail']['lines']=['Flatten streams; unweighted RMSNorm with epsilon 1e−6; FP32 affine with learned bias.',
        'Split logits: pre sigmoid, post 2 sigmoid, and N×N mixing logits. No separate gate scales or additive gate epsilon.',
        f'Normalize rows then columns in log space, subtracting logsumexp along each axis, repeat {steps} times; exponentiate.',
        'Collapse: preᵀ @ x × pre_scale. Run D-wide norm and core. Mix = matrix @ original streams; add post-gated branch independently.',
        'Gate/mixing parameters FP32. Cast pre/mix to residual dtype, post to branch dtype for matrix multiplication and addition.',
        'First physical mHC layer replicates hidden to N streams; interior layers flatten streams between calls; the last physical mHC layer takes unweighted mean. This happens on every loop pass.']
    return attach(m,source,['MHCRouter.forward','MHCRouter.merge','sinkhorn','enter','leave','MHCDecoderLayer.forward'],[
        (['weights','pre','post','comb','collapse'],'FP32 affine, independent pre/post logits and log-space row/column Sinkhorn.','MHCRouter.forward'),
        (['mix','expand','sum','out'],' mix @ residual plus post-gated branch.','MHCRouter.merge')])


def sense_loop(c,raw,source,order,start,end,repeat):
    d,l=c['hidden_size'],c['num_hidden_layers'];types=c['layer_types'];h=raw['mhc']['streams']
    ns=[n('x','Embedded tokens',0,.5,.68,f'[B,T,{fmt(d)}]',shape='text'),n('prelude','Prelude',1,.5,.70,f'Layers 1–{start}','key'),
        n('enter','Replicate into streams',2,.36,.58,f'{h} × D'),n('core','Shared core',3,.36,.58,f'Physical layers {start+1}–{end}','key'),
        n('mean','Mean streams',4,.36,.58,f'{h}D → D'),n('coda','Coda',5,.5,.70,f'Layers {end+1}–{l}','key'),n('out','Final hidden',6,.5,.60,shape='text')]
    es=[e('x','prelude'),e('prelude','enter'),e('enter','core'),e('core','mean'),e('mean','coda'),e('coda','out'),
        e('mean','enter',feedback=True,route='right',from_port='right',to_port='right',label=f'{repeat} passes total')]
    for edge in es:
        edge['tensors']=[tensor('streams','B','T',h,d)] if edge['from'] in {'enter','core'} else [tensor('hidden','B','T',d)]
    m={'id':'loop','title':'Shared Loop execution','kind':'other','count':f'{l} weight layers · {len(order)} visits','graph':graph(ns,es),
       'states':[],'cost':{'kind':'structural','layers':len(order),'hidden':d},'execution':{'independent_parameter_layers':end-start,'executed_layers':(end-start)*repeat,'rounds':repeat,'parameter_sharing':True},
       'figure_detail':{'lines':[f'Prelude {start} + core {end-start} × {repeat} + coda {l-end} = {len(order)} visits.',f'Each visit owns a cache slot. Core parameter weights and mHC routers are reused.']},
       'learning_detail':{'title':'Execution identity','lines':['Ordered visits (zero-based): range(0,start) + range(start,end) repeated count times + range(end,L).',
           'The cache layer types follow execution_order; _VisitCache remaps the physical index to the current virtual execution index. No module layer index is mutated.',
           'Expand and collapse mHC streams anew for each core pass; use hidden output of the previous pass as the next input.',
           f'Physical {types.count("linear_attention")} GDN/{types.count("full_attention")} GQA; executed {sum(types[i]=="linear_attention" for i in order)} GDN/{sum(types[i]=="full_attention" for i in order)} GQA.']}}
    return attach(m,source,['execution_plan','SenseNovaLoopTextModel.forward','_VisitCache.__init__','_configure_text_model','enter','leave'],[
        (['prelude','enter','core','mean','coda'],'Repeated core visits with stream reset and independent execution cache slots.','SenseNovaLoopTextModel.forward')])


def sense(raw,source,base):
    c=raw['text_config'];d,l,v=c['hidden_size'],c['num_hidden_layers'],c['vocab_size'];types=c['layer_types'];loop=raw['loop_settings'];settings=raw['mhc']
    start,end,repeat=loop['start'],loop['end'],loop['eval_count'];order=list(range(start))+list(range(start,end))*repeat+list(range(end,l))
    if loop['counts']!=[repeat] or (settings['start'],settings['end'])!=(start,end) or settings['fixed_identity'] or settings['pre_scale']!=1 or len(types)!=l or types!=['linear_attention','linear_attention','linear_attention','full_attention']*(l//4):
        raise SpecError('Unreviewed SenseNova Loop checkpoint')
    rec=sum(types[i]=='linear_attention' for i in order);full=len(order)-rec
    a=gqa(d,c['num_attention_heads'],c['num_key_value_heads'],c['head_dim'],full,gated=True,qk_norm=True,rope_dim=int(c['head_dim']*c['partial_rotary_factor']))
    a['title']='Gated grouped-query attention';a['count']=f'{types.count("full_attention")} weights · {full} visits';a['cost']['parameter_layers']=types.count('full_attention')
    attach(a,base,['Qwen3_5Attention.forward'],[(['qproj','kproj','vproj','qnorm','knorm','rope','cache','attn','sigmoid','mul','out'],'Base Qwen attention and gate; loop cache writes are redirected to execution slots.','Qwen3_5Attention.forward')])
    b=gdn(d,c['linear_num_key_heads'],c['linear_num_value_heads'],c['linear_key_head_dim'],c['linear_value_head_dim'],c['linear_conv_kernel_dim'],rec)
    b['count']=f'{types.count("linear_attention")} weights · {rec} visits';b['cost']['parameter_layers']=types.count('linear_attention')
    attach(b,base,['Qwen3_5GatedDeltaNet.forward','torch_recurrent_gated_delta_rule'],[(['qkv','pre','qk','v','abproj','ab','delta','norm','mul','out'],'Base Qwen Gated DeltaNet and recurrent state.','Qwen3_5GatedDeltaNet.forward')])
    f=dense_ffn(d,c['intermediate_size'],len(order));f['count']=f'{l} weights · {len(order)} visits';f['cost']['parameter_layers']=l
    attach(f,base,['Qwen3_5MLP.forward'],[(['gate','up','silu','multiply','down'],'Shared per-physical-layer FFN weights.','Qwen3_5MLP.forward')])
    mhc=sense_router(c,settings,source,end-start,(end-start)*repeat);loop_m=sense_loop(c,raw,source,order,start,end,repeat)
    labels=[('tokens','Token IDs [B,T]',None),('embed','Token embedding',f'{fmt(d)} dims'),('prelude','Prelude',f'{start} independent layers · 3 GDN + GQA'),
        ('core','Shared core',f'{end-start} physical layers × {repeat} passes'),('coda','Coda',f'{l-end} independent layers · 3 GDN + GQA'),
        ('norm','Final RMSNorm',None),('head','LM head',f'{fmt(d)} → {fmt(v)}'),('logits','Token logits',f'[B,T,{fmt(v)}]')]
    ids=[x[0] for x in labels];ns=[n(i,j,rank,.5,.73,sub,shape='text' if i in {'tokens','logits'} else 'box') for rank,(i,j,sub) in enumerate(labels)]
    next(x for x in ns if x['id']=='prelude').update(refs=['gdn','gqa'],kind='attention',role='strong')
    next(x for x in ns if x['id']=='core').update(refs=['loop','mhc'],kind='other',role='strong')
    next(x for x in ns if x['id']=='coda').update(refs=['dense'],kind='dense',role='key')
    es=[e(a0,b0,tensors=[tensor('IDs','B','T') if a0=='tokens' else tensor('logits','B','T',v) if a0=='head' else tensor('hidden','B','T',d)]) for a0,b0 in zip(ids,ids[1:])]
    main={'kind':'graph','hidden':d,'layers':l,'vocab':v,'context':c['max_position_embeddings'],'tied_embeddings':False,
        'execution':{'unit':'decoder layer','independent_parameter_layers':l,'executed_layers':len(order),'parameter_sharing':True,'layer_types':types,'ffn_types':['dense']*l,'execution_order':order,'embedding_head_shared':False},
        'graph':graph(ns,es,spine=ids,groups=[{'label':f'{l} parameter layers · {len(order)} visits','label_right':'3 GDN : 1 GQA · SwiGLU','nodes':['prelude','core','coda']}]),
        'evidence':[reference(source,'SenseNovaLoopTextModel.forward'),reference(source,'_configure_text_model'),reference(base,'Qwen3_5DecoderLayer.forward')]}
    return main,[a,b,f,mhc,loop_m]


def build(config,name=None):
    meta=config['_diagram'];c=config.get('text_config',config);primary={'label':meta['source_label'],'url':meta['source_url'],'sha256':meta['source_sha256']}
    supplemental=meta.get('supplemental_sources',[])
    if config.get('model_type')=='sensenova_loop':
        base=next(s for s in supplemental if s['url'].endswith('/modeling_qwen3_5.py'))
        main,modules=sense(config,primary,base)
    elif c['model_type']=='kimi_linear':main,modules=kimi(c,primary)
    elif c['model_type']=='deepseek_v41_text':
        from llm_architecture_diagrams.adapters.deepseek41 import build as deepseek_v41
        main,modules=deepseek_v41(c,primary,next(s for s in supplemental if s['url'].endswith('/kernel.py')),next(s for s in supplemental if s['url'].endswith('/engram.py')))
    else:
        from llm_architecture_diagrams.adapters.deepseek4 import deepseek_v4
        main,modules=deepseek_v4(c,primary,next(s for s in supplemental if s['url'].endswith('/kernel.py')))
    return validate_spec({'schema_version':1,'title':name or meta['name'],'subtitle':meta['subtitle'],'parameter_summary':meta.get('parameters',''),
        'summary':f'{main["layers"]} layers · D = {fmt(main["hidden"])}','main':main,'modules':modules,
        'sources':[{'label':meta['config_label'],'url':meta['config_url']},primary]+supplemental,
        'footnote':'Reviewed text backbone and declared logical execution. Hardware kernels, multimodal encoders and auxiliary prediction heads are outside the tested scope.'})
