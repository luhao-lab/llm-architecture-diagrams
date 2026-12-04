"""ERNIE 5.5 text inference, pinned Baidu plugin and vLLM 0.32.0."""
from llm_architecture_diagrams.adapters.builders import annotate_edges, dense_ffn, e, fmt, graph, n
from llm_architecture_diagrams.adapters.deepseek4 import cite
from llm_architecture_diagrams.adapters.expanded import attach, node, reference
from llm_architecture_diagrams.adapters.recurrent import glm_mhc
from llm_architecture_diagrams.core.schema import SpecError, validate_spec
from llm_architecture_diagrams.core.semantic_graph import tensor


def module(mid, title, kind, count, nodes, edges, tensors, cost, lines, states=()):
    return {'id': mid, 'title': title, 'kind': kind, 'count': count,
            'graph': graph(nodes, annotate_edges(edges, tensors)), 'cost': cost,
            'states': list(states), 'learning_detail': {'title': title, 'lines': lines},
            'figure_detail': {'lines': lines[:2]}}


def hca(c, plugin, base, backend, count):
    d,h,hd,qr,g,r,w = (c[k] for k in ('hidden_size','num_attention_heads','head_dim','q_lora_rank','o_groups','o_lora_rank','sliding_window'))
    ns=[n('x','Normalized hidden',0,.5,.65,f'[B,T,{d:,}]',shape='text'),
        n('q','Q latent + RMSNorm',1,.18,.31,f'{d:,} → {qr:,}'),n('kv','Shared KV + RMSNorm',1,.52,.31,f'{d:,} → {hd}'),n('pool','C128 compressor',1,.84,.28,'Independent bank','key'),
        n('qrot','Q up + per-head RMS + RoPE',2,.18,.32,f'{h} × {hd}'),n('local','SWA cache + tail RoPE',2,.53,.31,f'{w} × {hd}','key'),n('bank','Completed global slots',2,.85,.27,f'floor(S/128) × {hd}','key'),
        n('attn','Causal shared-KV attention',3,.5,.77,'Window + all complete groups · sink','key'),
        n('vha','VHA head mixing',4,.5,.62,'I + V Uᵀ · rank 16','key'),n('oa','Inverse RoPE + grouped O',5,.62,.66,f'{g} × ({h*hd//g:,} → {r:,})'),
        n('gate','Q-latent sigmoid gate',5,.13,.25,f'{qr:,} → {g*r:,}'),n('mul','×',6,.5,shape='op'),n('ob','Output projection',7,.5,.69,f'{g*r:,} → {d:,}'),n('out','Attention output',8,.5,.60,shape='text')]
    es=[e('x','q',from_frac=.12),e('x','kv'),e('x','pool',from_frac=.9),e('q','qrot'),e('kv','local'),e('pool','bank'),e('qrot','attn',to_frac=.15),e('local','attn'),e('bank','attn',to_frac=.87),e('attn','vha'),e('vha','oa'),e('q','gate',from_port='left',to_port='left',route='left'),e('gate','mul',to_port='left'),e('oa','mul'),e('mul','ob'),e('ob','out')]
    hidden=tensor('hidden','B','T',d); q=tensor('head vectors','B','T',h,hd); latent=tensor('Q latent','B','T',qr); o=tensor('grouped output','B','T',g*r)
    ts={('x',i):[hidden] for i in ('q','kv','pool')};ts.update({('q','qrot'):[latent],('q','gate'):[latent],('kv','local'):[tensor('KV','B','T',hd)],('pool','bank'):[tensor('compressed KV','B','G',hd)],('qrot','attn'):[q],('local','attn'):[tensor('window KV','B','window',hd)],('bank','attn'):[tensor('global KV','B','G',hd)],('attn','vha'):[q],('vha','oa'):[q],('oa','mul'):[o],('gate','mul'):[o],('mul','ob'):[o],('ob','out'):[hidden]})
    m=module('hca','C128 HCA · gated shared-KV attention','attention',f'{count} layers',ns,es,ts,{'kind':'shared_mqa','hidden':d,'layers':count,'heads':h,'head_dim':hd,'qrank':qr,'output_groups':g,'output_rank':r,'window':w,'gate_qrank_width':g*r,'vha_rank':16,'layer_groups':[{'layers':count,'ratio':128,'indexed':False}]},[
        'One shared K=V vector per token or completed group. Attend to the causal 128-token window and all completed 128-token groups; no learned HCA indexer.',
        'VHA mixes the 64 attention heads before inverse tail RoPE and eight independent output groups. Sigmoid gate from Q latent acts on grouped output before final projection.',
        'Inherited Q path: RMSNorm low-rank Q, project 64×512, per-head unweighted RMSNorm and tail RoPE. Shared KV is projected to 512, RMS-normalized and rotated before paged SWA insert.',
        'Both prefill and decode use paged slot metadata and compressed groups. The BF16 and FP8 backends vary in concrete cache packing; logical state uses activation-width vectors.',
        'HCA uses YaRN at compress_rope_theta; DSA uses plain RoPE at rope_theta. Source is NVIDIA inference.'],
        [{'id':'local','node':'local','kind':'kv','shape':['B','S',hd],'dtype':'activation','capacity':'window','window':w,'count':1,'logical':True}])
    attach(m,base,['DeepseekV4Attention.__init__','DeepseekV4Attention._split_qkv_and_norm','DeepseekV4Attention._fused_qnorm_rope_kv_insert','DeepseekV4Attention._prepare_and_attn'],[(['q','kv','qrot','local'],'Inherited low-rank Q, shared KV, per-head normalization and paged cache write.','DeepseekV4Attention._fused_qnorm_rope_kv_insert'),(['pool','bank'],'Independent compressor and no indexer at C128.','DeepseekV4Attention.__init__')])
    cite(m,backend,'DeepseekV4FlashMLAAttention.forward_mqa',['attn'],'C128 sparse backend reads all complete global slots and local window.')
    cite(m,plugin,'Ernie5_5HCAAttentionMixin.forward',['vha','oa','gate','mul','ob','out'],'VHA and latent-derived gate around inherited grouped output projection.')
    cite(m,plugin,'VHAPostMix.forward',['vha'],'TP=1 folded matrix; TP>1 low-rank head reduction and all-reduce.')
    return m


def compressor(c, base, kernel, count):
    d,hd=c['hidden_size'],c['head_dim'];r=128
    ns=[n('x','Hidden input',0,.5,.65,f'[B,T,{d:,}]',shape='text'),n('v','Value projection',1,.25,.43,f'{d:,} → {hd}'),n('s','Score projection + APE',1,.75,.43,f'{d:,} → {hd}'),n('partial','FP32 partial state',2,.5,.70,f'{r} × {2*hd}','key'),n('pool','Featurewise softmax pool',3,.5,.70,'Across 128 disjoint tokens','key'),n('norm','RMSNorm + group-start RoPE',4,.5,.70,'Last 64 dimensions'),n('out','Completed shared K/V cache',5,.5,.70,f'[B,G,{hd}]','key')]
    es=[e('x','v',from_frac=.15),e('x','s',from_frac=.85),e('v','partial',to_frac=.25),e('s','partial',to_frac=.75),e('partial','pool'),e('pool','norm'),e('norm','out')]
    hidden=tensor('hidden','B','T',d);kv=tensor('feature','B','T',hd);slot=tensor('group vector','B','G',hd)
    m=module('compressor','HCA learned C128 compressor','index',f'{count} layers',ns,es,{('x','v'):[hidden],('x','s'):[hidden],('v','partial'):[kv],('s','partial'):[kv],('partial','pool'):[tensor('projected group','B','G',r,2*hd)],('pool','norm'):[slot],('norm','out'):[slot]}, {'kind':'kv_compressor','hidden':d,'head_dim':hd,'layers':count,'layer_groups':[{'layers':count,'ratio':r,'coff':1}]},[
        'Each HCA layer projects independent values and featurewise scores, adds learned position bias indexed modulo 128, and pools one vector per complete nonoverlapping group.',
        'Incomplete groups retain FP32 value and score state; completed outputs receive RMSNorm and group-start RoPE, then write the layer-specific global KV cache.',
        'Softmax across token slots separately for each of 512 features. APE is learned [128,512]; projection output and accumulation are FP32. CUDA C128 uses a split CuTeDSL compress/norm/rope path.',
        'Storage estimate counts completed slots and a 128-token logical compressor state. Serving page allocation, scratch and quantization overhead depend on backend.'],[
        {'id':'global','node':'out','kind':'kv','shape':['B','G',hd],'dtype':'activation','capacity':'growing','group_size':r,'group_rounding':'floor','count':1,'logical':True},
        {'id':'partial','node':'partial','kind':'conv','shape':['B',r,2*hd],'dtype':'fp32_reference','capacity':'fixed','count':1,'logical':True}])
    attach(m,base,['DeepseekCompressor.__init__','DeepseekCompressor.forward'],[(['v','s','partial','norm','out'],'C128 value/score state, positional offsets and fused write.','DeepseekCompressor.forward')])
    cite(m,kernel,'split_kv_compress_norm_rope_insert_sparse_attn_cutedsl',['pool'],'Disjoint C128 compressor followed by norm, rotation and insertion.')
    return m


def dsa(c, plugin, base, count):
    d,h,qr,kr,nope,rd,vd,w,k=(c[x] for x in ('hidden_size','hybrid_mla_num_attention_heads','hybrid_mla_q_lora_rank','hybrid_mla_kv_lora_rank','hybrid_mla_qk_nope_head_dim','hybrid_mla_qk_rope_head_dim','hybrid_mla_v_head_dim','sliding_window','index_topk'))
    ns=[n('x','Normalized hidden',0,.5,.65,f'[B,T,{d:,}]',shape='text'),n('q','Q latent + RMSNorm',1,.18,.32,f'{qr} dims'),n('kv','KV down + split',1,.52,.32,f'{kr} + {rd}'),n('idx','Lightning indexer',1,.85,.27,f'Top-{k:,} older tokens','key'),n('qrot','Q up + tail RoPE',2,.18,.32,f'{h} × ({nope}+{rd})'),n('cache','Latent cache',2,.53,.31,f'{kr} normed + {rd} RoPE','key'),n('ids','Append local window',2,.85,.27,f'≤ {k+w:,} IDs','key'),n('absorb','Absorb K projection into Q',3,.22,.40,f'{h} × ({kr}+{rd})'),n('attn','Sparse latent MLA + sink',4,.5,.73,f'QK width {kr+rd} · V width {kr}','key'),n('vup','Per-head V up-projection',5,.5,.68,f'{kr} → {vd}'),n('vha','VHA head mixing',6,.62,.60,'I + V Uᵀ'),n('gate','Q-latent sigmoid gate',6,.12,.25,f'{qr} → {h*vd:,}'),n('mul','×',7,.5,shape='op'),n('out','Output projection',8,.5,.70,f'{h*vd:,} → {d:,}')]
    es=[e('x','q',from_frac=.1),e('x','kv'),e('x','idx',from_frac=.9),e('q','qrot'),e('kv','cache'),e('qrot','absorb'),e('idx','ids'),e('absorb','attn',to_frac=.15),e('cache','attn'),e('ids','attn',to_frac=.87,kind='control'),e('attn','vup'),e('vup','vha'),e('q','gate',from_port='left',to_port='left',route='left'),e('gate','mul',to_port='left'),e('vha','mul'),e('mul','out')]
    hidden=tensor('hidden','B','T',d);latent=tensor('Q latent','B','T',qr); av=tensor('per-head values','B','T',h,vd); flat=tensor('flattened values','B','T',h*vd)
    ts={('x',i):[hidden] for i in ('q','kv','idx')};ts.update({('q','qrot'):[latent],('q','gate'):[latent],('kv','cache'):[tensor('KV latent + rope','B','T',kr+rd)],('qrot','absorb'):[tensor('Q','B','T',h,nope+rd)],('idx','ids'):[dict(tensor('older IDs','B','T',k),dtype='int32')],('ids','attn'):[dict(tensor('merged IDs','B','T',k+w),dtype='int32')],('absorb','attn'):[tensor('absorbed Q','B','T',h,kr+rd)],('cache','attn'):[tensor('cache','B','S',kr+rd)],('attn','vup'):[tensor('latent AV','B','T',h,kr)],('vup','vha'):[av],('vha','mul'):[flat],('gate','mul'):[flat],('mul','out'):[flat]})
    m=module('dsa','DSA · sparse absorbed MLA','attention',f'{count} layers',ns,es,ts,{'kind':'mla','hidden':d,'layers':count,'heads':h,'qrank':qr,'kvrank':kr,'nope':nope,'rope':rd,'value_dim':vd,'topk':k+w,'gate_width':h*vd,'gate_from_qrank':True,'absorbed':True,'vha_rank':16},[
        'DSA retains one uncompressed latent row per history token (512 normalized KV + 64 rotary K). The sparse kernel uses absorbed Q and latent V in both prefill and decode.',
        'Indexer selects up to 2,048 tokens strictly older than the 128-token window; append the causal window without duplicate IDs. Scale stays 1/√256, even after Q absorption.',
        'Q projection expands to 64 × 256 (192 NoPE + 64 RoPE). KV up-projection carries independent per-head K_nope and V matrices. Absorb K_nope into Q; multiply attention output by per-head V up-projection.',
        'Apply head mixing, feature gate sigmoid(Wg q_latent) and row-parallel output. The per-head sink contributes denominator only.',
        'Each DSA owns latent and index caches. Shared Top-K and merged-ID buffers are overwritten each DSA invocation; no semantic cross-layer index reuse.'],[{'id':'latent','node':'cache','kind':'kv','shape':['B','S',kr+rd],'dtype':'activation','capacity':'growing','count':1,'logical':True}])
    attach(m,plugin,['Ernie5_5DSAAttention.__init__','Ernie5_5DSAAttention.forward','Ernie5_5DSAAttention._indexer_and_attn','Ernie5_5FlashMLASparseImpl._bf16_flash_mla_kernel'],[(['q','kv','qrot','cache','gate','vha','mul','out'],'Separate DSA dimensions, latent cache, VHA and output gate.','Ernie5_5DSAAttention.forward'),(['idx','ids'],'Run each indexer, append local window then call MLA.','Ernie5_5DSAAttention._indexer_and_attn'),(['attn'],'Sparse flash MLA applies per-head sink.','Ernie5_5FlashMLASparseImpl._bf16_flash_mla_kernel')])
    cite(m,base,'MLAAttention.forward',['absorb','vup'],'Force sparse MQA with absorbed K and V up-projection.')
    cite(m,plugin,'VHAPostMix.forward',['vha'],'Apply head-axis mix after V expansion; TP>1 communicates the rank-16 intermediate.')
    return m


def indexer(c, plugin, count):
    d,h,hd,qr,k,w=(c[x] for x in ('hidden_size','index_n_heads','index_head_dim','hybrid_mla_q_lora_rank','index_topk','sliding_window'))
    ns=[n('qr','Normalized Q latent',0,.20,.36,f'{qr} dims',shape='text'),n('x','Normalized hidden',0,.70,.53,f'{d:,} dims',shape='text'),n('q','Index Q projection',1,.17,.30,f'{h} × {hd}'),n('key','Index K + LayerNorm',1,.50,.30,f'{hd} dims'),n('weight','Head weights',1,.84,.27,f'{h} · /√(H×d)'),n('qrot','Leading RoPE + Hadamard',2,.20,.36),n('cache','Leading RoPE + Hadamard + cache',2,.61,.42,f'[B,S,{hd}]','key'),n('score','Weighted ReLU dot product',3,.50,.75,'Only older causal positions','key'),n('select','Top-K older tokens',4,.50,.65,f'≤ {k:,} IDs'),n('merge','Append causal local window',5,.50,.70,f'≤ {k+w:,} IDs · −1 padding','key'),n('out','MLA selected IDs',6,.50,.62,shape='text')]
    es=[e('qr','q'),e('x','key',from_frac=.2),e('x','weight',from_frac=.8),e('q','qrot'),e('key','cache'),e('qrot','score',to_frac=.2),e('cache','score',to_frac=.65),e('weight','score',from_port='right',to_port='right',route='right'),e('score','select'),e('select','merge'),e('merge','out')]
    ids=lambda n:dict(tensor('IDs','B','T',n),dtype='int32');hidden=tensor('hidden','B','T',d);q=tensor('index Q','B','T',h,hd)
    m=module('indexer','Lightning indexer · older tokens','index',f'{count} layers',ns,es,{('qr','q'):[tensor('Q latent','B','T',qr)],('x','key'):[hidden],('x','weight'):[hidden],('q','qrot'):[q],('key','cache'):[tensor('index K','B','T',hd)],('qrot','score'):[q],('cache','score'):[tensor('index K','B','S',hd)],('weight','score'):[tensor('head weights','B','T',h)],('score','select'):[tensor('older-token scores','B','T','S')],('select','merge'):[ids(k)],('merge','out'):[ids(k+w)]}, {'kind':'dsa_indexer','hidden':d,'layers':count,'qrank':qr,'index_heads':h,'index_head_dim':hd,'exclude_window':w},[
        'Independent per-layer Q and K projections; 64 index heads, each 128-dimensional, one LayerNormed shared K. Apply plain leading 64-d RoPE, then orthonormal Hadamard.',
        'Compute Σ_h w_h ReLU(q_h·k) / √(H×d), excluding the most recent 128 tokens from both prefill and decode metadata. Select up to 2,048 older IDs, append the current causal window.',
        'Index K cache has one row per token; runtime selects FP8 (132 bytes/row) or MXFP4 (68 bytes/row) storage with scales. Logical estimate uses unquantized width.',
        'Base checkpoint does not enable the optional FlashIndexer head gate. Shared int32 buffers are per-forward scratch; their pointers do not imply semantic reuse.'],[{'id':'index_k','node':'cache','kind':'index','shape':['B','S',hd],'dtype':'activation','capacity':'growing','count':1,'logical':True}])
    attach(m,plugin,['Ernie5_5Indexer.__init__','Ernie5_5Indexer.forward','Ernie5_5IndexerMetadataBuilder.build','merge_swa_topk'],[(['q','key','weight','qrot','cache','score','select'],'Index Q/K, head weights, rotation and quantized scoring.','Ernie5_5Indexer.forward'),(['merge','out'],'Append exactly the current local window; pad unused columns with −1.','merge_swa_topk')])
    return m


def moe(c, source, activation, runner, count):
    d,latent,w,E,k=(c[x] for x in ('hidden_size','moe_latent_size','moe_intermediate_size','n_routed_experts','num_experts_per_tok'))
    ns=[n('x','Normalized hidden',0,.5,.65,f'[B,T,{d:,}]',shape='text'),n('route','Two router projections',1,.20,.35,f'{d:,} → 2×{E}'),n('down','Latent down-projection',1,.56,.34,f'{d:,} → {latent:,}'),n('shared','Shared SiTU-GLU',1,.86,.25,f'{d:,} wide'),n('score','Sigmoid each + sum',2,.20,.35,f'{E} scores','key'),n('select','Bias-corrected Top-K',3,.20,.35,f'{k} of {E}','key'),n('expert','Selected latent experts',3,.57,.35,f'{latent:,} → {w:,} → {latent:,}','key'),n('weight','Normalize raw scores × learned scale',4,.20,.37,f'{k} weights'),n('combine','Weighted expert sum',5,.50,.63,f'{latent:,} features','key'),n('up','Latent RMSNorm + up',6,.50,.64,f'{latent:,} → {d:,}'),n('sum','+',7,.5,shape='op'),n('out','FFN output',8,.50,.60,shape='text')]
    es=[e('x','route',from_frac=.1),e('x','down'),e('x','shared',from_frac=.95),e('route','score'),e('score','select'),e('select','expert',kind='control',from_port='right',to_port='left'),e('down','expert'),e('select','weight'),e('score','weight',from_port='left',to_port='left',route='left'),e('expert','combine',to_frac=.75),e('weight','combine',to_frac=.20),e('combine','up'),e('up','sum'),e('shared','sum',route='right',from_port='right',to_port='right'),e('sum','out')]
    hidden=tensor('hidden','B','T',d);lat=tensor('latent','B','T',latent);scores=tensor('scores','B','T',E);ids=dict(tensor('expert IDs','B','T',k),dtype='int32')
    m=module('moe','Multi-router latent MoE · SiTU-GLU','expert',f'{count} layers',ns,es,{('x','route'):[hidden],('x','down'):[hidden],('x','shared'):[hidden],('route','score'):[tensor('logits','B','T',2,E)],('score','select'):[scores],('score','weight'):[scores],('select','expert'):[ids],('select','weight'):[ids],('down','expert'):[lat],('expert','combine'):[tensor('routed outputs','B','T',k,latent)],('weight','combine'):[tensor('weights','B','T',k)],('combine','up'):[lat],('up','sum'):[hidden],('shared','sum'):[hidden],('sum','out'):[hidden]}, {'kind':'moe','hidden':d,'layers':count,'experts':E,'topk':k,'width':w,'latent_dim':latent,'shared_width':w*c['n_shared_experts'],'projections':3,'router_count':2},[
        'Both routers see the full 4,096-wide input. Sum their independent sigmoid scores over 512 experts. Add correction bias for Top-10 IDs; weights use original summed scores normalized then multiplied by learned per-expert scales.',
        'Route in a 2,048-wide latent space. Combine weighted experts before latent RMSNorm and up-projection. The always-on shared expert consumes original 4,096-wide input.',
        'Each routed and shared expert uses SiTU-GLU: gate = 4 tanh(g/4) sigmoid(g), up = 25 tanh(u/25), then gate×up and down projection.',
        'Distributed expert combine/reduce precedes nonlinear latent RMSNorm. Router weights and per-expert scales are checkpoint parameters. Padding rows may select no experts in serving.'],[])
    attach(m,source,['Ernie5_5MoE.__init__','Ernie5_5MoE.forward','split_sigmoid_sum','_ernie5_5_routing_torch','Ernie5_5RoutedOutputTransform.forward'],[(['route','score','select','weight'],'Sum two sigmoid routers; choose corrected IDs and weight original scores.','_ernie5_5_routing_torch'),(['down','expert','shared'],'Separate latent and original-hidden shared expert inputs.','Ernie5_5MoE.forward'),(['combine','up','sum'],'RMSNorm and up after expert combine.','Ernie5_5RoutedOutputTransform.forward')])
    cite(m,activation,'SituAndMul.forward_native',['expert','shared'],'SiTU and soft-clipped up projection.')
    cite(m,runner,'MoERunner.forward',['combine','up','sum'],'Apply post-combine transform before adding the original-width shared expert.')
    return m


def build(c,name=None):
    meta=c['_diagram']; sources=meta['supplemental_sources']; primary={'label':meta['source_label'],'url':meta['source_url'],'sha256':meta['source_sha256']}
    def src(suffix):return next(s for s in sources if s['url'].endswith(suffix))
    att=src('/ernie5_5/nvidia/attention.py'); base=src('/deepseek_v4/attention.py'); mlp=src('/ernie5_5/nvidia/moe.py'); act=src('/layers/activation.py'); runner=src('/runner/moe_runner.py'); mhck=src('/ernie5_5/mhc_kernels.py'); tile=src('/mhc/tilelang_kernels.py')
    l,d,v,hc=(c[k] for k in ('num_hidden_layers','hidden_size','vocab_size','hc_mult')); ratios=c['compress_ratios'][:l]; nh=ratios.count(128); nd=ratios.count(-2); first=c['first_k_dense_replace']
    if len(ratios)!=l or nh+nd!=l or first!=1 or not c['enable_hyper_connections'] or not c['moe_split_feature_routing'] or not c['routed_scaling_factor_learnable'] or c.get('enable_flashindexer',False) or c['multimax']!='lm_head' or c['n_group']!=1 or c['topk_group']!=1 or c['scoring_func']!='sigmoid' or not c['norm_topk_prob']:
        raise SpecError('Unreviewed ERNIE 5.5 configuration')
    m=glm_mhc(c,None,l);m['cost']['final_hc_head']=True;m['cost']['final_pre_collapse']=True
    m['figure_detail']['lines']=[f'{hc} streams → D-wide core → {hc} streams; two independent wrappers per decoder layer.','Final HC head uses a learned sigmoid-weighted sum before RMSNorm.']
    m['learning_detail']['lines']=['Flatten 4 streams and project 16,384 → 24 logits. Normalize logits using reciprocal (sqrt(mean(x²)) + eps) in the pinned pre kernel.', 'Current pre-gate collapses current streams. Current post-gate and Sinkhorn matrix expand branch and mix original residual; no delayed pre-gate.', 'Pre = sigmoid(scale×logit+base)+eps; post = 2 sigmoid(...); residual matrix row-softmax + eps, normalize columns, then 19 row/column pairs.', 'Output stream j = post_j × core + Σ_i comb_ij × input_i. Fused post/pre preserves logical sublayer boundaries.', 'First token embedding is broadcast across four streams. Last FFN post is materialized, then a separate learned HC-head sigmoid-weighted sum; the head norm denominator is sqrt(mean(x²)+eps).']
    attach(m,mhck,['mhc_pre_big_fuse_with_norm_tilelang','mhc_pre_big_fuse_broadcast_with_norm_tilelang'],[(['weights','pre','post','comb','collapse','block'],'Current gate and Sinkhorn mix; fused D-wide RMSNorm.','mhc_pre_big_fuse_with_norm_tilelang')]);cite(m,tile,'mhc_post_tilelang',['expand','mix','sum','out'],'Post expansion plus comb-transpose residual mixing.');cite(m,tile,'hc_head_fuse_tilelang',['out'],'Distinct final learned collapse with its own epsilon convention.')
    f=dense_ffn(d,c['intermediate_size'],first);f['title']='Dense SiTU-GLU';node(f,'silu').update(label='SiTU(gate)',sub='4 tanh(g/4) σ(g)');node(f,'up')['sub']+= ' · 25 tanh(u/25)';f['learning_detail']={'lines':['Soft-clipped gate and up projections, elementwise product, then down projection.']};attach(f,mlp,['Ernie5_5MLP.forward'],[([x['id'] for x in f['graph']['nodes']],'Dense SiTU-GLU forward.','Ernie5_5MLP.forward')]);cite(f,act,'SituAndMul.forward_native',['silu','up','multiply'],'Exact SiTU and soft-clipped up activation.')
    count=f'{nh} HCA / {nd} DSA';nodes=[n('tokens','Token IDs [B,T]',0,.5,.70,shape='text'),n('embed','Token embedding',1,.5,.70,f'{v:,} → {d:,}'),n('expand','Broadcast residual streams',2,.5,.70,f'{hc} × {d:,}'),n('attn','mHC · Attention · mHC update',3,.5,.74,count,'key'),n('ffn','mHC · FFN · mHC update',4,.5,.74,f'{first} dense · {l-first} latent MoE','key'),n('collapse','Learned HC head + RMSNorm',5,.5,.74,f'{hc}D → D'),n('head','LM head + Multimax',6,.5,.74,f'{d:,} → {v:,}'),n('logits','Selected token logits',7,.5,.70,shape='text')]
    nodes[3].update(refs=['hca','dsa','mhc'],kind='attention');nodes[4].update(refs=['moe','dense'],kind='expert');nodes[5].update(refs=['mhc']);nodes[6]['sub']+= ' · learned logit correction';ids=[x['id'] for x in nodes];hidden=tensor('hidden','B','T',d);streams=tensor('streams','B','T',hc,d)
    es=[e(a,b,tensors=[tensor('IDs','B','T') if a=='tokens' else streams if a in {'expand','attn','ffn'} else tensor('logits','B','T',v) if a=='head' else hidden]) for a,b in zip(ids,ids[1:])]
    main={'kind':'graph','hidden':d,'layers':l,'vocab':v,'context':c['max_position_embeddings'],'tied_embeddings':c['tie_word_embeddings'],'graph':graph(nodes,es,spine=ids,groups=[{'label':f'{l} distinct decoder layers','label_right':'DSA at zero-based 7,14,21,28,35,42','nodes':['attn','ffn']}]),'execution':{'unit':'decoder layer','independent_parameter_layers':l,'executed_layers':l,'parameter_sharing':False,'layer_types':['hca' if r==128 else 'dsa' for r in ratios],'ffn_types':['dense']*first+['moe']*(l-first),'embedding_head_shared':c['tie_word_embeddings']},'evidence':[reference(primary,'Ernie5_5Model.forward'),reference(primary,'Ernie5_5DecoderLayer.forward'),reference(primary,'Ernie5_5ForCausalLM.compute_logits'),reference(primary,'Ernie5_5ParallelLMHead.multimax')]}
    modules=[hca(c,att,base,src('/deepseek_v4/nvidia/flashmla.py'),nh),compressor(c,src('/deepseek_v4/compressor.py'),src('/ops/sparse_attn_compress_cutedsl.py'),nh),dsa(c,att,src('/attention/mla_attention.py'),nd),indexer(c,att,nd),m,moe(c,mlp,act,runner,l-first),f]
    overview_notes={
        'hca':['Local window + every complete C128 slot; no learned indexer.','Head-axis VHA, inverse RoPE and gated grouped output.'],
        'compressor':['Independent feature scores + learned positional bias.','Emit one vector per completed group; retain partial FP32 state.'],
        'dsa':['One latent 576-wide KV row per token; absorbed QK/AV.','Top-2,048 older IDs + the latest 128 tokens.'],
        'indexer':['Q/K: leading RoPE, Hadamard, quantization.','Independent index cache per layer; Top-K buffer reused as scratch.'],
        'moe':['Two sigmoid routers; bias only selects IDs.','Combine latent experts before norm/up; shared expert sees D.'],
    }
    for item in modules:
        if item['id'] in overview_notes:
            item['figure_detail']['lines']=overview_notes[item['id']]
    return validate_spec({'schema_version':1,'title':name or meta['name'],'subtitle':meta['subtitle'],'parameter_summary':meta['parameters'],'summary':f'{l} layers · D = {fmt(d)}','main':main,'modules':modules,'sources':[{'label':meta['config_label'],'url':meta['config_url']},primary]+sources,'footnote':'Pinned NVIDIA serving forward. Logical arithmetic/cache estimates exclude allocator, communication and training/backward implementation. MTP is outside the 43-layer target.'})
