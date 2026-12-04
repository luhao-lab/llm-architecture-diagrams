"""DeepSeek V4's pinned inference reference (shared K/V and compressed slots)."""
from collections import Counter

from llm_architecture_diagrams.adapters.builders import annotate_edges,e,fmt,graph,n
from llm_architecture_diagrams.adapters.catalog import routed_moe
from llm_architecture_diagrams.adapters.expanded import attach,node,reference
from llm_architecture_diagrams.adapters.recurrent import glm_mhc
from llm_architecture_diagrams.core.schema import SpecError
from llm_architecture_diagrams.core.semantic_graph import tensor


def cite(module,source,symbol,targets,statement):
    ref=reference(source,symbol)
    module['evidence'].append(ref)
    module['claims'].append({'targets':targets,'statement':statement,'status':'source-verified','evidence':ref})


def v4_attention(c,source,kernel,counts):
    d,l,h,hd,qr,rd,groups,rank,win=(c[k] for k in ('hidden_size','num_hidden_layers','num_attention_heads','head_dim','q_lora_rank','qk_rope_head_dim','o_groups','o_lora_rank','sliding_window'))
    ns=[n('x','Normalized input',0,.50,.68,f'[B,T,{fmt(d)}]',shape='text'),n('q','Q down + RMSNorm',1,.18,.32,f'{d:,} → {qr:,}'),
        n('kv','Shared K/V linear',1,.53,.31,f'{d:,} → {hd}'),n('compress','Featurewise compressor',1,.85,.27,'Only compressed layers','key'),
        n('qrot','Expand Q + RMS scale + RoPE',2,.18,.32,f'{h} × {hd}'),n('kvrot','RMSNorm + RoPE',2,.53,.31,f'Last {rd} dims'),
        n('window','Raw KV ring',3,.53,.31,f'{win} slots','key'),n('pooled','Completed compressed slots',3,.85,.27,'Ratio 4 / 128','key'),
        n('ids','Causal selected IDs',4,.85,.27,'Window + compressed',shape='text'),
        n('attn','Selected-slot MQA + sink',5,.49,.75,f'{h} Q heads · shared K = V','key'),
        n('unrope','Inverse RoPE on AV tail',6,.49,.70,f'Last {rd} dims'),
        n('oa','Grouped output projection',7,.49,.70,f'{groups} × ({h*hd//groups:,} → {rank:,})'),
        n('ob','Merge groups + linear',8,.49,.70,f'{groups*rank:,} → {d:,}'),n('out','Attention output',9,.49,.70,f'[B,T,{d:,}]',shape='text')]
    es=[e('x','q',from_frac=.12),e('x','kv'),e('x','compress',from_frac=.94),e('q','qrot'),e('kv','kvrot'),e('kvrot','window'),e('compress','pooled'),e('window','ids',kind='control',route='direct'),e('pooled','ids',kind='control'),
        e('qrot','attn',to_frac=.16),e('window','attn',to_frac=.58),e('pooled','attn',to_frac=.78),e('ids','attn',kind='control',to_frac=.94),e('attn','unrope'),e('unrope','oa'),e('oa','ob'),e('ob','out')]
    hidden=tensor('hidden','B','T',d);q=tensor('Q','B','T',h,hd);kv=tensor('shared K/V','B','T',hd)
    annotate_edges(es,{('x','q'):[hidden],('x','kv'):[hidden],('x','compress'):[hidden],('q','qrot'):[tensor('Q latent','B','T',qr)],('kv','kvrot'):[kv],('kvrot','window'):[kv],('compress','pooled'):[tensor('pooled K/V','B','G',hd)],('qrot','attn'):[q],('window','ids'):[tensor('valid raw slot IDs','B','T','window')],('pooled','ids'):[tensor('eligible groups','B','G')],('window','attn'):[tensor('window K/V','B','window',hd)],('pooled','attn'):[tensor('pooled K/V','B','G',hd)],('ids','attn'):[dict(tensor('selected slots','B','T','N'),dtype='int32')],('attn','unrope'):[q],('unrope','oa'):[tensor('grouped AV','B','T',groups,h*hd//groups)],('oa','ob'):[tensor('output latent','B','T',groups,rank)],('ob','out'):[hidden]})
    # Pooling and compressed-slot edges occur in the two compressed layer types.
    for edge in es:
        if edge['from'] in {'compress','pooled'} or edge['to']=='compress':edge['when']={'compressed':True}
    cost={'kind':'shared_mqa','layers':l,'hidden':d,'heads':h,'head_dim':hd,'qrank':qr,'output_groups':groups,'output_rank':rank,'window':win,'index_topk':c['index_topk'],
          'layer_groups':[{'layers':count,'ratio':r,'compressed':bool(r)} for r,count in sorted(counts.items())]}
    m={'id':'mqa','title':'Window + compressed shared K/V attention','kind':'attention','count':f'{l} layers','graph':graph(ns,es),'overview_level':2,
       'cost':cost,'states':[{'id':'window','node':'window','kind':'kv','shape':['B','S',hd],'dtype':'activation','capacity':'window','window':win,'count':1,'logical':True}],
       'figure_detail':{'lines':[f'{counts.get(0,0)} sliding only · {counts.get(4,0)} CSA (indexed ×4) · {counts.get(128,0)} HCA (all ×128).',
          'One shared vector serves as both K and V; pooled cache and indexer are separate modules.']},
       'learning_detail':{'title':'Shared-value attention and grouped O','lines':[
           'Q latent RMSNorm has learned gain; expand Q then apply unweighted per-head RMS normalization.',
           f'RoPE acts on the last {rd} of {hd} dims. Sliding-only layers use base θ; compressed layers use compression θ and YaRN.',
           'Raw K/V are one vector, not two projections. RMS-normalize, rotate tail, then keep a local ring. Compressed K/V are also shared vectors.',
           f'At query position t (1-based), attend up to min(t,{win}) raw tokens plus completed groups floor(t/r). Ratio 4 selects at most {c["index_topk"]:,} learned compressed IDs; ratio 128 uses all complete groups. Both can overlap recent raw tokens.',
           'Attention = Σ exp(q·kv/√d) kv / (Σ exp(q·kv/√d) + exp(sink_h)); invalid ID −1 is masked. A learned per-head sink contributes only to denominator.',
           'Inverse RoPE on the readout tail at current query position. The grouped O projection uses independent matrices per group, then one dense projection back to D.',
           'Source prefill stores the latest window in a ring; decode writes position modulo window. Cache allocation in inference is preallocated to configured runtime capacity; estimates count logically visible slots. QAT quantization simulations and serving GEMMs are outside the arithmetic estimate.']}}
    m['abstraction']={'groups':[{'id':'qprep','members':['q','qrot'],'label':'Low-rank Q + RoPE','sub':f'{qr:,} → {h} × {hd}','lane':.18,'width':.32},
        {'id':'raw','members':['kv','kvrot','window'],'label':'Shared raw K/V ring','sub':f'{win} tokens × {hd}','lane':.53,'width':.31},
        {'id':'comp','members':['compress','pooled'],'label':'Optional compression','sub':'ratio 4 / 128','lane':.85,'width':.27,'role':'key'},
        {'id':'oproj','members':['unrope','oa','ob'],'label':'Inverse RoPE + grouped O','sub':f'{groups} × rank {rank:,} → D','lane':.49,'width':.70}]}
    attach(m,source,['Attention.__init__','Attention.forward','get_window_topk_idxs','get_compress_topk_idxs','apply_rotary_emb'],[(list(item['id'] for item in ns if item['id']!='attn'),'Projection, shared KV, sliding/compressed selection and grouped output.','Attention.forward')])
    cite(m,kernel,'sparse_attn_kernel',['attn'],'Selected indices gather the same K/V vectors; learned sink contributes softmax denominator.')
    return m


def compressor(c,source,counts):
    d,hd,rd=c['hidden_size'],c['head_dim'],c['qk_rope_head_dim'];groups={r:n0 for r,n0 in counts.items() if r}
    ns=[n('x','Hidden input',0,.50,.62,f'[B,T,{fmt(d)}]',shape='text'),n('v','KV feature projection',1,.25,.42,'C × d_h'),n('g','Gate projection + position bias',1,.75,.43,'C × d_h'),
        n('group','Complete token groups',2,.50,.74,'r tokens · overlap for r=4'),n('pool','Featurewise softmax weighted sum',3,.50,.76,'Softmax across token slots','key'),
        n('norm','RMSNorm + group-start RoPE',4,.50,.70,f'Last {rd} dims'),n('out','Completed shared K/V slots',5,.50,.70,f'[B,G,{hd}]','key')]
    es=[e('x','v',from_frac=.15),e('x','g',from_frac=.85),e('v','group',to_frac=.25),e('g','group',to_frac=.75),e('group','pool'),e('pool','norm'),e('norm','out')]
    annotate_edges(es,{('x','v'):[tensor('hidden','B','T',d)],('x','g'):[tensor('hidden','B','T',d)],('v','group'):[tensor('projected features','B','T','CD')],('g','group'):[tensor('gate logits','B','T','CD')],('group','pool'):[tensor('group values','B','G','CR',hd),tensor('group logits','B','G','CR',hd)],('pool','norm'):[tensor('pooled','B','G',hd)],('norm','out'):[tensor('pooled KV','B','G',hd)]})
    states=[]
    for r,count in sorted(groups.items()):
        coff=2 if r==4 else 1
        states.extend([{'id':f'bank_{r}','node':'out','kind':'kv','shape':['B','G',hd],'dtype':'activation','capacity':'growing','group_size':r,'group_rounding':'floor','layer_count':count,'logical':True,'count':1},
          {'id':f'pool_tail_{r}','node':'group','kind':'conv','shape':['B',coff*r,coff*hd],'dtype':'fp32_reference','capacity':'fixed','layer_count':count,'count':2}])
    m={'id':'compressor','title':'Learned KV compression','short_title':'KV compressor','kind':'index','count':f'{sum(groups.values())} layers','graph':graph(ns,es),'cost':{'kind':'kv_compressor','hidden':d,'head_dim':hd,'layers':sum(groups.values()),'layer_groups':[{'layers':cnt,'ratio':r,'coff':2 if r==4 else 1} for r,cnt in sorted(groups.items())]},'states':states,
       'figure_detail':{'lines':['CSA r=4: pool previous group first-half + current group second-half. HCA r=128: current group only.','Compression weights vary per feature and token; one slot emitted per complete group.']},
       'learning_detail':{'title':'Exact overlapping pool','lines':[
           'Project input in FP32 into C×d_h values and logits. Add learned position bias indexed by offset modulo r. C=2 for r=4, C=1 for r=128.',
           'For r=4, split projected channels into two halves: first half of previous complete group (absent at first group, score −∞), second half of current group. Pool 2r slots, separately for each output feature.',
           'For r=128, use r current-group slots. Pool output per feature = Σ softmax(gate + position_bias across slots) × value.',
           'Incomplete tail never emits a slot; retain FP32 value and score states of [C*r,C*d_h]. On overlap completion, copy current raw projected group into previous-group bank.',
           'Apply RMSNorm on output in activation dtype, RoPE on the tail using position of first token of the complete group. Store at floor(t/r)−1.',
           'Main compressed K/V and indexer compressed key use independent projections and caches. Indexer additionally uses a Hadamard rotation and simulated FP4.']}}
    return attach(m,source,['Compressor.__init__','Compressor.overlap_transform','Compressor.forward'],[(list(item['id'] for item in ns),'Separate value/gate projections, featurewise overlapping or nonoverlapping pooling, complete-group cache.','Compressor.forward')])


def indexer(c,source,count):
    d,h,hd,qr,rd,k=(c[x] for x in ('hidden_size','index_n_heads','index_head_dim','q_lora_rank','qk_rope_head_dim','index_topk'))
    ns=[n('qr','Q latent',0,.18,.28,f'[B,T,{qr}]',shape='text'),n('x','Hidden input',0,.65,.62,f'[B,T,{d}]',shape='text'),
        n('q','Index Q up + RoPE',1,.18,.29,f'{h} × {hd}'),n('pool','Index compressor',1,.50,.31,'Ratio 4 · independent','key'),n('weight','Head weights',1,.85,.25,f'{h} · /√(H×d)'),
        n('qrot','Hadamard + FP4 simulation',2,.18,.31),n('cache','Compressed index key bank',2,.59,.43,f'floor(S/4) × {hd}'),
        n('score','ReLU index dot products',3,.35,.64,'One score / index head / group'),n('sum','Weighted head sum',4,.48,.70,'Σ_h w_h ReLU(q_h·k)','key'),
        n('topk','Causal Top-K groups',5,.48,.70,f'At most {k:,} complete groups','key'),n('out','Compressed KV IDs + offset',6,.48,.70,shape='text')]
    es=[e('qr','q'),e('q','qrot'),e('x','pool',from_frac=.2),e('x','weight',from_frac=.85),e('pool','cache'),e('qrot','score',to_frac=.2),e('cache','score',to_frac=.8),e('score','sum'),e('weight','sum',from_port='top',from_frac=.8,to_port='right'),e('sum','topk'),e('topk','out')]
    annotate_edges(es,{('qr','q'):[tensor('Q latent','B','T',qr)],('q','qrot'):[tensor('Q','B','T',h,hd)],('x','pool'):[tensor('hidden','B','T',d)],('x','weight'):[tensor('hidden','B','T',d)],('pool','cache'):[tensor('index key','B','G',hd)],('qrot','score'):[tensor('Q','B','T',h,hd)],('cache','score'):[tensor('index keys','B','G',hd)],('score','sum'):[tensor('score','B','T',h,'G')],('weight','sum'):[tensor('weights','B','T',h)],('sum','topk'):[tensor('score','B','T','G')],('topk','out'):[tensor('IDs','B','T','N')]})
    m={'id':'indexer','title':'CSA learned compressed-slot indexer','kind':'index','count':f'{count} layers','graph':graph(ns,es),'overview':False,
       'cost':{'kind':'v4_indexer','hidden':d,'layers':count,'qrank':qr,'index_heads':h,'index_head_dim':hd,'group_size':4,'topk':k},
       'states':[{'id':'index_bank','node':'cache','kind':'kv','shape':['B','G',hd],'dtype':'activation','capacity':'growing','group_size':4,'group_rounding':'floor','logical':True,'count':1},
           {'id':'index_tail','node':'pool','kind':'conv','shape':['B',8,2*hd],'dtype':'fp32_reference','capacity':'fixed','count':2}],
       'figure_detail':{'lines':['Index keys have independent overlapping compressor; transformed scores select pooled K/V positions.']},
       'learning_detail':{'title':'Compressed-slot selection','lines':['Q from normalized main query latent → independent Q up → tail RoPE → Hadamard rotation → FP4 simulation.',
           'Index key bank from independent ratio-4 compressor, normalized and rotated with group-start RoPE, Hadamard and FP4 simulation.',
           'Head weights are unrestricted linear values scaled by 1/√(H×d_index). Sum ReLU(Q·K) × head weight; all-reduce in TP.',
           'Each query can select only groups already complete at that token. Select top min(K, floor(total/4)) globally, then mask unavailable scores to ID −1. Offset by raw prefill sequence length or fixed decode window.']}}
    return attach(m,source,['Indexer.__init__','Indexer.forward','Compressor.forward'],[(list(x['id'] for x in ns),'Separate pooled index key, weighted ReLU score and causal compressed-slot Top-K.','Indexer.forward')])


def v4_mhc(c,source,kernel):
    m=glm_mhc(c,None,c['num_hidden_layers']);h=c['hc_mult']
    m['cost']['final_hc_head']=True
    m['figure_detail']['lines']=[f'{h} streams throughout text backbone, two independent wrappers per layer. Final learned pre-gated head collapse.']
    m['learning_detail']['lines'][-1]='Final head: its own N×(ND) linear, scalar scale and N bias; pre = sigmoid(normalized logits × scale + bias) + hc_eps. Weighted sum then final RMSNorm; no mean.'
    attach(m,source,['Block.hc_pre','Block.hc_post','Block.forward','ParallelHead.hc_head'],[
        (['weights','pre','post','comb','collapse'],'FP32 normalized stream projection and split gates.','Block.hc_pre'),(['block','expand','mix','sum','out'],'Post-gated branch + comb-transposed original residual.','Block.hc_post')])
    cite(m,kernel,'hc_split_sinkhorn_kernel',['pre','post','comb'],'Scaled sigmoid gates and row softmax + epsilon, column normalize, then row/column iterations.')
    return m


def v4_moe(c,source,hash_routing=True):
    d,l,e_count,k,w,scale,cap=(c[x] for x in ('hidden_size','num_hidden_layers','n_routed_experts','num_experts_per_tok','moe_intermediate_size','routed_scaling_factor','swiglu_limit'))
    m=routed_moe(d,l,e_count,k,w,w,'sigmoid_bias',scale=scale)
    node(m,'scores').update(label='Sqrt-softplus scores',sub='s = √softplus(logits)')
    if hash_routing:
        node(m,'select').update(label='Hash IDs or Top-K',sub=f'First {c["num_hash_layers"]} hash · rest s+b')
        m['graph']['nodes'].extend([n('tokens','Token IDs',0,.08,.15,shape='text'),n('tid','Hash table',2,.08,.15,f'{c["vocab_size"]:,} × {k}')])
        m['graph']['edges'].append(e('tokens','tid',tensors=[tensor('Token IDs','B','T')]))
        m['graph']['edges'].append(e('tid','select',kind='control',from_port='right',to_port='left',tensors=[dict(tensor('expert IDs','B','T',k),dtype='int32')]))
    else:
        node(m,'select').update(label=f'Top-{k} by s + bias',sub='Bias selects only')
    for identifier in ('logits','scores','select','weights'):
        node(m,identifier).update(lane=.30,width=.25)
    for edge in m['graph']['edges']:
        if (edge['from'],edge['to'])==('scores','weights'):
            edge.update(from_port='top',from_frac=.08,to_port='left',route='left')
    for identifier in ('expert_in','up','act','down','merge'):
        node(m,identifier).update(lane=.60,width=.27)
    node(m,'act').update(label='Clipped SwiGLU',sub=f'Raw gate max {cap:g} · up ±{cap:g}')
    node(m,'down').update(label='Down projection',sub=f'{w:,} → {d:,}')
    node(m,'merge').update(label='Sum routed outputs',sub='Σ Eⱼ')
    node(m,'shared').update(label='Shared clipped SwiGLU',sub=f'{w:,} width')
    ns=m['graph']['nodes'];es=m['graph']['edges'];r=node(m,'act')['rank']
    for item in ns:
        if item['rank']>r:item['rank']+=1
    ns.append(n('weight_act','Apply routing weight',r+1,.60,.27,'pⱼ × activated features'))
    es[:]=[edge for edge in es if (edge['from'],edge['to']) not in {('act','down'),('weights','merge')}]
    es.extend([e('act','weight_act',tensors=[tensor('activated','B','T',k,w)]),e('weights','weight_act',from_port='top',to_port='left',label='pⱼ',tensors=[tensor('routing weights','B','T',k)]),e('weight_act','down',tensors=[tensor('weighted intermediate','B','T',k,w)])])
    if hash_routing:
        m['abstraction']['groups'][0]['members'].append('tid');m['abstraction']['groups'][0]['sub']='Hash table or √softplus + bias'
    else:
        m['abstraction']['groups'][0]['sub']='√softplus + selection bias'
    m['abstraction']['groups'][1]['members'].append('weight_act');m['abstraction']['groups'][1]['label']=f'{k} routed clipped SwiGLU experts'
    if hash_routing:
        m['figure_detail']['lines']=[f'First {c["num_hash_layers"]} layers: token ID → fixed expert ID table. Remaining layers use corrected Top-K.',f'Weights use original √softplus scores × {scale:g}; apply before down-projection.']
        m['learning_detail']['lines']=['FP32 router logits → sqrt(softplus). First hash layers look up fixed expert IDs by input token ID. Other layers select Top-K from s + learned correction bias.',
             'Gather original scores for selected experts. Normalize by selected sum (no epsilon in source), then multiply by route scale.',
             f'Routed and shared SwiGLU: clamp raw gate only above at {cap:g}; clamp up symmetrically to ±{cap:g}; then SiLU(gate) × up.',
             'For routed experts multiply by routing weight before down-projecting, cast intermediate to input dtype, and sum in FP32. Shared expert is always active, with same clipping but no router weight.',
             'TP/EP distribution and FP4/FP8 kernels are excluded from logical arithmetic.']
    else:
        m['overview']=False
        m['figure_detail']['lines']=[f'All {l} layers use learned Top-{k} selection. Text/image correction biases are separate.',f'Gather original √softplus scores; normalize + 1e−20; multiply by {scale:g} and apply before down projection.']
        m['learning_detail']['lines']=['FP32 router logits / gate temperature (default 1), then sqrt(softplus). Select Top-K using original score plus correction bias for text or image.', 'Gather original scores; when K>1, normalize by selected sum + 1e−20, then multiply by routing scale.', f'Clip raw gate above at {cap:g}; clip up symmetrically to ±{cap:g}. Apply SiLU(gate) × up, and multiply each routed intermediate by its weight before down projection.', 'Sum routed outputs in FP32 and add one always-on shared expert with the same clipping.']
    return attach(m,source,['Gate.forward','Gate.__init__','Expert.forward','MoE.forward'],[
        (['logits','scores','select','weights']+(['tid'] if hash_routing else []),'Hash ID table or biased Top-K selection, normalized original scores.' if hash_routing else 'Learned biased Top-K selection and normalized original scores.','Gate.forward'),(['up','act','weight_act','down'],'Clip, activate, scale by route weight before down-projection.','Expert.forward'),(['merge','sum','shared'],'Sum routed experts and shared expert.','MoE.forward')])


def v4_main(c,source,counts):
    d,l,v,h=c['hidden_size'],c['num_hidden_layers'],c['vocab_size'],c['hc_mult']
    pattern=f'{counts.get(4,0)} CSA · {counts.get(128,0)} HCA'+(f' · {counts[0]} SWA' if counts.get(0) else '')
    labels=[('tokens','Token IDs [B,T]',None),('embed','Token embedding',f'D = {fmt(d)}'),('streams','Replicate embedding',f'{h} residual streams'),
        ('hc1','mHC collapse',f'{h}D → D'),('norm1','RMSNorm',None),('attention','Window + compressed MQA',pattern),('hc2','mHC expand + residual mix',f'D → {h}D'),
        ('hc3','mHC collapse',f'{h}D → D'),('norm2','RMSNorm',None),('ffn','Clipped SwiGLU MoE',f'First {c["num_hash_layers"]} hash · rest learned'),('hc4','mHC expand + residual mix',f'D → {h}D'),
        ('head_collapse','Hyper-head weighted sum',f'{h}D → D'),('final','Final RMSNorm',None),('head','LM head · last token',f'{d:,} → {v:,}'),('logits','Logits',f'[B,{v:,}]')]
    ids=[x[0] for x in labels];ns=[n(i,label,rank,.50,.73,sub,shape='text' if i in {'tokens','logits'} else 'box') for rank,(i,label,sub) in enumerate(labels)]
    refs={'hc1':(['mhc'],'other'),'hc3':(['mhc'],'other'),'attention':(['mqa','compressor','indexer'],'attention'),'ffn':(['moe'],'expert')}
    for item in ns:
        if item['id'] in refs:links,kind=refs[item['id']];item.update(refs=links,kind=kind,role='strong')
    stream=tensor('streams','B','T',h,d);hidden=tensor('hidden','B','T',d)
    es=[e(a,b,tensors=[tensor('IDs','B','T') if a=='tokens' else tensor('logits','B',v) if a=='head' else stream if a in {'streams','hc2','hc4'} else hidden]) for a,b in zip(ids,ids[1:])]
    es.extend([e('streams','hc2',route='right',from_port='right',to_port='right',tensors=[stream]),e('hc2','hc4',route='right',from_port='right',to_port='right',tensors=[stream])])
    types=[{0:'sliding_attention',4:'indexed_attention',128:'compressed_attention'}[r] for r in c['compress_ratios'][:l]]
    return {'kind':'graph','hidden':d,'layers':l,'vocab':v,'context':c['max_position_embeddings'],'tied_embeddings':False,'logits_policy':'last_token',
        'execution':{'unit':'decoder layer','independent_parameter_layers':l,'executed_layers':l,'parameter_sharing':False,'layer_types':types,'ffn_types':['hash_moe']*c['num_hash_layers']+['moe']*(l-c['num_hash_layers']),'embedding_head_shared':False,'residual_streams':h,'compress_ratios':c['compress_ratios'][:l]},
        'graph':graph(ns,es,spine=ids,groups=[{'label':f'{l} independent layers','label_right':pattern,'nodes':ids[3:11]}]),
        'abstraction':{'groups':[{'id':'attn_wrap','members':['hc1','norm1','attention','hc2'],'label':'Window + compressed MQA','sub':pattern,'wrapper':{'ref':'mhc','body':'attention','contract':f'{h}D → {h}D'},'width':.75},
              {'id':'ffn_wrap','members':['hc3','norm2','ffn','hc4'],'label':'Clipped SwiGLU MoE','sub':f'First {c["num_hash_layers"]} hash · rest learned','wrapper':{'ref':'mhc','body':'ffn','contract':f'{h}D → {h}D'},'width':.75}],
            'bundles':[['streams->hc1','streams->hc2'],['hc2->hc3','hc2->hc4']]},
        'evidence':[reference(source,'Transformer.forward'),reference(source,'Block.forward'),reference(source,'ParallelHead.get_logits')]}


def deepseek_v4(c,source,kernel):
    l=c['num_hidden_layers'];ratios=c['compress_ratios'][:l]
    if len(ratios)!=l or set(ratios)-{0,4,128} or c['num_key_value_heads']!=1 or c['n_shared_experts']!=1 or c['scoring_func']!='sqrtsoftplus' or not c['norm_topk_prob']:
        raise SpecError('Unreviewed DeepSeek V4 reference configuration')
    counts=Counter(ratios)
    main=v4_main(c,source,counts)
    return main,[v4_attention(c,source,kernel,counts),compressor(c,source,counts),indexer(c,source,counts[4]),v4_mhc(c,source,kernel),v4_moe(c,source)]
