"""Additional text-backbone adapters for source-reviewed Transformers families.

These builders intentionally reject unreviewed architectural variations. Model facts
come from checkpoint configs; operator choices come from the pinned source snapshots.
"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path

from llm_architecture_diagrams.core.schema import SpecError, validate_spec
from llm_architecture_diagrams.adapters.builders import n, e, graph, fmt, input_node, gqa, dense_ffn, mla, cache_state, annotate_edges
from llm_architecture_diagrams.core.semantic_graph import tensor

FAMILIES = {'qwen3_moe', 'mistral', 'mixtral', 'gpt_oss', 'glm4_moe', 'minimax_m2', 'phi3', 'deepseek_v32', 'glm_moe_dsa','gemma3_text'}


def _evidence(spec, module, symbols):
    source = spec['sources'][1]
    # Source URL is pinned by the catalog; individual implementation symbols
    # identify the reviewed path even for a caller-supplied configuration.
    evidence = [{'ref': symbol, 'url': source['url'], **({'sha256': source['sha256']} if source.get('sha256') else {})}
                for symbol in symbols]
    try:
        from llm_architecture_diagrams.paths import source_snapshot
        snapshot=source_snapshot(source['url'].rsplit('/',1)[-1])
    except (KeyError, OSError):
        snapshot=Path('/nonexistent')
    if snapshot.is_file() and source.get('sha256') == hashlib.sha256(snapshot.read_bytes()).hexdigest():
        tree=ast.parse(snapshot.read_text())
        methods={f'{cls.name}.{method.name}':(method.lineno,method.end_lineno)
                 for cls in tree.body if isinstance(cls,ast.ClassDef)
                 for method in cls.body if isinstance(method,(ast.FunctionDef,ast.AsyncFunctionDef))}
        for item in evidence:
            if item['ref'] not in methods:
                raise SpecError(f"Reviewed source symbol not found: {item['ref']}")
            item['start'],item['end']=methods[item['ref']]
            item['url']+=f"#L{item['start']}-L{item['end']}"
    module['evidence'] = evidence
    for node in module['graph']['nodes']:
        node.setdefault('evidence', evidence)
    for edge in module['graph']['edges']:
        edge.setdefault('evidence', evidence)


def routed_moe(d, count, experts, topk, width, shared, router, *, normalize=True, scale=1., groups=1, top_groups=1, clamp=None, alpha=1.702, normalizer_eps=None):
    """One canonical mathematical graph; a compact projection is used on the overview."""
    if not (0 < topk <= experts and experts % groups == 0 and 0 < top_groups <= groups):
        raise SpecError('Invalid MoE selection dimensions')
    gate_name = 'Clipped SwiGLU' if clamp is not None else 'SwiGLU'
    ns = [input_node(d), n('logits','Router logits',1,.20,.27,f'{fmt(d)} → {experts}'),
          n('expert_in','Select routed expert inputs',2,.54,.29,f'Top {topk} / {experts}'),
          n('up','Gate / up projection',3,.54,.29,f'{fmt(d)} → 2 × {fmt(width)}'),
          n('act',gate_name,4,.54,.29,'Interleaved gate/up' if clamp is not None else 'SiLU(gate) × up'),
          n('down','Down projection',5,.54,.29,f'{fmt(width)} → {fmt(d)}'),
          n('merge','Weighted expert sum',6,.54,.32,'Σ pⱼ Eⱼ(x)','key')]
    es = [e('x','logits',from_frac=.15),e('x','expert_in',from_frac=.65),e('expert_in','up'),e('up','act'),
          e('act','down'),e('down','merge')]
    group_router=['logits']
    if router == 'topk_softmax':
        ns += [n('select',f'Top-{topk} logits',2,.20,.27),n('weights','Softmax selected logits',3,.20,.27,'Σ p = 1')]
        es += [e('logits','select'),e('select','weights')]
        group_router += ['select','weights']
        router_sub='Top-K logits → softmax'
        notes=['Router bias is included; softmax is applied over only the selected logits.']
    elif router == 'sigmoid_bias':
        ns += [n('scores','Sigmoid scores',2,.20,.27,'s = σ(logits)'),
               n('select',f'Top-{topk} by s + bias',3,.20,.27,f'{top_groups}/{groups} groups' if groups>1 else 'Bias selects only'),
               n('weights','Gather original scores',4,.20,.27,('Normalize' if normalize else 'Raw scores')+f' × {scale:g}')]
        es += [e('logits','scores'),e('scores','select'),e('select','weights'),e('scores','weights',route='left',from_port='left',to_port='left')]
        group_router += ['scores','select','weights']
        router_sub='Sigmoid · bias-corrected Top-K'
        notes=['Selection uses corrected scores. Weights use original sigmoid scores.']
        if groups > 1: notes.append('Group score: sum of the two largest corrected scores; select groups before experts.')
        if normalize:
            notes.append(f'Normalize selected scores: p_j = scale × s_j / (Σ selected s + {normalizer_eps:g}).' if normalizer_eps is not None else 'Normalize selected scores by their sum, then multiply by router scaling.')
    else:
        ns += [n('scores','Softmax all experts',2,.20,.27,'float32'),n('select',f'Top-{topk} probabilities',3,.20,.27),
               n('weights','Normalize selected' if normalize else 'Selected probabilities',4,.20,.27)]
        es += [e('logits','scores'),e('scores','select'),e('select','weights')]
        group_router += ['scores','select','weights']
        router_sub='Softmax → Top-K'
        notes=['Top-K selection is discrete; selected probabilities supply continuous expert weights.']
    # The expert input must be placed after selection in the dataflow; shift its
    # downstream calculations so all routing inputs precede it.
    rank_by_id={node['id']:node['rank'] for node in ns}
    shift=rank_by_id['select']+1-rank_by_id['expert_in']
    for node in ns:
        if node['id'] in {'expert_in','up','act','down','merge'}: node['rank']+=shift
    es += [e('select','expert_in',kind='control',label='IDs'),e('weights','merge',label='pⱼ',from_port='top',to_port='left',route='auto')]
    merge_rank=6+shift
    groupspec=[{'id':'router','members':group_router,'label':f'Router · Top {topk}/{experts}','sub':router_sub,'lane':.16,'width':.29},
               {'id':'routed','members':['expert_in','up','act','down','merge'],'label':f'{topk} routed {gate_name} experts','sub':f'width {fmt(width)} · weighted sum','lane':.55 if shared else .67,'width':.38,'role':'key'}]
    output='merge'
    if shared:
        ns += [n('shared','Shared expert',2,.88,.23,f'width {fmt(shared)}','key'),n('sum','+',merge_rank+1,.63,shape='op')]
        es += [e('x','shared',from_frac=.94),e('merge','sum',to_port='left'),e('shared','sum',route='right',to_port='right')]
        output='sum'
        notes.append('Shared SwiGLU expert is always active; its output is added directly.')
    ns.append(n('out','MoE output',merge_rank+2,.63,.55,f'[B,T,{fmt(d)}]',shape='text'))
    es.append(e(output,'out'))
    if clamp is not None:
        notes += [f'Gate is clamped only above at {clamp:g}; up is clamped to ±{clamp:g}.',
                  f'E(x) = W_down[(up+1) × gate × sigmoid({alpha:g} × gate)] + bias.']
    else: notes.append('E(x) = W_down[SiLU(W_gate x) × W_up x].')
    shapes={
        ('x','logits'):[tensor('hidden','B','T',d)],('logits','scores'):[tensor('logits','B','T',experts)],
        ('logits','select'):[tensor('logits','B','T',experts)],('scores','select'):[tensor('scores','B','T',experts)],
        ('scores','weights'):[tensor('scores','B','T',experts)],('select','weights'):[tensor('selected','B','T',topk)],
        ('select','expert_in'):[dict(tensor('expert IDs','B','T',topk),dtype='int64')],('x','expert_in'):[tensor('hidden','B','T',d)],
        ('expert_in','up'):[tensor('routed','B','T',topk,d)],('up','act'):[tensor('gate/up','B','T',topk,2*width)],
        ('act','down'):[tensor('activated','B','T',topk,width)],('down','merge'):[tensor('experts','B','T',topk,d)],
        ('weights','merge'):[tensor('routing weights','B','T',topk)],('merge','out'):[tensor('hidden','B','T',d)],
        ('x','shared'):[tensor('hidden','B','T',d)],('merge','sum'):[tensor('hidden','B','T',d)],
        ('shared','sum'):[tensor('hidden','B','T',d)],('sum','out'):[tensor('hidden','B','T',d)]}
    annotate_edges(es,shapes)
    return {'id':'moe','title':'Sparse Mixture of Experts','kind':'expert','count':f'{count} layers','graph':graph(ns,es),
            'abstraction':{'groups':groupspec},'states':[],
            'cost':{'kind':'moe','layers':count,'hidden':d,'experts':experts,'topk':topk,'width':width,'shared_width':shared,
                    'shared_gate':False,'projections':3},
            'figure_detail':{'title':'Expert routing','lines':[router_sub, f'{topk} routed / {experts} experts' + (' + shared' if shared else '')]},
            'learning_detail':{'title':'Routing and expert mathematics','lines':notes}}


def sink_attention(d,q,kv,hd,layers,window,types):
    a=gqa(d,q,kv,hd,layers)
    local=types.count('sliding_attention'); full=types.count('full_attention')
    if local+full!=layers or not local or not full or window<=0:
        raise SpecError('GPT-OSS adapter requires both known attention types')
    a['title']='Window / full GQA with attention sinks'
    a['graph']['nodes'][-2].update(label='Scaled QK + mask',sub='Causal / sliding visibility')
    ns=a['graph']['nodes']; es=a['graph']['edges']; rank=next(n['rank'] for n in ns if n['id']=='attn')
    out=next(n for n in ns if n['id']=='out');out['rank']=rank+3
    ns += [n('sink','Learned sink logit',rank,.12,.22,'One scalar per Q head'),
           n('softmax','Softmax + discard sink',rank+1,.48,.60,'Normalize over visible keys and sink','key'),
           n('weighted','Weighted sum of V',rank+2,.5,.52,'Sink has no value vector')]
    next(v for v in ns if v['id']=='attn').update(lane=.65,width=.57)
    es[:]=[v for v in es if (v['from'],v['to'])!=('attn','out')]
    es += [e('attn','softmax',to_frac=.75),e('sink','softmax',to_frac=.15),e('softmax','weighted'),e('cache','weighted',route='right',to_port='right',label='V'),e('weighted','out')]
    annotate_edges(es,{('cache','attn'):[tensor('K','B',kv,'S',hd)],('attn','softmax'):[tensor('scores','B',q,'T','S')],('sink','softmax'):[tensor('sink',q)],('softmax','weighted'):[tensor('attention weights','B',q,'T','S')],('cache','weighted'):[tensor('V','B',kv,'S',hd)],('weighted','out'):[tensor('attention output','B','T',q*hd)]})
    a['abstraction']={'groups':[{'id':'qk','members':['rope'],'label':'RoPE on Q/K','lane':.35,'width':.45},
                                {'id':'attention','members':['attn','softmax','weighted'],'label':'GQA + learned attention sink','sub':f'Sliding {window} or full causal','lane':.52,'width':.68,'role':'key'}]}
    a['states']=[dict(cache_state('cache',kv,hd),id='global_kv',label='Full attention K/V',layer_count=full,logical=True),dict(cache_state('cache',kv,hd,window=window),id='window_kv',label='Sliding attention K/V',layer_count=local,logical=True)]
    a['cost']['layer_groups']=[{'layers':full},{'layers':local,'window':window}]
    a['figure_detail']={'title':'Layer attention types','lines':[f'{local} sliding ({window}) · {full} full causal', 'Learned per-head sink receives softmax mass.']}
    a['learning_detail']={'title':'Attention sink','equations':[{'label':'Weights','formula':'p_i = exp(l_i) / (Σ_j exp(l_j) + exp(s_h))'},{'label':'Readout','formula':'y = Σ_i p_i v_i'}],
                          'lines':['The sink is a learned logit per query head, excluded from the value sum.',f'Visible KV capacity uses a {window}-token attention window; physical cache allocation may differ.']}
    return a


def dsa_attention(c,d,layers,index_layers):
    """MLA and its separate learned token indexer (DSA)."""
    h,qr,kr=c['num_attention_heads'],c['q_lora_rank'],c['kv_lora_rank']; nope,rope,v=c['qk_nope_head_dim'],c['qk_rope_head_dim'],c['v_head_dim']
    ih,dim,k=c['index_n_heads'],c['index_head_dim'],c['index_topk']
    a=mla(d,h,qr,kr,nope,rope,v,layers); a['title']='MLA with DeepSeek Sparse Attention'
    a['graph']['nodes'][-2].update(label='Sparse causal attention',sub=f'{h} heads · Top-{k} tokens')
    a['graph']['nodes'].append(n('indices','DSA token indices',3,.15,.25,f'Top-{k} per query','key'))
    next(n0 for n0 in a['graph']['nodes'] if n0['id']=='qrot').update(lane=.48,width=.29)
    next(n0 for n0 in a['graph']['nodes'] if n0['id']=='expand').update(lane=.82,width=.29)
    a['graph']['edges'] += [e('indices','attn',kind='control',label='IDs',to_frac=.13)]
    annotate_edges(a['graph']['edges'],{('indices','attn'):[dict(tensor('token indices','B','T',k),dtype='int32')]})
    for node in a['graph']['nodes']:
        contracts={'q':('q_a_proj',qr),'qexpand':('q_b_proj',h*(nope+rope)), 'kv':('kv_a_proj_with_mqa',kr+rope),'expand':('kv_b_proj',h*(nope+v)),'out':('o_proj',d)}
        if node['id'] in contracts:
            path,width=contracts[node['id']];node['runtime']=[{'path':path,'output':['B','T',width]}]
    a['cost']['topk']=k
    a['learning_detail']={'title':'Sparse latent attention','lines':['Indexer uses the same normalized low-rank Q input and original hidden states.', 'Index IDs select causal positions in the full compressed latent cache; sparse kernels may consume IDs directly.', 'Reference expands latent KV and applies an index mask. The logical selected-pair estimate excludes physical expansion overhead.']}
    a['figure_detail']={'title':'Token selection and cache','lines':[f'Top-{k} original tokens · full latent cache retained',f'{index_layers}/{layers} layers compute own indexer']}
    if index_layers!=layers: a['learning_detail']['lines'].append('Shared layers consume the previous full layer’s index IDs; they still maintain their own MLA cache.')
    ns=[n('x',f'Hidden [B,T,{fmt(d)}]',0,.72,.52,shape='text'),n('qr',f'Normalized Q latent · {qr}',0,.20,.36,shape='text'),
        n('iq','Index Q projection',1,.2,.30,f'{qr} → {ih} × {dim}'),n('ik','Index K projection',1,.56,.29,f'{fmt(d)} → {dim}'),n('w','Head weights',1,.88,.22,f'{fmt(d)} → {ih}'),
        n('iqr','Partial RoPE',2,.2,.30,f'{rope} / {dim} dims'),n('ikr','LayerNorm + partial RoPE',2,.56,.32,f'{rope} / {dim} dims'),
        n('scale','Scale weights',2,.88,.22,'1 / √heads'),n('keys','Index key cache',3,.56,.32,f'[B,S,{dim}]','key'),
        n('score','ReLU scaled dot products',4,.36,.54,'Q × all causal index keys'),n('weighted','Weighted head sum',5,.54,.58,'Σ wₕ · ReLU(qₕ·k / √d)','key'),
        n('topk',f'Causal Top-{k}',6,.54,.57,'Mask invalid / future tokens','key'),n('out','Original token indices',7,.54,.52,f'[B,T,{k}]',shape='text')]
    es=[e('qr','iq'),e('x','ik',from_frac=.25),e('x','w',from_frac=.8),e('iq','iqr'),e('ik','ikr'),e('w','scale'),e('ikr','keys'),e('iqr','score',to_frac=.15),e('keys','score',to_frac=.8),e('score','weighted',to_frac=.2),e('scale','weighted',route='right',to_port='right'),e('weighted','topk'),e('topk','out')]
    annotate_edges(es,{('qr','iq'):[tensor('Q latent','B','T',qr)],('x','ik'):[tensor('hidden','B','T',d)],('x','w'):[tensor('hidden','B','T',d)],('iq','iqr'):[tensor('index Q','B','T',ih,dim)],('ik','ikr'):[tensor('index K','B','T',dim)],('w','scale'):[tensor('head weights','B','T',ih)],('ikr','keys'):[tensor('index K','B','T',dim)],('iqr','score'):[tensor('index Q','B','T',ih,dim)],('keys','score'):[tensor('index K','B','S',dim)],('score','weighted'):[tensor('head scores','B','T',ih,'S')],('scale','weighted'):[tensor('head weights','B','T',ih)],('weighted','topk'):[tensor('scores','B','T','S')],('topk','out'):[dict(tensor('selected IDs','B','T',k),dtype='int32')]})
    index={'id':'indexer','title':'DSA token indexer','kind':'index','count':f'{index_layers} layers','graph':graph(ns,es),
           'abstraction':{'groups':[{'id':'q','members':['iq','iqr'],'label':'Index Q + partial RoPE','lane':.17,'width':.28},{'id':'k','members':['ik','ikr'],'label':'Index K + norm + RoPE','lane':.50,'width':.30},{'id':'weights','members':['w','scale'],'label':'Head weights','lane':.84,'width':.27}]},
           'states':[{'id':'index_keys','node':'keys','kind':'kv','label':'Indexer key bank','shape':['B','S',dim],'dtype':'activation','capacity':'growing','count':1}],
           'cost':{'kind':'dsa_indexer','layers':index_layers,'hidden':d,'qrank':qr,'index_heads':ih,'index_head_dim':dim},
           'learning_detail':{'title':'Independent token scorer','lines':['DeepSeek reference: half-split indexer RoPE.' if c['model_type']=='deepseek_v32' else 'GLM reference: interleaved indexer RoPE.', 'Index keys are not the main MLA cache. Invalid/future selections have no attention access.', 'The pinned reference marks the discrete indexer forward no-grad.'], 'equations':[{'label':'Score','formula':'I(q,k) = Σ_h [w_h / √H] ReLU(q_h·k / √D)'}]}}
    return a,index


def _fused_phi(d,q,kv,hd,inter,layers,*,rope_dim=None):
    a=gqa(d,q,kv,hd,layers,rope_dim=rope_dim)
    ns=a['graph']['nodes'];es=a['graph']['edges'];proj={'qproj','kproj','vproj'}
    for node in ns:
        if node['rank']>=1: node['rank']+=1
        if node['id'] in proj: node['label']=node['id'][0].upper()+' slice';node['runtime']=[]
    ns.append(n('qkv','Fused QKV linear',1,.5,.76,f'{fmt(d)} → {fmt((q+2*kv)*hd)}','key'))
    next(node for node in ns if node['id']=='qkv')['runtime']=[{'path':'qkv_proj','output':['B','T',(q+2*kv)*hd]}]
    es[:]=[edge for edge in es if not(edge['from']=='x' and edge['to'] in proj)]
    es.append(e('x','qkv',tensors=[tensor('hidden','B','T',d)]))
    for node,dim in [('qproj',q*hd),('kproj',kv*hd),('vproj',kv*hd)]:es.append(e('qkv',node,tensors=[tensor(node,'B','T',dim)]))
    a['learning_detail']={'title':'Fused projection','lines':['One linear QKV projection, sliced into Q, K and V before head reshape; the attention arithmetic is unchanged.']}
    f=dense_ffn(d,inter,layers); f['graph']=graph([input_node(d),n('gate_up','Fused gate/up linear',1,.5,.70,f'{fmt(d)} → {fmt(2*inter)}'),n('gate','Gate → SiLU',2,.25,.42,f'{fmt(inter)}'),n('up','Up slice',2,.75,.42,f'{fmt(inter)}'),n('mul','×',3,shape='op'),n('down','Down projection',4,.5,.63,f'{fmt(inter)} → {fmt(d)}'),n('out','Output',5,shape='text')],[e('x','gate_up'),e('gate_up','gate'),e('gate_up','up'),e('gate','mul',to_port='left'),e('up','mul',to_port='right'),e('mul','down'),e('down','out')]);return a,f



def gemma3_text(config,name=None):
    c=config.get('text_config',config);meta=config.get('_diagram',{});d,layers,vocab=c['hidden_size'],c['num_hidden_layers'],c['vocab_size']
    q,kv,hd=c['num_attention_heads'],c['num_key_value_heads'],c['head_dim'];inter=c['intermediate_size'];window=c['sliding_window'];interval=c.get('sliding_window_pattern',6)
    if c.get('hidden_activation')!='gelu_pytorch_tanh' or c.get('attn_logit_softcapping') or c.get('final_logit_softcapping') or c.get('use_bidirectional_attention'):
        raise SpecError('Only causal, unclipped Gemma 3 text forward has been reviewed')
    expected_types=['sliding_attention' if (i+1)%interval else 'full_attention' for i in range(layers)]
    types=c.get('layer_types') or expected_types
    if types!=expected_types:raise SpecError('Unreviewed Gemma 3 attention schedule')
    local=types.count('sliding_attention');full=types.count('full_attention')
    a=gqa(d,q,kv,hd,layers,qk_norm=True);a['title']='Local and global grouped-query attention'
    a['cost']['layer_groups']=[{'layers':local,'window':window},{'layers':full}]
    a['states']=[dict(cache_state('cache',kv,hd,window=window),id='local_kv',label='Sliding-window K/V',layer_count=local,logical=True),dict(cache_state('cache',kv,hd),id='global_kv',label='Global K/V',layer_count=full)]
    a['figure_detail']={'title':'Layer-specific attention','lines':[f'{local} local ({window}) + {full} global layers','Different RoPE bases; no attention logit soft-cap']}
    a['learning_detail']={'title':'Gemma 3 attention','lines':[f'Q and K use per-head zero-centered RMSNorm: (1+w) × x / √(mean(x²)+ε).',f'Scale dot product by 1 / √{c["query_pre_attn_scalar"]}; local and global layers use their corresponding RoPE frequencies.', 'The text path is causal. Multimodal image-token mask and vision encoder are outside this diagram.']}
    f=dense_ffn(d,inter,layers);f.update(id='geglu',title='GeGLU FFN')
    for node in f['graph']['nodes']:
        if node['id']=='silu':node['label']='GELU(gate) · tanh'
    f['learning_detail']={'title':'GeGLU','lines':['Gate and up are independent linear projections. Apply tanh-approximate GELU to gate only, multiply by up, then down-project.']}
    # The postnorms lie before residual adds; the layer graph is explicit.
    labels=[('tokens','Token IDs [B,T]'),('embed','Token embedding'),('scale','Scale embedding × √'+fmt(d)),('anorm','RMSNorm (pre)'),('attention','GQA · local or global'),('apost','RMSNorm (post)'),('sum1','+'),('fnorm','RMSNorm (pre)'),('ffn','GeGLU FFN'),('fpost','RMSNorm (post)'),('sum2','+'),('final','Final RMSNorm'),('head','LM head'),('logits','Logits [B,T,'+fmt(vocab)+']')]
    ns=[n(id,label,i,.5,.68,shape='text' if id in {'tokens','logits'} else 'op' if id in {'sum1','sum2'} else 'box') for i,(id,label) in enumerate(labels)]
    for node in ns:
        if node['id']=='attention':node.update(refs=['gqa'],kind='attention',sub=f'{local} local · {full} global',role='strong')
        if node['id']=='ffn':node.update(refs=['geglu'],kind='dense',sub=f'Intermediate {fmt(inter)}',role='key')
        if node['id']=='head' and c.get('tie_word_embeddings',config.get('tie_word_embeddings',True)):node['sub']='Tied to token embedding'
    es=[e(a0[0],b0[0],tensors=[tensor('token IDs','B','T') if a0[0]=='tokens' else tensor('logits' if a0[0]=='head' else 'hidden','B','T',vocab if a0[0]=='head' else d)]) for a0,b0 in zip(labels,labels[1:])]
    for x,y in [('scale','sum1'),('sum1','sum2')]:es.append(e(x,y,residual=True,route='right',to_port='right',tensors=[tensor('residual','B','T',d)]))
    pattern=f'{layers//interval} × ({interval-1} local + global)' + (f' + {layers%interval} local' if layers%interval else '')
    main={'kind':'graph','hidden':d,'layers':layers,'vocab':vocab,'context':c['max_position_embeddings'],'graph':graph(ns,es,groups=[{'label':f'{layers} independent layers','label_right':pattern,'nodes':[item[0] for item in labels[3:11]]}])}
    url=meta.get('source_url','https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma3/modeling_gemma3.py');source={'label':meta.get('source_label','Transformers Gemma 3 forward'),'url':url,**({'sha256':meta['source_sha256']} if 'source_sha256' in meta else {})}
    spec={'schema_version':1,'title':name or meta.get('name','Gemma 3 text'),'subtitle':meta.get('subtitle','Text backbone · Gemma 3'),'parameter_summary':meta.get('parameters',''),'summary':f'{layers} layers · hidden size {fmt(d)}','main':main,'modules':[a,f],'sources':[{'label':meta.get('config_label','Supplied config.json'),'url':meta.get('config_url','')},source],'footnote':'Causal language backbone only; vision encoder and image-token processing excluded.'}
    _evidence(spec,a,['Gemma3Attention.forward','Gemma3Attention.__init__','Gemma3RMSNorm.forward']);_evidence(spec,f,['Gemma3MLP.forward']);main['evidence']=[{'ref':'Gemma3DecoderLayer.forward','url':url}]
    return validate_spec(spec)


def build(config,name=None):
    c=config.get('text_config',config); meta=config.get('_diagram',{}); kind=c['model_type']
    if kind not in FAMILIES:raise SpecError('Unknown reviewed family: '+kind)
    if kind=='gemma3_text':return gemma3_text(config,name)
    d,layers,vocab=c['hidden_size'],c['num_hidden_layers'],c['vocab_size'];q,kv=c['num_attention_heads'],c['num_key_value_heads'];hd=c.get('head_dim',d//q)
    if c.get('hidden_act','silu')!='silu':raise SpecError('Only reviewed SwiGLU forward is accepted')
    if kind not in {'gpt_oss'} and c.get('sliding_window'):raise SpecError('Unreviewed sliding-window configuration')
    main={'kind':'decoder','hidden':d,'layers':layers,'vocab':vocab,'tied_embeddings':c.get('tie_word_embeddings',False),'context':c['max_position_embeddings']}
    mods=[]; dense=0;index_layers=layers; attn_sym=''
    if kind=='gpt_oss':
        types=c['layer_types']; a=sink_attention(d,q,kv,hd,layers,c['sliding_window'],types)
        m=routed_moe(d,layers,c['num_local_experts'],c['num_experts_per_tok'],c['intermediate_size'],0,'topk_softmax',clamp=c.get('swiglu_limit',7.),alpha=c.get('swiglu_alpha',1.702))
        if types!=['sliding_attention','full_attention']*(layers//2):raise SpecError('Unreviewed GPT-OSS layer order')
        main['layer_pattern']={'runs':[{'label':'Sliding','count':1,'kind':'attention'},{'label':'Full','count':1,'kind':'attention'}],'repeats':layers//2,'summary':f'{layers//2} sliding + {layers//2} full attention'}
        main['schedule']=['Layer pattern','Sliding → Full',f'{layers//2} repeats'];mods=[a,m]; attn_sym='GptOssAttention'; ffn_sym='GptOssMLP'
    elif kind in {'deepseek_v32','glm_moe_dsa'}:
        if kind=='glm_moe_dsa':
            modes=c.get('indexer_types'); pattern=c.get('index_topk_pattern');freq=max(c.get('index_topk_freq',1),1);offset=c.get('index_skip_topk_offset',2)
            if modes is None:modes=[{'F':'full','S':'shared'}[p] for p in pattern] if isinstance(pattern,str) else list(pattern) if pattern else ['full' if max(i-offset+1,0)%freq==0 else 'shared' for i in range(layers)]
            if len(modes)!=layers or modes[0]!='full' or set(modes)-{'full','shared'}:raise SpecError('Invalid DSA indexer schedule')
            index_layers=modes.count('full')
        a,index=dsa_attention(c,d,layers,index_layers); mods=[a,index];dense=c['first_k_dense_replace']
        m=routed_moe(d,layers-dense,c['n_routed_experts'],c['num_experts_per_tok'],c['moe_intermediate_size'],c['n_shared_experts']*c['moe_intermediate_size'],'sigmoid_bias',normalize=c.get('norm_topk_prob',True),scale=c['routed_scaling_factor'],groups=c['n_group'],top_groups=c['topk_group'],normalizer_eps=1e-20)
        prefix='DeepseekV32' if kind=='deepseek_v32' else 'GlmMoeDsa';attn_sym=prefix+'Attention';ffn_sym=prefix+'MoE'; mods.append(m)
        if index_layers != layers:main['schedule']=['Layer pattern',f'{index_layers} index · {layers-index_layers} reuse',f'{dense} dense → {layers-dense} MoE']
    elif kind=='phi3':
        a,f=_fused_phi(d,q,kv,hd,c['intermediate_size'],layers);mods=[a,f];attn_sym='Phi3Attention';ffn_sym='Phi3MLP'
    elif kind=='mistral':
        a=gqa(d,q,kv,hd,layers);f=dense_ffn(d,c['intermediate_size'],layers);mods=[a,f];attn_sym='MistralAttention';ffn_sym='MistralMLP'
    elif kind in {'qwen3_moe','mixtral','glm4_moe','minimax_m2'}:
        if kind=='qwen3_moe':
            if c.get('decoder_sparse_step',1)!=1 or c.get('mlp_only_layers'):raise SpecError('Unreviewed sparse-layer schedule')
            a=gqa(d,q,kv,hd,layers,qk_norm=True);m=routed_moe(d,layers,c['num_experts'],c['num_experts_per_tok'],c['moe_intermediate_size'],0,'softmax',normalize=c['norm_topk_prob']);attn_sym='Qwen3MoeAttention';ffn_sym='Qwen3MoeSparseMoeBlock'
        elif kind=='mixtral':
            a=gqa(d,q,kv,hd,layers);m=routed_moe(d,layers,c['num_local_experts'],c['num_experts_per_tok'],c['intermediate_size'],0,'softmax');attn_sym='MixtralAttention';ffn_sym='MixtralSparseMoeBlock'
        elif kind=='glm4_moe':
            dense=c['first_k_dense_replace'];a=gqa(d,q,kv,hd,layers,qk_norm=c['use_qk_norm'],rope_dim=int(hd*c['partial_rotary_factor']));m=routed_moe(d,layers-dense,c['n_routed_experts'],c['num_experts_per_tok'],c['moe_intermediate_size'],c['n_shared_experts']*c['moe_intermediate_size'],'sigmoid_bias',normalize=c['norm_topk_prob'],scale=c['routed_scaling_factor'],groups=c['n_group'],top_groups=c['topk_group'],normalizer_eps=1e-20);attn_sym='Glm4MoeAttention';ffn_sym='Glm4MoeMoE'
        else:
            if c.get('qk_norm_type')!='per_layer' or c.get('scoring_func')!='sigmoid' or c.get('shared_intermediate_size',0):raise SpecError('Unreviewed MiniMax routing / norm variant')
            a=gqa(d,q,kv,hd,layers,qk_norm=True,rope_dim=c['rotary_dim'])
            for node in a['graph']['nodes']:
                if node['id'] in {'qnorm','knorm'}:
                    node.update(label=('Q' if node['id']=='qnorm' else 'K')+' RMSNorm',sub=f'Across {fmt((q if node["id"]=="qnorm" else kv)*hd)} features')
            # Normalization happens before head reshape in the reviewed source.
            for edge in a['graph']['edges']:
                if (edge['from'],edge['to']) in {('qproj','qnorm'),('kproj','knorm')}:
                    edge['tensors']=[tensor('flat projection','B','T',(q if edge['from']=='qproj' else kv)*hd)]
            a['learning_detail']={'title':'Per-layer Q/K normalization','lines':['Normalize the complete projected feature vector before reshaping into heads.',f'Partial RoPE acts on {c["rotary_dim"]} of {hd} dimensions per head.']}
            m=routed_moe(d,layers,c['num_local_experts'],c['num_experts_per_tok'],c['intermediate_size'],0,'sigmoid_bias');attn_sym='MiniMaxM2Attention';ffn_sym='MiniMaxM2SparseMoeBlock'
        mods=[a,m]
    else:raise SpecError('Unsupported model kind')
    if dense:mods.append(dense_ffn(d,c['intermediate_size'],dense))
    moe=next((m for m in mods if m['id']=='moe'),None); ff=next((m for m in mods if m['id']=='dense'),None)
    main.update(attention={'label':'Attention','sub':a['title'],'kind':'attention','refs':[a['id']]+(['indexer'] if any(m['id']=='indexer' for m in mods) else [])},
                ffn={'label':'Dense FFN or MoE' if moe and dense else 'Sparse MoE' if moe else 'SwiGLU FFN',
                     'sub':(f'{moe["cost"]["topk"]} / {moe["cost"]["experts"]} routed experts'+(' + shared' if moe['cost']['shared_width'] else '')) if moe else f'Intermediate {fmt(c["intermediate_size"])}',
                     'kind':'expert' if moe else 'dense','refs':(['dense'] if ff else [])+(['moe'] if moe else [])})
    main.setdefault('schedule',['Layer pattern',f'First {dense} dense → {layers-dense} MoE' if dense else f'{layers} identical layer types'])
    source_url=meta.get('source_url',f'https://github.com/huggingface/transformers/blob/main/src/transformers/models/{kind}/modeling_{kind}.py')
    spec={'schema_version':1,'title':name or meta.get('name') or kind,'subtitle':meta.get('subtitle','Text backbone · source-reviewed adapter'),
          'parameter_summary':meta.get('parameters',''),'summary':f'{layers} layers · hidden size {fmt(d)} · configured context {fmt(main["context"])}',
          'main':main,'modules':mods,'sources':[{'label':meta.get('config_label','Checkpoint config'),'url':meta.get('config_url','')},
              {'label':meta.get('source_label','Transformers reference forward'),'url':source_url,**({'sha256':meta['source_sha256']} if 'source_sha256' in meta else {})}],
          'footnote':'Text backbone; forward arithmetic and declared logical cache. Auxiliary MTP and physical implementation are outside this scope.'}
    for module in mods:
        if module['id'] in {'gqa','mla'}:
            symbols=[attn_sym+'.forward']
        elif module['id']=='indexer':
            symbols=[attn_sym.replace('Attention','Indexer')+'.forward']
        elif module['id']=='dense':
            symbols=[attn_sym.replace('Attention','MLP')+'.forward']
        else:
            prefix=attn_sym.removesuffix('Attention')
            router_class='TopkRouter' if kind in {'glm4_moe','deepseek_v32','glm_moe_dsa'} else 'TopKRouter'
            symbols=[ffn_sym+'.forward',prefix+router_class+'.forward',prefix+'Experts.forward']
            if kind=='gpt_oss':symbols.append(prefix+'Experts._apply_gate')
        _evidence(spec,module,symbols)
    main['evidence']=[{'ref':attn_sym.replace('Attention','DecoderLayer')+'.forward','url':source_url}]
    return validate_spec(spec)
