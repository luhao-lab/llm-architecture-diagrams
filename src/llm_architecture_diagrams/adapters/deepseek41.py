"""DeepSeek V4.1 pinned inference reference: CSA2, Single-Pass mHC and Engram."""
from collections import Counter

from llm_architecture_diagrams.adapters.builders import annotate_edges, e, fmt, graph, n
from llm_architecture_diagrams.adapters.deepseek4 import cite, v4_moe
from llm_architecture_diagrams.adapters.expanded import attach, reference
from llm_architecture_diagrams.core.schema import SpecError
from llm_architecture_diagrams.core.semantic_graph import tensor


def schedule(c):
    """The latest source writes a single runtime pointer; later layers read it."""
    l = c['num_hidden_layers']
    ratios = c['compress_ratios'][:l]
    kv = c['kv_source_layer_ids']
    index = c['index_source_layer_ids']
    if (len(ratios) != l or set(ratios) - {0, 1, 2} or not set(kv) <= set(index)
            or kv != sorted(set(kv)) or index != sorted(set(index))):
        raise SpecError('Unreviewed CSA2 source schedule')
    result = []
    current_kv = current_index = None
    for i, ratio in enumerate(ratios):
        if not ratio:
            if i in index:
                raise SpecError('Sliding-only layer cannot publish a global index')
            result.append({'layer': i, 'ratio': ratio, 'mode': 'swa'})
            continue
        if i in kv:
            current_kv = i
        if i in index:
            current_index = i
        if current_kv is None or current_index is None or ratios[current_kv] != ratio or ratios[current_index] != ratio:
            raise SpecError('CSA2 read has no matching-ratio predecessor')
        result.append({'layer': i, 'ratio': ratio, 'mode': 'full' if i in kv else 'reindex' if i in index else 'reuse',
                       'kv_source': current_kv, 'index_source': current_index})
    return result


def attention(c, source, kernel, rows):
    d, l, h, hd, qr, rd, g, rank, win = (c[k] for k in ('hidden_size','num_hidden_layers','num_attention_heads','head_dim','q_lora_rank','qk_rope_head_dim','o_groups','o_lora_rank','sliding_window'))
    k = c['index_topk']
    ns = [n('x','Normalized hidden',0,.50,.65,f'[B,T,{fmt(d)}]',shape='text'),
          n('q','Q down + RMSNorm',1,.16,.29,f'{fmt(d)} → {fmt(qr)}'),
          n('kv','Shared K/V linear',1,.50,.29,f'{fmt(d)} → {hd}'),
          n('global','CSA2 global bank',1,.85,.28,'Full writes · others read','key'),
          n('qrot','Q up + tail RoPE',2,.16,.29,f'{h} × {hd}'),
          n('kvrot','RMSNorm + tail RoPE',2,.50,.29,f'Last {rd} dims'),
          n('indices','Compressed Top-K IDs',2,.85,.28,'Index source or reuse','key'),
          n('window','Local KV + causal IDs',3,.50,.34,f'Window {win} · per layer'),
          n('attn','Selected-slot MQA + sink',4,.50,.76,f'{h} Q heads · shared K = V','key'),
          n('inverse','Inverse RoPE on AV tail',5,.50,.64,f'Last {rd} dims'),
          n('oa','Grouped O projection',6,.50,.64,f'{g} × ({h*hd//g:,} → {rank:,})'),
          n('ob','Merge groups + linear',7,.50,.64,f'{g*rank:,} → {d:,}'),
          n('out','Attention output',8,.50,.60,f'[B,T,{d:,}]',shape='text')]
    # Global values and index IDs remain distinct paths. The global producer/consumer
    # operation is expanded separately, so the reference input is explicit in the detail.
    es = [e('x','q',from_frac=.1),e('x','kv'),
          e('q','qrot'),e('kv','kvrot'),e('kvrot','window'),
          e('qrot','attn',to_frac=.12),e('window','attn'),
          e('global','attn',from_port='right',to_port='right',route='right',when={'compressed':True}),
          e('indices','attn',kind='control',to_frac=.82,when={'compressed':True}),
          e('attn','inverse'),e('inverse','oa'),e('oa','ob'),e('ob','out')]
    hidden=tensor('hidden','B','T',d);q=tensor('Q','B','T',h,hd);kv=tensor('shared KV','B','T',hd)
    annotate_edges(es,{('x','q'):[hidden],('x','kv'):[hidden],('x','global'):[hidden],('q','qrot'):[tensor('Q latent','B','T',qr)],
        ('kv','kvrot'):[kv],('kvrot','window'):[kv],('global','indices'):[tensor('global bank','B','G',hd)],
        ('qrot','attn'):[q],('window','attn'):[tensor('visible local KV','B','window',hd),dict(tensor('local IDs','B','T','window'),dtype='int32')],
        ('global','attn'):[tensor('global bank','B','G',hd)],('indices','attn'):[dict(tensor('global IDs','B','T','N'),dtype='int32')],
        ('attn','inverse'):[q],('inverse','oa'):[tensor('grouped AV','B','T',g,h*hd//g)],('oa','ob'):[tensor('output latent','B','T',g,rank)],('ob','out'):[hidden]})
    counts=Counter(r['ratio'] for r in rows)
    m={'id':'mqa','title':'CSA2 shared K/V attention','kind':'attention','count':f'{l} layers','overview':False,
       'graph':graph(ns,es),'cost':{'kind':'shared_mqa','hidden':d,'layers':l,'heads':h,'head_dim':hd,'qrank':qr,'output_groups':g,'output_rank':rank,'window':win,'index_topk':k,
            'layer_groups':[{'layers':count,'ratio':r,'compressed':bool(r),'indexed':bool(r)} for r,count in sorted(counts.items())]},
       'states':[{'id':'window','node':'window','kind':'kv','shape':['B','S',hd],'dtype':'activation','capacity':'window','window':win,'count':1,'logical':True}],
       'figure_detail':{'lines':[f'{counts[0]} SWA · {counts[2]} ratio-2 CSA2 · {counts[1]} ratio-1 CSA2.',f'Every layer owns its local ring; global vectors and Top-{k} IDs are shared across selected layers.']},
       'learning_detail':{'title':'One attention calculation','lines':[
          'Q = Wq_up(RMSNorm(Wq_down(x))); apply tail RoPE directly, without a separate per-head Q normalization.',
          'Local K=V = RMSNorm(Wkv(x)), then tail RoPE. Prefill attends to the whole current chunk with causal window IDs, while copying the latest window into its ring. Decode writes position modulo window.',
          'Full mode additionally produces a compressed global KV bank and index K. Reindex reads these banks but produces new Top-K IDs; Reuse reads both banks and the last published IDs.',
          f'Both nonzero ratios use at most {k} selected causal global slots. Ratio 1 is uncompressed, ratio 2 pools pairs. Global slots may overlap local tokens.',
          'One sparse attention over concatenated local and global K=V vectors. Sink contributes to softmax denominator only; invalid ID −1 is masked.',
          'Apply inverse RoPE to output tail; group heads, independently project each group then merge with dense O.',
          'Reference quantization is simulated; logical state counts activation-width slots, rather than measured FP4 storage.']}}
    attach(m,source,['Attention.__init__','Attention.forward','Attention._window_kv','Attention._compress_kv','Attention._compress_topk_idxs','get_window_topk_idxs'],[
        (['q','qrot','inverse','oa','ob','out'],'Low rank Q, tail RoPE and grouped output.','Attention.forward'),(['kv','kvrot','window'],'Own sliding window and causal local IDs.','Attention._window_kv'),(['global','indices'],'Read or publish compressed bank and selected IDs.','Attention._compress_kv')])
    cite(m,kernel,'sparse_attn_kernel',['attn'],'Selected K=V vectors with attention sink in the denominator.')
    return m


def csa_schedule(c,source,rows):
    d, hd, ik, k = (c[x] for x in ('hidden_size','head_dim','index_head_dim','index_topk'))
    counts=Counter(r['mode'] for r in rows)
    ns=[n('x','Each layer’s normalized hidden',0,.50,.78,f'[B,T,{fmt(d)}]',shape='text'),
        n('full','Full mode',1,.18,.30,'Produce global KV + index K','key'),
        n('reindex','Reindex mode',1,.50,.30,'Read global KV + index K'),
        n('reuse','Reuse mode',1,.82,.30,'Read global KV + IDs'),
        n('bank','Shared global KV / index K',2,.18,.30,'Latest Full layer','key'),
        n('score','Run independent indexer',2,.50,.30,f'Top-{k}','key'),
        n('ids','Publish / reuse Top-K IDs',3,.50,.45,'Latest index source','key'),
        n('out','Local + selected global attention',4,.50,.77,'Every compressed layer',shape='text')]
    es=[e('x','full',from_frac=.08),e('x','reindex'),e('x','reuse',from_frac=.92),e('full','bank'),
        e('bank','score',from_port='right',to_port='left'),e('reindex','score'),
        e('score','ids'),e('reuse','ids',from_port='top',to_port='right'),
        e('bank','out',from_port='top',from_frac=.08,to_port='left',route='left'),e('ids','out')]
    hidden=tensor('hidden','B','T',d);bank=[tensor('global KV','B','G',hd),tensor('index K','B','G',ik)];ids=[dict(tensor('selected slot IDs','B','T','N'),dtype='int32')]
    annotate_edges(es,{('x','full'):[hidden],('x','reindex'):[hidden],('x','reuse'):[hidden],('full','bank'):bank,('bank','score'):[bank[1]],('reindex','score'):[hidden],('score','ids'):ids,('reuse','ids'):ids,('bank','out'):[bank[0]],('ids','out'):ids})
    m={'id':'csa2','title':'CSA2 cross-layer reuse','kind':'index','count':f'{counts["full"]} Full · {counts["reindex"]} Reindex · {counts["reuse"]} Reuse',
       'graph':graph(ns,es),'cost':{'kind':'structural','layers':len(rows)-counts['swa'],'hidden':d,'topk':k,'layer_groups':[{'layers':cnt,'ratio':r} for r,cnt in sorted(Counter(x['ratio'] for x in rows if x['ratio']).items())]},'states':[],
       'figure_detail':{'lines':['Encoder L0–19: L0–1 SWA; Full at L2/8/14, each followed by five Reuse layers (ratio 2).',
          'Decoder L20–39: Full at L20; Reindex at L24/28/32/36, each source followed by three Reuse layers (ratio 1).']},
       'learning_detail':{'title':'Which state is owned and shared?','lines':[
          'Layer IDs are zero-based. The 40 local rings are independent. Four Full layers own global KV and index K banks; eight index sources own Q and score projections.',
          'At every Full layer publish its global KV and index K buffers to shared runtime; later layers read the latest source pointer. Reindex overwrites selected IDs, Reuse leaves the pointers unchanged.',
          'L20 consumes final encoder hidden streams via incoming mHC pre-gate, then its normalized attention input produces the decoder global bank. All decoder layers share this bank.',
          'Candidate mask from L20 remains available at L24/28/32/36. Top-K IDs and candidate masks are per-forward values, not sequence-long persistent banks.',
          'The reference executes all 40 layers during both prefill and decode. Official CED optimized prefill and bounded SWA replay are separately described by the report.']}}
    # The diagram routes logically separate values through a shared runtime bank.
    return attach(m,source,['Attention.__init__','Attention._compress_kv','Attention._compress_topk_idxs','Indexer.forward','SharedAttentionRuntime.__init__'],[
        (['full','bank','reindex','reuse','ids','out'],'Full produces banks; index source publishes IDs, consumers reuse shared state.','Attention._compress_kv'),(['score'],'Only index sources execute the indexer and publish IDs.','Attention._compress_topk_idxs')])


def compressor(c,source,rows):
    d,hd,rd=c['hidden_size'],c['head_dim'],c['qk_rope_head_dim'];groups=Counter(r['ratio'] for r in rows if r['mode']=='full')
    ns=[n('x','Full layer hidden',0,.5,.67,f'[B,T,{fmt(d)}]',shape='text'),
        n('v','KV projection',1,.25,.42,f'{d:,} → {hd}'),n('gate','Score projection',1,.75,.42,f'Ratio 2 only · {hd}'),
        n('pool','Nonoverlapping featurewise pool',2,.50,.73,'Ratio 2 · softmax over the pair','key'),
        n('norm','RMSNorm',3,.50,.67,'Ratio 1 bypasses pooling'),
        n('latent','Unrotated latent',4,.50,.67,f'[B,G,{hd}] · to index K','key'),
        n('rope','Group-start RoPE + FP4',5,.50,.67,f'Last {rd} dimensions'),
        n('out','Publish global KV bank',6,.50,.70,'Full layer cache',shape='text')]
    es=[e('x','v',from_frac=.15),e('x','gate',from_frac=.85,when={'ratio':2}),e('v','pool',to_frac=.25,when={'ratio':2}),e('gate','pool',to_frac=.75,when={'ratio':2}),
        e('v','norm',from_port='left',to_port='left',route='left',label='ratio 1',when={'ratio':1}),e('pool','norm',when={'ratio':2}),e('norm','latent'),e('latent','rope'),e('rope','out')]
    hidden=tensor('hidden','B','T',d);kv=tensor('KV features','B','T',hd);pooled=tensor('completed latent','B','G',hd)
    annotate_edges(es,{('x','v'):[hidden],('x','gate'):[hidden],('v','pool'):[kv],('gate','pool'):[tensor('pool logits','B','T',hd)],('v','norm'):[kv],('pool','norm'):[pooled],('norm','latent'):[pooled],('latent','rope'):[pooled],('rope','out'):[pooled]})
    states=[{'id':f'bank_{r}','node':'out','kind':'kv','shape':['B','G',hd],'dtype':'activation','capacity':'growing','group_size':r,'group_rounding':'floor','layer_count':cnt,'logical':True,'count':1} for r,cnt in sorted(groups.items())]
    states.append({'id':'pool_tail','node':'pool','kind':'conv','shape':['B',2,hd],'dtype':'fp32_reference','capacity':'fixed','layer_count':groups[2],'count':2})
    m={'id':'compressor','title':'Nonoverlapping global KV compression','kind':'index','count':f'{sum(groups.values())} Full layers','overview':False,'graph':graph(ns,es),
       'cost':{'kind':'kv_compressor','hidden':d,'head_dim':hd,'layers':sum(groups.values()),'layer_groups':[{'layers':cnt,'ratio':r,'coff':1,'projections':1 if r==1 else 2} for r,cnt in sorted(groups.items())]},'states':states,
       'figure_detail':{'lines':['Ratio 2: separate FP32 value and score projections. Softmax over two token slots per feature; no overlap or position bias.','Ratio 1: one projection + RMSNorm, no score projection or pooling.']},
       'learning_detail':{'title':'Completion and cache write','lines':[
          'For ratio 2, pool projected values with per-feature softmax over each disjoint pair of consecutive tokens. Save an incomplete pair in FP32 value/score buffers of [B,2,d_h].',
          'Ratio 1 does not allocate these buffers. Apply RMSNorm directly to BF16 projection output.',
          'A completed group emits its normalized but unrotated latent; incomplete group emits no vector. Index K is projected from this latent before main KV RoPE.',
          'Then apply main tail RoPE at group-start position and simulated FP4 in groups of 16 channels; write cache at position floor(t/r)−1.']}}
    return attach(m,source,['Compressor.__init__','Compressor.forward','Attention._compress_kv'],[
        (['v','gate','pool','norm','latent'],'Ratio-one projection or ratio-two featurewise pooling, retaining partial groups.','Compressor.forward'),(['rope','out'],'Rotate completed latent after index K projection and publish cache.','Attention._compress_kv')])


def indexer(c, source, rows):
    d,h,hd,qr,main_hd,rd,k=(c[x] for x in ('hidden_size','index_n_heads','index_head_dim','q_lora_rank','head_dim','qk_rope_head_dim','index_topk'))
    cs,block=c['candidate_topk_blocks'],c['candidate_block_size'];full=Counter(r['ratio'] for r in rows if r['mode']=='full');groups=Counter((r['ratio'],r['mode']=='full') for r in rows if r['mode'] in {'full','reindex'})
    ns=[n('qr','Q latent',0,.16,.27,f'[B,T,{qr}]',shape='text'),n('latent','Unrotated global KV latent',0,.51,.34,f'[B,G,{main_hd}]',shape='text'),n('x','Hidden input',0,.86,.25,f'[B,T,{d}]',shape='text'),
        n('q','Index Q up + RoPE',1,.16,.27,f'{h} × {hd}'),n('key','Index K + RMSNorm + RoPE',1,.51,.34,f'{main_hd} → {hd} · Full only'),n('weight','Head weights',1,.86,.25,f'{h} · /√(H×d)'),
        n('cache','Shared index K bank',2,.51,.34,f'[B,G,{hd}]','key'),n('score','ReLU dot + weighted head sum',3,.50,.72,'Causal completed positions','key'),
        n('candidate','Candidate block max + Top-K',4,.19,.36,f'{cs:,} blocks × {block} · L20','key'),n('filter','Apply candidate mask',5,.79,.36,'Later Reindex layers'),
        n('select','Position Top-K + sort',6,.50,.72,f'{k} positions · offset local length','key'),n('out','Publish selected global IDs',7,.50,.66,shape='text')]
    es=[e('qr','q'),e('latent','key',when={'owns_k':True}),e('key','cache',when={'owns_k':True}),e('x','weight'),e('q','score',to_frac=.20),e('cache','score',to_frac=.72),
        e('weight','score',from_port='top',to_port='right'),e('score','candidate',from_frac=.18,when={'candidate_source':True}),e('score','filter',from_frac=.82,when={'uses_candidates':True}),
        e('candidate','filter',kind='control',from_port='right',to_port='left',route='direct',when={'uses_candidates':True}),e('score','select',from_port='top',to_port='bottom',from_frac=.5,to_frac=.5,route='direct',when={'uses_candidates':False}),e('filter','select',to_frac=.78,when={'uses_candidates':True}),e('select','out')]
    annotate_edges(es,{('qr','q'):[tensor('Q latent','B','T',qr)],('latent','key'):[tensor('unrotated global latent','B','G',main_hd)],('key','cache'):[tensor('index K','B','G',hd)],('x','weight'):[tensor('hidden','B','T',d)],('q','score'):[tensor('index Q','B','T',h,hd)],('cache','score'):[tensor('index K','B','G',hd)],('weight','score'):[tensor('weights','B','T',h)],('score','candidate'):[tensor('causal logits','B','T','G')],('score','filter'):[tensor('causal logits','B','T','G')],('candidate','filter'):[dict(tensor('candidate mask','B','T','G'),dtype='bool')],('score','select'):[tensor('causal logits','B','T','G')],('filter','select'):[tensor('masked logits','B','T','G')],('select','out'):[dict(tensor('global IDs','B','T','N'),dtype='int32')]})
    states=[{'id':f'index_bank_{r}','node':'cache','kind':'kv','shape':['B','G',hd],'dtype':'activation','capacity':'growing','group_size':r,'group_rounding':'floor','layer_count':count,'count':1,'logical':True} for r,count in sorted(full.items())]
    m={'id':'indexer','title':'Hierarchical sparse indexer','kind':'index','count':f'{sum(groups.values())} index sources','graph':graph(ns,es),'states':states,
       'cost':{'kind':'v41_indexer','hidden':d,'layers':sum(groups.values()),'qrank':qr,'index_heads':h,'index_head_dim':hd,'main_head_dim':main_hd,'topk':k,'layer_groups':[{'layers':cnt,'ratio':r,'owns_k':own,'candidate_source':r==1 and own,'uses_candidates':r==1 and not own} for (r,own),cnt in sorted(groups.items())]},
       'figure_detail':{'lines':['Full: K from the unrotated main latent; Reindex: reuse K and compute a new Q/score. Q/K use tail RoPE and simulated FP4.','Decoder L20: max per block, pin newest reachable block, select candidates; later Reindex masks scores before position Top-K.']},
       'learning_detail':{'title':'Two-level selection','lines':[
          'All index sources compute their own Q from normalized main Q latent, with tail RoPE and FP4 simulation. Only Full owns K = RMSNorm(Wk(latent)); rotate at group start before main latent is rotated.',
          'Index score = Σ_h ReLU(q_h · k) × head_weight_h / √(H×d_index); mask positions ≥ floor(t/r). Head weights are unrestricted linear outputs.',
          f'At decoder L20, pad scores with −∞ to multiples of {block}, take max in each block, set newest reachable block to +∞ to retain it, then Top-{cs:,} blocks. Discard −∞ picks and expand the Boolean mask to positions.',
          f'Later Reindex layers apply the L20 mask, then Top-{k} positions. Source L20 itself uses unfiltered causal scores for its own Top-K; encoder Full layers have no candidate restriction.',
          'Top-K width = min(K, completed global groups at end of chunk); sort selected IDs by position and set positions outside the query’s causal bound to −1. Shift remaining IDs by local-bank length.',
          'Reference computes dense index dot products before applying masks, including future slots during prefill; logical causal pair counts are lower bounds and do not claim optimized sparse candidate arithmetic.']}}
    return attach(m,source,['Indexer.__init__','Indexer.forward','select_candidate_blocks'],[
        (['qr','latent','x','q','key','weight','cache','score','filter','select','out'],'Shared index key, independent Q and weights, causal selection and downstream candidate restriction.','Indexer.forward'),(['candidate'],'Block maximum, forced newest reachable block, top blocks and expanded Boolean mask.','select_candidate_blocks')])


def mhc(c,source,kernel):
    d,h,steps=c['hidden_size'],c['hc_mult'],c['hc_sinkhorn_iters'];size=(2+h)*h;l=c['num_hidden_layers']
    ns=[n('x','Residual streams x',0,.50,.60,f'[B,T,{h},{fmt(d)}]',shape='text'),
        n('weights','Flatten + RMSNorm + linear',1,.55,.68,f'{h*d:,} → {size}; split {h}/{h}/{h*h}'),
        n('previous','Pre from prior sublayer',2,.13,.24,f'[B,T,{h}]',shape='text'),
        n('pre','Next pre-gate',2,.39,.23,'σ(a·s+b)+ε','key'),
        n('post','Current post-gate',2,.64,.23,'2σ(a·s+b)'),
        n('comb','Residual matrix',2,.88,.22,f'{steps} Sinkhorn steps','key'),
        n('collapse','Weighted stream sum',3,.16,.29,f'{h}D → D','key'),
        n('core','RMSNorm + Attention / FFN',4,.16,.29,'D-wide sublayer','key'),
        n('expand','Expand core output',5,.28,.46,f'D → {h} streams'),n('mix','Mix original streams',5,.83,.30,'combᵀ @ x','key'),
        n('sum','+',6,.51,shape='op'),n('out','Updated streams',7,.51,.58,f'[B,T,{h},{d:,}]',shape='text')]
    es=[e('x','weights'),e('weights','pre',from_frac=.25),e('weights','post',from_frac=.56),e('weights','comb',from_frac=.9),
        e('previous','collapse'),e('x','collapse',route='left',from_port='left',to_port='left'),e('collapse','core'),
        e('core','expand',to_frac=.20),e('post','expand',to_frac=.78),e('comb','mix'),e('x','mix',route='right',from_port='right',to_port='right'),
        e('expand','sum',to_port='left'),e('mix','sum',to_port='right'),e('sum','out')]
    streams=tensor('streams','B','T',h,d);hidden=tensor('hidden','B','T',d);p=tensor('gate','B','T',h);comb=tensor('matrix','B','T',h,h)
    annotate_edges(es,{('x','weights'):[streams],('weights','pre'):[p],('weights','post'):[p],('weights','comb'):[comb],('previous','collapse'):[p],('x','collapse'):[streams],('collapse','core'):[hidden],('core','expand'):[hidden],('post','expand'):[p],('comb','mix'):[comb],('x','mix'):[streams],('expand','sum'):[streams],('mix','sum'):[streams],('sum','out'):[streams]})
    m={'id':'mhc','title':'Single-Pass mHC','short_title':'Single-Pass mHC','kind':'other','count':f'{2*l} independent wrappers','graph':graph(ns,es),
       'states':[],'cost':{'kind':'mhc','hidden':d,'layers':2*l,'streams':h,'sinkhorn_steps':steps,'final_pre_collapse':True},
       'figure_detail':{'lines':['Read pre-gate from previous sublayer. The current projection emits post/mix for this sublayer and pre for its successor.','First pre is one-hot [1,0,0,0]; final collapse consumes the last FFN’s pre-gate.']},
       'learning_detail':{'title':'Shifted pre-gate ownership','lines':[
          'Flatten x over streams and D, use unweighted FP32 RMS normalization with model norm_eps. Linear gives N pre, N post, N×N comb logits.',
          'Apply the separate learned scale and bias for each part. pre_next = sigmoid(pre_logits)+hc_eps; post = 2 sigmoid(post_logits).',
          'Comb = row-softmax + hc_eps; column normalize by sum+eps first, then repeat row/column normalization steps−1 times.',
          'Current core reads weighted sum Σ_i pre_prev_i x_i, followed by its own learned RMSNorm and operation. y_i = post_i·core + Σ_j comb_ji x_j.',
          'Attention produces pre for the FFN; the FFN produces pre for the next attention. Engram adds to streams before calculating their current mixes. First gate is one-hot; last FFN pre is used to collapse into the LM head.',
          'Previous pre-gate is per-token inter-sublayer activation, with no persistent sequence state.']}}
    attach(m,source,['Block.hc_mixes','Block.hc_pre','Block.hc_post','Block.forward','make_identity_pre_mix','Transformer.forward'],[
        (['weights','pre','post','comb'],'Current projection generates shifted pre and current post/comb.','Block.hc_mixes'),(['previous','collapse','core'],'Collapse reads incoming pre from previous sublayer.','Block.forward'),(['expand','mix','sum','out'],'Update residual using post and transposed comb.','Block.hc_post')])
    cite(m,kernel,'hc_split_sinkhorn_kernel',['pre','post','comb'],'Exact split activation and alternating Sinkhorn normalizations.')
    return m


def engram(c,source,hash_source):
    d,h,size,nheads,hd=(c[k] for k in ('hidden_size','hc_mult','engram_max_ngram_size','engram_n_heads','engram_head_dim'))
    layers=c['engram_layer_ids'];rows=c['engram_num_embeddings'];cols=(size-1)*nheads;width=cols*hd
    ns=[n('ids','Token IDs',0,.23,.42,'[B,T]',shape='text'),n('x','Residual streams',6,.84,.29,f'[B,T,{h},{d:,}]',shape='text'),
        n('map','Normalized-token lookup',1,.23,.42,f'{c["engram_compressed_vocab_size"]:,} compressed IDs'),
        n('history','Lookback + pad at boundary',2,.23,.42,f'{size} IDs · current and history'),
        n('hash','Rolling XOR hash + offset',3,.23,.42,f'2–{size}-gram · {nheads} heads','key'),
        n('embed','Independent hash tables',4,.23,.42,f'{cols} rows × {hd} per token','key'),
        n('wkv','Flatten + joint K/V projection',5,.23,.42,f'{width:,} → {(h+1)*d:,}'),
        n('keys','Stream-specific keys',6,.17,.32,f'{h} × {d:,}'),n('value','Shared value',6,.53,.28,f'{d:,}'),
        n('dot','Per-stream RMS-normalized dot',7,.23,.44,'weighted dot / √D','key'),
        n('gate','Signed sqrt → sigmoid',8,.23,.44,'σ(copysign(√max(|dot|,1e−6),dot))','key'),
        n('add','Gate × shared value + residual',9,.55,.76,f'{h} × {d:,}','key'),n('out','Updated residual streams',10,.55,.67,shape='text')]
    es=[e('ids','map'),e('map','history'),e('history','hash'),e('hash','embed'),e('embed','wkv'),e('wkv','keys',from_frac=.22),e('wkv','value',from_frac=.82),
        e('keys','dot'),e('x','dot',from_port='top',to_port='right',route='direct'),e('dot','gate'),e('gate','add',to_frac=.22),e('value','add',from_port='top',to_port='bottom',to_frac=.48,route='direct'),
        e('x','add',from_port='right',to_port='right',route='right',from_frac=.70,to_frac=.80),e('add','out')]
    stream=tensor('streams','B','T',h,d);tok=tensor('IDs','B','T');val=tensor('value','B','T',d)
    annotate_edges(es,{('ids','map'):[tok],('map','history'):[tok],('history','hash'):[tensor('lookback IDs','B','T',size)],('hash','embed'):[dict(tensor('row IDs','B','T',cols),dtype='int64')],('embed','wkv'):[tensor('retrieved rows','B','T',cols,hd)],('wkv','keys'):[stream],('wkv','value'):[val],('keys','dot'):[stream],('x','dot'):[stream],('dot','gate'):[tensor('scores','B','T',h)],('gate','add'):[tensor('gates','B','T',h)],('value','add'):[val],('x','add'):[stream],('add','out'):[stream]})
    params=sum(rows)*hd
    m={'id':'engram','title':'Engram conditional memory','kind':'embedding','count':'Layers 1 / 14 (zero-based)','graph':graph(ns,es),'overview_level':2,
       'abstraction':{'groups':[{'id':'lookup','members':['map','history','hash','embed'],'label':'N-gram hash lookup','sub':f'2–{size}-gram × {nheads} heads · {cols} rows','lane':.23,'width':.44,'role':'key'},
           {'id':'project','members':['wkv','keys','value'],'label':'Joint K/V projection','sub':f'{width:,} → {h} keys + 1 value','lane':.32,'width':.58},
           {'id':'gatecore','members':['dot','gate'],'label':'Normalized match + signed sqrt','sub':'One gate per stream','lane':.23,'width':.44,'role':'key'}],
           'edge_layout':{'value->add':{'from_port':'top','from_frac':.93,'to_port':'bottom','to_frac':.60,'route':'direct'},'keys->dot':{'from_frac':.28,'to_frac':.60}}},
       'cost':{'kind':'engram','hidden':d,'layers':len(layers),'streams':h,'hash_columns':cols,'embedding_dim':hd,'table_rows':sum(rows)},
       'states':[{'id':'token_history','node':'history','kind':'other','shape':['B','S'],'dtype':'int64','capacity':'growing','layer_count':1,'count':1}],
       'figure_detail':{'lines':[f'{params/1e9:.2f}B lexical table weights across two independent tables; 24 rows accessed at each Engram layer.',
          'Per-stream keys gate a shared value. token_mask=True for text; False for image → gate 0 and DEAD=-1 in history.']},
       'learning_detail':{'title':'Hash, lookup and gated write','lines':[
          'Compress raw token IDs by tokenizer normalization (NFKC/NFD, accent removal, lowercasing and whitespace); incomplete byte tokens retain raw identity.',
          f'token_mask=True for text, False for image; None means all text. Store DEAD=-1 for masked tokens. Gather current + {size-1} previous IDs; pad the first out-of-range or DEAD position and every older lookback.',
          'Per layer and lookback use a fixed odd int64 multiplier, seeded by 10007×layer_id. Rolling XOR of multiplied IDs gives each n-gram hash. Each (n,head) uses separate prime modulus plus cumulative bucket offset.',
          f'Two tables have {rows[0]:,} and {rows[1]:,} rows; each row {hd} features. Gather {cols} rows, dequantize FP8 rows to BF16, flatten to {width:,}, project to {(h+1)*d:,}; split four keys and one shared value.',
          'For each stream dot = Σ_j x_j k_j q_weight_j k_weight_j / (√D × RMS(x) × RMS(k)); both RMS use norm_eps. Gate = sigmoid(copysign(sqrt(max(abs(dot),1e−6)),dot)).',
          'Add gate_i × shared_value to each original stream in FP32 then cast. token_mask=False sets every stream gate to zero; None leaves all gates active.',
          'Source allocates a full-length compressed int64 ID history shared by both Engram layers. Only the latest three IDs are mathematically required by the hash. Table weight/lookup traffic is distinct from dense matmul FLOPs.']}}
    attach(m,source,['Engram.__init__','Engram.forward','ParallelEngramEmbedding.forward','Transformer.forward'],[
        (['embed','wkv','keys','value'],'Per-layer sharded table lookup, joint projection to independent keys and shared value.','Engram.forward'),(['dot','gate','add','out'],'Learned scale product, per-stream normalized dot, signed sqrt and gated residual.','Engram.forward'),(['x'],'Apply Engram before the selected block.','Transformer.forward')])
    cite(m,hash_source,'build_compressed_token_map',['map'],'Tokenizer normalization and compact token IDs.')
    cite(m,hash_source,'NgramHashState.forward',['history','hash'],'Boundary-aware cached lookback, rolling XOR, prime modulus and offsets.')
    cite(m,hash_source,'EngramLayout.from_args',['embed'],'Disjoint prime-sized bucket ranges for each layer, n-gram and head.')
    return m


def mainflow(c,source,rows):
    d,l,v,h=c['hidden_size'],c['num_hidden_layers'],c['vocab_size'],c['hc_mult'];types=[r['mode'] for r in rows]
    labels=[('tokens','Token IDs [B,T]',None),('embed','Token embedding',f'D = {fmt(d)}'),('streams','Replicate embedding',f'{h} residual streams'),
        ('encoder','Causal encoder · 20 layers','2 SWA + 18 CSA2 (ratio 2)'),('decoder','Causal decoder · 20 layers','20 CSA2 (ratio 1) · shared global KV'),
        ('collapse','Final weighted stream sum','Last FFN pre-gate · 4D → D'),('norm','Final RMSNorm',None),('head','LM head · last token',f'{d:,} → {v:,}'),('logits','Logits',f'[B,{v:,}]')]
    ids=[x[0] for x in labels];ns=[n(i,label,j,.50,.75,sub,shape='text' if i in {'tokens','logits'} else 'box') for j,(i,label,sub) in enumerate(labels)]
    for item in ns:
        if item['id']=='encoder':item.update(refs=['csa2','engram','mhc'],kind='attention',role='strong',sub='2 SWA + 18 CSA2 (r=2) · Engram L1/14')
        if item['id']=='decoder':item.update(refs=['csa2','indexer','mhc','moe'],kind='attention',role='strong')
    stream=tensor('streams','B','T',h,d);hidden=tensor('hidden','B','T',d);gate=tensor('incoming pre-gate','B','T',h)
    es=[e(a,b,tensors=[tensor('IDs','B','T')] if a=='tokens' else [tensor('logits','B',v)] if a=='head' else [stream,gate] if a in {'streams','encoder','decoder'} else [hidden]) for a,b in zip(ids,ids[1:])]
    return {'kind':'graph','hidden':d,'layers':l,'vocab':v,'context':c['max_position_embeddings'],'tied_embeddings':False,'logits_policy':'last_token',
       'execution':{'unit':'transformer layer','independent_parameter_layers':l,'executed_layers':l,'parameter_sharing':False,'layer_types':types,'ffn_types':['moe']*l,'embedding_head_shared':False,'residual_streams':h,
           'compress_ratios':[r['ratio'] for r in rows],'csa2_schedule':rows,'reference_prefill_layers':l},
       'graph':graph(ns,es,spine=ids,groups=[{'label':'40 independent layers','label_right':'Single-Pass mHC + MoE in every layer','nodes':['encoder','decoder']}]),
       'evidence':[reference(source,'Transformer.forward'),reference(source,'Block.forward'),reference(source,'ParallelHead.forward')]}


def build(c,source,kernel,hash_source):
    rows=schedule(c)
    if (c['num_hidden_layers']!=40 or c['kv_source_layer_ids']!=[2,8,14,20] or c['index_source_layer_ids']!=[2,8,14,20,24,28,32,36]
            or c['candidate_source_layer_id']!=20 or c['compress_ratios'][:40]!=[0]*2+[2]*18+[1]*20 or c['hc_mult']!=4 or c['engram_layer_ids']!=[1,14]
            or c['num_key_value_heads']!=1 or c['n_shared_experts']!=1 or c['scoring_func']!='sqrtsoftplus' or not c['norm_topk_prob']):
        raise SpecError('Unreviewed DeepSeek V4.1 checkpoint schedule')
    return mainflow(c,source,rows),[csa_schedule(c,source,rows),attention(c,source,kernel,rows),compressor(c,source,rows),indexer(c,source,rows),mhc(c,source,kernel),engram(c,source,hash_source),v4_moe(c,source,hash_routing=False)]
