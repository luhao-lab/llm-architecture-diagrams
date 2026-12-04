"""Source-reviewed layer-depth recurrence and attention residuals."""
from __future__ import annotations

from llm_architecture_diagrams.adapters.builders import annotate_edges, cache_state, e, fmt, graph, n
from llm_architecture_diagrams.adapters.catalog import routed_moe
from llm_architecture_diagrams.adapters.expanded import attach, node, reference
from llm_architecture_diagrams.core.schema import SpecError, validate_spec
from llm_architecture_diagrams.core.semantic_graph import tensor

FAMILIES = {'inkling2', 'inkling2_text', 'inkling2_loop_text', 'glm5_next_text'}


def conv_state(identifier, anchor, channels, kernel, count=1, dtype='fp32_reference'):
    return {'id': identifier, 'node': anchor, 'kind': 'conv', 'count': count,
            'shape': ['B', channels, kernel], 'dtype': dtype, 'capacity': 'fixed'}


def inkling_attention(c, source, prefix, local, layers, visits):
    d, dr, kernel = c['hidden_size'], c['d_rel'], c['sconv_kernel_size']
    h, kv, hd = (c[('swa_' if local else '') + key] for key in ('num_attention_heads', 'num_key_value_heads', 'head_dim'))
    window = c['sliding_window_size'] if local else None
    extent = window if local else c['rel_extent']
    kind = 'Sliding' if local else 'Global'
    ns = [n('xq','Query input',0,.18,.27,f'[B,T,{fmt(d)}]',shape='text'),
          n('xk','Key input',0,.50,.27,f'[B,T,{fmt(d)}]',shape='text'),
          n('xv','Value input',0,.82,.27,f'[B,T,{fmt(d)}]',shape='text'),
          n('q','Q projection',1,.18,.27,f'{h} × {hd}'),
          n('k','K projection',1,.50,.27,f'{kv} × {hd}'),
          n('v','V projection',1,.82,.27,f'{kv} × {hd}'),
          n('qnorm','Scale + L2 clip',2,.18,.27,f'≤ {c["qk_l2_clip_threshold"]:.2f}'),
          n('kconv','Static short conv' if local else 'Dynamic short conv',2,.50,.28,f'Kernel {kernel}'),
          n('vconv','Static short conv' if local else 'Dynamic short conv',2,.82,.28,f'Kernel {kernel}'),
          n('knorm','L2 clip',3,.50,.27,f'≤ {c["qk_l2_clip_threshold"]:.2f}'),
          n('vnorm','RMSNorm',3,.82,.27,'No learned gain'),
          n('cache','K/V cache',4,.67,.47,f'{kv} × {hd} · '+(f'window {window:,}' if local else 'full history'),'key'),
          n('bias','Relative bias + sink',4,.10,.19,f'{h} heads · {dr} × {extent:,}'),
          n('attention',f'{kind} causal GQA',5,.50,.77,f'{h//kv}:1 sharing · sink in softmax','key'),
          n('out','Sigmoid gate × AV → linear',6,.50,.72,f'{fmt(h*hd)} → {fmt(d)}'),
          n('y','Attention output',7,.50,.5,f'[B,T,{fmt(d)}]',shape='text')]
    es = [e('xq','q'),e('xk','k'),e('xv','v'),e('q','qnorm'),e('k','kconv'),e('v','vconv'),
          e('kconv','knorm'),e('vconv','vnorm'),e('knorm','cache',to_frac=.15),e('vnorm','cache',to_frac=.84),
          e('qnorm','attention',to_frac=.30),e('cache','attention',to_frac=.80),
          e('xq','bias',route='left',from_port='left',to_port='left'),e('bias','attention',to_frac=.07),
          e('xq','out',route='left',from_port='left',to_port='left'),e('attention','out'),e('out','y')]
    if not local:
        ns.append(n('logscale','Position log scale',3,.23,.27,'After Q clip'))
        es = [x for x in es if (x['from'],x['to'])!=('qnorm','attention')]
        es += [e('qnorm','logscale'),e('logscale','attention',to_frac=.30,from_frac=.8)]
        # Each branch computes both its projected features and dynamic taps from the same input.
        for identifier, label in [('k','K + dynamic taps'),('v','V + dynamic taps')]:
            next(item for item in ns if item['id']==identifier).update(label=label,sub=f'{kv} × {hd} + {kv} × {kernel}')
    hidden = tensor('hidden','B','T',d)
    q = tensor('Q','B','T',h,hd); k = tensor('K','B','T',kv,hd); v = tensor('V','B','T',kv,hd)
    annotate_edges(es, {('xq','q'):[hidden],('xk','k'):[hidden],('xv','v'):[hidden],('q','qnorm'):[q],
        ('qnorm','logscale'):[q],('qnorm','attention'):[q],('logscale','attention'):[q],
        ('k','kconv'):[k],('kconv','knorm'):[k],('knorm','cache'):[k],('v','vconv'):[v],('vconv','vnorm'):[v],('vnorm','cache'):[v],
        ('xk','kconv'):[hidden],('xv','vconv'):[hidden],('xq','bias'):[hidden],('xq','out'):[hidden],
        ('cache','attention'):[tensor('K','B',kv,'S',hd),tensor('V','B',kv,'S',hd)],
        ('bias','attention'):[tensor('relative logits','B',h,'T','S'),tensor('sink','B',h,'T',1)],
        ('attention','out'):[tensor('AV','B','T',h*hd)],('out','y'):[hidden]})
    if not local:
        for identifier in ('k','v'):
            next(item for item in es if (item['from'],item['to'])==(identifier,identifier+'conv'))['tensors'].append(tensor('dynamic taps','B','T',kv,kernel))
    a = {'id':'local_gqa' if local else 'global_gqa','kind':'attention','title':f'{kind} GQA with relative bias',
         'count':f'{layers} parameter layers · {visits} visits','overview_level':3,'graph':graph(ns,es),
         'states':[dict(cache_state('cache',kv,hd,window=window),logical=True),
                   conv_state('key_conv','kconv',kv*hd,kernel),conv_state('value_conv','vconv',kv*hd,kernel)],
         'cost':{'kind':'inkling_attention','layers':visits,'parameter_layers':layers,'hidden':d,'heads':h,'kv_heads':kv,
                 'head_dim':hd,'rel_dim':dr,'rel_extent':extent,'kernel':kernel,'dynamic':not local,**({'window':window} if window else {})},
         'figure_detail':{'lines':[f'{layers} weight sets · {visits} independent execution caches',
             'Input-dependent relative bias and sink; no RoPE.','Static K/V short conv.' if local else 'Dynamic K/V short conv; log scale on Q and relative channels.']},
         'learning_detail':{'title':'Relative position bias and attention normalization','lines':[
             'Q projection → learned per-coordinate scale → L2 clip; K uses unweighted L2 clip, V unweighted RMSNorm.',
             'Q and relative channels receive a position log scale only for global layers.',
             f'τ = 1 + {c["log_scaling_alpha"]:g} log(max((position+1)/{c["log_scaling_n_floor"]:,},1)).',
             'Relative projection → learned scale and L2 clip → learned distance profile; bias zero outside its extent.',
             'Add input-projected sink logit before softmax, then discard its probability (zero sink value).',
             'Output gate is sigmoid(W_gate x_q) applied featurewise before the output projection.',
             f'Static convolution: (x + DWConv(x))/√({kernel}+1).' if local else
             f'Dynamic convolution: per-head projected taps + static per-channel taps; (x + convolution)/√(2×{kernel}+1).']}}
    p = prefix + ('SlidingAttention' if local else 'FullAttention')
    return attach(a,source,[p+'.forward',prefix+'QueryProjection.forward',prefix+'KeyValueProjection.forward',
        prefix+'RelativePositionBias.forward',prefix+'GatedOutputProjection.forward','eager_attention_forward',
        prefix+('ShortConvolution.forward' if local else 'DynamicShortConvolution.forward')], [
        (['q','qnorm']+([] if local else ['logscale']),'Learned scale and L2 clip; global Q receives position log scale.',prefix+'QueryProjection.forward'),
        (['k','v','kconv','vconv','knorm','vnorm'],'K/V are projected, short-convolved and normalized separately.',prefix+'KeyValueProjection.forward'),
        (['bias'],'Input-dependent distance profile and input-projected sink.',p+'.forward'),
        (['cache','attention'],'Cache update and sink-aware causal attention.',p+'.forward'),
        (['out'],'Sigmoid gate on AV precedes the output projection.',prefix+'GatedOutputProjection.forward')])


def inkling_attnres(c, source, prefix, local_ids, order, block):
    d, layers = c['hidden_size'],c['num_hidden_layers']
    # Rewind the completed-block bank before every extra core pass.
    bank=0; score_entries=0; previous=-1
    for i in order:
        if i <= previous:
            bank=i//block
        if i:
            score_entries+=(bank+1)*(1 if i in local_ids else 3)
        if i%block==0:
            bank+=1
        score_entries+=bank+1
        previous=i
    score_entries+=bank+1  # final read
    queries=sum(1 if i in local_ids else 3 for i in range(1,layers))+layers+1
    ns=[n('bank','Completed block states',0,.25,.41,'[B,T,M,D]',shape='text'),
        n('partial','Current partial state',0,.75,.40,'[B,T,D]',shape='text'),
        n('stack','Stack completed + partial',1,.50,.75,'[B,T,M+1,D]'),
        n('norm','Unweighted RMSNorm',2,.66,.56,'FP32 · no learned gain'),
        n('query','Learned layer query',2,.16,.26,'1 or 3 × D',shape='text'),
        n('score','Dot product / √D',3,.49,.65,'Across blocks at same token'),
        n('softmax','Softmax over blocks',4,.49,.65,role='key'),
        n('read','Weighted normalized states',5,.49,.72,'Σ pⱼ norm(stateⱼ)','key'),
        n('out','Retrieved layer input',6,.49,.60,'[B,T,Q,D]',shape='text')]
    es=[e('bank','stack',to_frac=.2),e('partial','stack',to_frac=.8),e('stack','norm'),e('norm','score',to_frac=.68),
        e('query','score',to_frac=.15),e('score','softmax'),e('softmax','read'),
        e('norm','read',route='right',from_port='right',to_port='right'),e('read','out')]
    annotate_edges(es,{('bank','stack'):[tensor('completed','B','T','M',d)],('partial','stack'):[tensor('partial','B','T',d)],
        ('stack','norm'):[tensor('stacked states','B','T','M+1',d)],('norm','score'):[tensor('normalized keys','B','T','M+1',d)],
        ('norm','read'):[tensor('normalized values','B','T','M+1',d)],('query','score'):[tensor('learned queries','Q',d)],
        ('score','softmax'):[tensor('logits','B','T','Q','M+1')],('softmax','read'):[tensor('weights','B','T','Q','M+1')],('read','out'):[tensor('retrieved inputs','B','T','Q',d)]})
    m={'id':'attnres','title':'Block Attention Residual','kind':'other','count':f'{block} layers per block','overview_level':3,
       'graph':graph(ns,es),'states':[],'cost':{'kind':'inkling_attnres','layers':len(order),'parameter_layers':layers,
          'hidden':d,'query_vectors':queries,'score_entries':score_entries,'block_size':block},
       'figure_detail':{'lines':['Attention across layer blocks at the same token, using learned queries.',
          'Global attention retrieves separate Q/K/V inputs; local attention and FFN retrieve one.']},
       'learning_detail':{'title':'Depth-wise residual retrieval','lines':[
          'FP32 RMSNorm: s / √(mean(s²)+ε); both key and value use normalized states.',
          'For each learned query, evaluate softmax(q · norm(state) / √D) across the block dimension.',
          'Read a weighted sum of normalized values (no causal mask over block depth).',
          'The first decoder attention bypasses retrieval. Each FFN and the final output perform one retrieval.',
          'The bank is per-forward activation state, not a sequence KV cache.']}}
    symbol=prefix+'BlockAttentionResidual.forward'
    return attach(m,source,[symbol,prefix+'TextModel.forward'],[
        (['bank','partial','stack','norm','query','score','softmax','read','out'],'Learned query attention over normalized completed and partial block states.',symbol)])


def inkling_decoder(c,source,prefix,visits):
    d, kernel, layers=c['hidden_size'],c['sconv_kernel_size'],c['num_hidden_layers']
    ns=[n('x','Current partial block',0,.50,.62,f'[B,T,{fmt(d)}]',shape='text'),
        n('bank','Completed block bank',0,.12,.25,'Per token',shape='text'),
        n('read1','Attention Residual read',1,.50,.69,'Local: one · Global: Q, K, V','key'),
        n('norm1','Input RMSNorm',2,.50,.61),n('attention','Local / global attention',3,.50,.70,'5 local : 1 global','key'),
        n('conv1','Residual short convolution',4,.50,.66,f'Kernel {kernel}'),
        n('boundary','Block boundary update',5,.50,.75,'Append previous partial or add it','key'),
        n('read2','FFN Attention Residual read',6,.50,.75,'Updated bank and partial','key'),
        n('norm2','FFN RMSNorm',7,.50,.60),n('moe','Softcapped SwiGLU MoE',8,.50,.70,f'Top {c["num_experts_per_tok"]} of {c["n_routed_experts"]}','key'),
        n('conv2','Residual short convolution',9,.50,.66,f'Kernel {kernel}'),
        n('add','+',10,.50,shape='op'),n('y','Next partial block',11,.50,.52,f'[B,T,{fmt(d)}]',shape='text')]
    es=[e('x','read1'),e('bank','read1',to_frac=.15),e('read1','norm1'),e('norm1','attention'),e('attention','conv1'),
        e('conv1','boundary'),e('x','boundary',route='right',from_port='right',to_port='right'),
        e('bank','boundary',route='left',from_port='left',to_port='left'),e('boundary','read2'),e('read2','norm2'),
        e('norm2','moe'),e('moe','conv2'),e('conv2','add'),e('boundary','add',route='right',from_port='right',to_port='right',residual=True),e('add','y')]
    hidden=tensor('partial','B','T',d)
    annotate_edges(es,{(x['from'],x['to']):[tensor('block bank','B','T','M',d)] if x['from']=='bank' else [hidden] for x in es})
    next(e for e in es if (e['from'],e['to'])==('boundary','read2'))['tensors']=[hidden,tensor('updated block bank','B','T','M_updated',d)]
    for item in ns:
        if item['id']=='attention':item['kind']='attention'
        elif item['id']=='moe':item['kind']='expert'
        elif item['id']=='boundary':item['kind']='index'
    m={'id':'decoder','title':'One Inkling decoder layer','kind':'other','count':f'{layers} weight sets · {visits} visits',
       'graph':graph(ns,es,spine=['x','read1','norm1','attention','conv1','boundary','read2','norm2','moe','conv2','add','y']),
       'overview_level':2,'abstraction':{'groups':[
          {'id':'attention_read','members':['read1','norm1'],'label':'Attention Residual + norm','sub':'Local: 1 input · global: 3','lane':.50,'width':.70,'role':'key'},
          {'id':'ffn_read','members':['read2','norm2'],'label':'FFN Residual read + norm','lane':.50,'width':.70,'role':'key'}]},
       'states':[conv_state('attention_conv','conv1',d,kernel),conv_state('ffn_conv','conv2',d,kernel)],
       'cost':{'kind':'inkling_postconv','layers':visits,'parameter_layers':layers,'hidden':d,'kernel':kernel},
       'figure_detail':{'lines':['Boundary layer: append incoming partial to bank; attention starts a new partial.',
          'Other layers add attention to incoming partial. FFN always adds its branch output.']},
       'learning_detail':{'title':'Blockwise residual update','lines':[
          'Layer 0 bypasses the first Attention Residual read.',
          'At zero-based layers 0,6,12,…, the incoming partial becomes completed history.',
          'The MLP reads the updated bank and partial; the outgoing partial is partial + convolved MLP output.',
          'Loop passes after the first inject distinct messages before Q, K, V and the MLP norm.'] if prefix.endswith('Loop') else [
          'Layer 0 bypasses the first Attention Residual read.',
          'At zero-based layers 0,6,12,…, the incoming partial becomes completed history.',
          'The MLP reads the updated bank and partial; the outgoing partial is partial + convolved MLP output.']}}
    symbols=[prefix+'SlidingDecoderLayer.forward',prefix+'FullDecoderLayer.forward',prefix+'TextModel.forward']
    if prefix.endswith('Loop'):
        symbols.extend([prefix+'SlidingLoopDecoderLayer.forward',prefix+'FullLoopDecoderLayer.forward'])
    return attach(m,source,symbols,[
        (['read1','norm1','attention','conv1','boundary','read2','norm2','moe','conv2','add'],
         'Block boundary saves incoming partial, otherwise add attention residual; FFN always adds its residual.',symbols[0]),
        (['bank','x','y'],'The caller propagates the completed bank separately from the current partial.',symbols[2])])


def inkling_loop(c,source,prefix,start,end,passes):
    d=c['hidden_size']; core=end-start; rank=c['loop_config']['gate_rank']; blocks=core//c['n_layers_per_attn_res_block']
    # One reusable core with an explicit previous-pass input and reset snapshot.
    ns=[n('pre','Prelude output + block bank',0,.27,.48,'Snapshot once',shape='text'),
        n('previous','Previous core pass',0,.76,.40,f'{blocks} states · passes 2–{passes}',shape='text'),
        n('reset','Reset to Prelude snapshot',1,.27,.47),
        n('messages','Read four learned messages',1,.76,.40,'Q / K / V / MLP','key'),
        n('gate','Message gate at each input',2,.76,.40,'(1−f)x + g·m','key'),
        n('core',f'{core} shared decoder layers',3,.50,.78,f'Pass 1 unconditioned · later passes gated','key'),
        n('after','Core pass output',4,.50,.65,'Last pass → Coda',shape='text')]
    es=[e('pre','reset'),e('previous','messages'),e('messages','gate'),e('reset','core',to_frac=.22),e('gate','core',to_frac=.84),e('core','after'),
        e('after','previous',feedback=True,route='right',from_port='right',to_port='right')]
    annotate_edges(es,{('pre','reset'):[tensor('prelude partial','B','T',d),tensor('prelude bank','B','T','P',d)],
       ('reset','core'):[tensor('prelude partial','B','T',d),tensor('prelude bank','B','T','P',d)],
       ('previous','messages'):[tensor('previous pass states','B','T',blocks,d)],('messages','gate'):[tensor('messages','B','T',4,d)],
       ('gate','core'):[tensor('gated inputs','B','T',4,d)],('core','after'):[tensor('partial','B','T',d),tensor('completed bank','B','T','M',d)],
       ('after','previous'):[tensor('previous pass states','B','T',blocks,d)]})
    loop={'id':'loop','title':'Shared core · restart and message passing','kind':'other','count':f'{passes} passes','graph':graph(ns,es),
       'states':[],'overview_level':3,'overview':True,
       'execution':{'independent_parameter_layers':core,'executed_layers':core*passes,'rounds':passes,'parameter_sharing':True},
       'cost':{'kind':'inkling_loop_message','layers':core*(passes-1),'parameter_layers':core,'hidden':d,'rank':rank,'bank_size':blocks},
       'figure_detail':{'lines':[f'Each pass starts from the same Prelude state; only messages carry prior-pass information.',
          f'{core} shared weights × {passes} passes; K/V and convolution states remain separate.']},
       'learning_detail':{'title':'Exact loop schedule','lines':[
          'Save Prelude partial and completed bank before pass 1.',
          'Pass 1 uses no messages. Later passes reset both partial and bank to the Prelude snapshot.',
          'Read previous-pass internal completed states (exclude the Prelude boundary), plus previous final partial.',
          'Each core layer has four distinct learned retrieval queries and input gates.',
          'At each block boundary, append incoming partial to completed bank after computing the layer.',
          'Later pass p (zero-based ≥1) uses slot L + (p−1)×core + (layer−start); pass 0 uses layer index.',
          'Pass 0 and the later passes have separate caches; after final pass, continue into Coda.']}}
    symbol=prefix+'TextModel.forward'
    return attach(loop,source,[symbol,prefix+'MessageAttentionResidual.forward',prefix+'MessageGate.forward'],[
        (['pre','previous','reset','core','after'],'Reset to Prelude for each repeat, retain separate cache copies and continue from last pass.',symbol),
        (['messages'],'Each core layer reads four queries from previous-pass states.',prefix+'MessageAttentionResidual.forward'),
        (['gate'],'Independent forget/message tanh gates mix hidden and retrieved message.',prefix+'MessageGate.forward')])


def inkling_message(c,source,prefix):
    d=c['hidden_size']; rank=c['loop_config']['gate_rank']
    ns=[n('x','Current input x',0,.24,.37,f'[B,T,{fmt(d)}]',shape='text'),n('m','Retrieved message m',0,.76,.37,f'[B,T,{fmt(d)}]',shape='text'),
        n('norm','RMSNorm both + concatenate',1,.50,.74,f'{fmt(2*d)} · no learned gain'),
        n('down','Linear bottleneck',2,.50,.55,f'{fmt(2*d)} → {rank}'),
        n('fg','Forget projection + tanh',3,.24,.42,f'{rank} → {fmt(d)} · f'),
        n('mg','Message projection + tanh',3,.76,.42,f'{rank} → {fmt(d)} · g'),
        n('mix','Elementwise residual mix',4,.50,.82,'(1 − f) ⊙ x + g ⊙ m','key'),
        n('out','Gated input',5,.50,.6,f'[B,T,{fmt(d)}]',shape='text')]
    es=[e('x','norm',to_frac=.2),e('m','norm',to_frac=.8),e('norm','down'),e('down','fg',from_frac=.2),e('down','mg',from_frac=.8),
        e('fg','mix',to_frac=.3),e('mg','mix',to_frac=.7),e('x','mix',route='left',from_port='left',to_port='left'),
        e('m','mix',route='right',from_port='right',to_port='right'),e('mix','out')]
    hidden=tensor('hidden','B','T',d)
    annotate_edges(es,{(x['from'],x['to']):[tensor('concat','B','T',2*d)] if x['from']=='norm' else [tensor('latent','B','T',rank)] if x['from']=='down' else [hidden] for x in es})
    module={'id':'message_gate','title':'One loop message gate','kind':'other','count':'Four independent gates per core layer',
            'overview':False,'graph':graph(ns,es),'states':[],'cost':{'kind':'structural','layers':1,'hidden':d},
            'learning_detail':{'title':'Gate contract','lines':['Unweighted RMSNorm uses mean(x²)+ε before concatenating x with m.',
                 'Bottleneck projection has no activation; separate projections produce tanh forget and message gates.',
                 'Mix original x and m (before RMSNorm); compute gates and mix in FP32.',
                 'The four gates and two later passes are already counted in the shared core cost.']}}
    symbol=prefix+'MessageGate.forward'
    return attach(module,source,[symbol,prefix+'MessageGate.__init__'],[(['x','m','norm','down','fg','mg','mix','out'],'The two tanh gates mix the original hidden and message vectors.',symbol)])


def inkling_main(c,source,prefix,local_ids,order,start,end,passes):
    d,l,v,lv=c['hidden_size'],c['num_hidden_layers'],c['vocab_size'],c['unpadded_vocab_size']
    loop=passes>1; types=['sliding_attention' if i in local_ids else 'full_attention' for i in range(l)]
    def step(identifier,label,sub=None,refs=(),kind=None,shape='box'):
        return identifier,label,sub,list(refs),kind,shape
    steps=[step('tokens','Token IDs [B,T]',shape='text'),step('embed','Token embedding',f'{fmt(v)} × {fmt(d)}'),step('embed_norm','Embedding RMSNorm')]
    if loop:
        steps.extend([step('prelude','Prelude',f'{start} independent layers',['decoder'],'other'),
            step('core','Shared core',f'{end-start} layers × {passes} passes',['loop'],'other'),
            step('coda','Coda',f'{l-end} independent layers')])
    else:
        steps.extend([step('read1','Attention Residual read','Local: 1 input · global: Q/K/V',['attnres'],'other'),step('anorm','RMSNorm'),
            step('attn','Local / global attention','5 local → 1 global',['local_gqa','global_gqa'],'attention'),step('conv1','Short convolution',f'Kernel {c["sconv_kernel_size"]}'),
            step('boundary','Update partial / block bank','Boundary: append previous partial'),step('read2','FFN Residual read','One learned query'),step('fnorm','RMSNorm'),
            step('ffn','Softcapped SwiGLU MoE',f'Top {c["num_experts_per_tok"]} of {c["n_routed_experts"]}',['moe'],'expert'),step('conv2','Short convolution',f'Kernel {c["sconv_kernel_size"]}'),step('add','+',shape='op')])
    steps.extend([step('final_read','Final Attention Residual read'),step('final_norm','Final RMSNorm'),
        step('head','LM head',f'{fmt(d)} → {fmt(lv)}'),step('softcap','Tanh soft cap',f'cap {c["final_logit_softcapping"]:g}'),step('logits',f'Logits [B,T,{fmt(lv)}]',shape='text')])
    ns=[]
    for i,(identifier,label,sub,refs,kind,shape) in enumerate(steps):
        item=n(identifier,label,i,.5,.74,sub,'strong' if refs else 'normal',shape)
        if refs:item['refs']=refs
        if kind:item['kind']=kind
        ns.append(item)
    ids=[x['id'] for x in ns]; es=[]
    for a,b in zip(ids,ids[1:]):
        t=tensor('token IDs','B','T') if a=='tokens' else tensor('logits','B','T',lv) if ids.index(a)>=ids.index('head') else tensor('hidden','B','T',d)
        es.append(e(a,b,tensors=[t]))
    if not loop:
        es.extend([e('embed_norm','boundary',route='right',from_port='right',to_port='right',tensors=[tensor('previous partial','B','T',d)]),
                   e('boundary','add',route='right',from_port='right',to_port='right',residual=True,tensors=[tensor('partial','B','T',d)])])
    schedule={'unit':'decoder layer','independent_parameter_layers':l,'executed_layers':len(order),'parameter_sharing':loop,
              'layer_types':types,'ffn_types':['moe']*l,'embedding_head_shared':False,'execution_order':order}
    if loop:
        core=end-start
        schedule.update(prelude_layers=start,core_layers=core,coda_layers=l-end,core_passes=passes,
            cache_slots=list(range(start))+list(range(start,end))+list(range(l,l+(passes-1)*core))+list(range(end,l)))
        groups=[{'label':f'{l} parameter layers · {len(order)} executions','nodes':['prelude','core','coda'],'label_right':'5 local : 1 global'}]
    else:
        groups=[{'label':f'{l} independent layers','label_right':f'5 local : 1 global × {l//6}',
                 'nodes':ids[ids.index('read1'):ids.index('final_read')]}]
    return {'kind':'graph','hidden':d,'layers':l,'vocab':v,'logits_vocab':lv,'context':c['model_max_length'],
         'tied_embeddings':False,'execution':schedule,'graph':graph(ns,es,spine=ids,groups=groups),
         'evidence':[reference(source,prefix+'TextModel.forward'),reference(source,prefix+'ForCausalLM.forward')]}


def inkling(c,source,loop):
    prefix='Inkling2Loop' if loop else 'Inkling2'
    d,l,block=c['hidden_size'],c['num_hidden_layers'],c['n_layers_per_attn_res_block']
    local_ids=set(c['local_layer_ids'])
    if local_ids!={i for i in range(l) if (i+1)%6} or block!=6 or l%block or c['n_shared_experts'] or not c['attn_res_normalize_values'] or not c['use_gate_bias']:
        raise SpecError('Inkling adapter covers source-reviewed six-layer blocks with normalized values and biased sigmoid routing')
    start,end,passes=0,l,1
    if loop:
        loop_c=c['loop_config'];start,end,passes=(loop_c[k] for k in ('core_start','core_end','num_passes'))
        if loop_c.get('is_varloop') or not (0<start<end<l) or start%block or end%block or passes<2:
            raise SpecError('Inkling adapter requires fixed passes and aligned core blocks')
    order=list(range(start))+list(range(start,end))*passes+list(range(end,l))
    local=inkling_attention(c,source,prefix,True,len(local_ids),sum(i in local_ids for i in order))
    full=inkling_attention(c,source,prefix,False,l-len(local_ids),sum(i not in local_ids for i in order));full['overview']=False
    decoder=inkling_decoder(c,source,prefix,len(order)); decoder['overview']=loop
    residual=inkling_attnres(c,source,prefix,local_ids,order,block);residual['overview']=not loop
    m=routed_moe(d,len(order),c['n_routed_experts'],c['num_experts_per_tok'],c['intermediate_size'],0,'sigmoid_bias',
        scale=c['route_scale'],normalizer_eps=1e-20)
    m['count']=f'{l} parameter layers · {len(order)} visits';m['cost']['parameter_layers']=l;m['overview']=False
    m['title']='Softcapped SwiGLU MoE';node(m,'act').update(label='Softcapped SwiGLU',sub='cap(gate) × σ(raw gate) × cap(up)')
    m['learning_detail']={'title':'Softcapped SwiGLU and routing','lines':[
        f'Gate cap {c["mlp_gate_softcap"]:g}, up cap {c["mlp_up_softcap"]:g}; cap(z)=limit·tanh(z/limit).',
        'Sigmoid sees raw gate. Gate/up rows are contiguous, then the down projection.',
        'FP32 router: bias selects experts only; weights use original sigmoid scores and 1e−20 denominator epsilon.',
        f'Normalize selected weights and multiply by {c["route_scale"]:g}; accumulate expert outputs in FP32.']}
    m=attach(m,source,[prefix+'TopKRouter.forward',prefix+'SoftcappedSwiGLU.forward',prefix+'Experts.forward',prefix+'Experts._apply_gate',prefix+'SparseMoeBlock.forward'],[
        (['logits','scores','select','weights'],'Sigmoid scores and selection-only correction bias; original normalized scores times route scale.',prefix+'TopKRouter.forward'),
        (['up','act','down','merge'],'Softcapped gate and up; raw sigmoid gate; FP32 weighted expert accumulation.',prefix+'Experts.forward')])
    main=inkling_main(c,source,prefix,local_ids,order,start,end,passes)
    if loop:
        local['overview']=False
        loop_m=inkling_loop(c,source,prefix,start,end,passes)
        message=inkling_message(c,source,prefix)
        mods=[loop_m,decoder,residual,local,full,m,message]
    else:
        mods=[local,residual,decoder,full,m]
    return main,mods


def build(config,name=None):
    c=config.get('text_config',config); kind=c.get('model_type',config.get('model_type'));meta=config.get('_diagram',{})
    source={'label':meta['source_label'],'url':meta['source_url'],'sha256':meta['source_sha256']}
    if kind=='glm5_next_text':
        main,modules=glm_next(c,source)
    else:
        main,modules=inkling(c,source,kind=='inkling2_loop_text')
    spec={'schema_version':1,'title':name or meta['name'],'subtitle':meta['subtitle'],'parameters':meta['parameters'],'parameter_summary':meta['parameters'],
          'sources':[{'label':meta['config_label'],'url':meta['config_url']},source],
          'main':main,'modules':modules,'footnote':'Reviewed text backbone; multimodal encoders, auxiliary heads, checkpoint quantization and hardware kernels excluded.'}
    return validate_spec(spec)


def glm_kda(c,source,layers):
    p='Glm5NextText';d=c['hidden_size'];linear=c['linear_attn_config'];h,hd,k=(linear[key] for key in ('num_heads','head_dim','short_conv_kernel_size'))
    lower=linear['gate_lower_bound'];width=h*hd
    ns=[n('x','Normalized input x',0,.50,.70,f'[B,T,{fmt(d)}]',shape='text'),
        n('qkv','Q, K, V projections',1,.16,.30,f'3 × {fmt(width)}'),
        n('f','Forget bottleneck',1,.45,.26,f'{fmt(d)} → {hd} → {fmt(width)}'),
        n('z','Output bottleneck',1,.89,.20,f'{fmt(d)} → {hd} → {fmt(width)}'),
        n('conv','Depthwise causal conv + SiLU',2,.16,.30,f'Kernel {k} · Q/K/V'),
        n('decay','Safe log-decay g',2,.45,.26,f'{lower:g}·σ(exp(A_log)·(f+dt))','key'),
        n('gate','Sigmoid output gate',2,.89,.20),
        n('norm','Q/K L2Norm + Q scale',3,.16,.30,f'Q / √{hd} · V unchanged'),
        n('beta','Write gate β',1,.67,.17,f'σ(Wβx) · {h} heads'),
        n('state','Kimi Delta Attention',4,.40,.72,f'Vector decay · {h} × {hd} × {hd} state','key'),
        n('readout','Per-head RMSNorm',5,.40,.47),n('mul','×',6,.40,shape='op'),
        n('out','Output projection',7,.40,.60,f'{fmt(width)} → {fmt(d)}')]
    es=[e('x','qkv',from_frac=.15),e('x','f',from_frac=.43),e('x','z',from_frac=.90),e('qkv','conv'),e('f','decay'),e('z','gate'),
        e('conv','norm'),e('x','beta',from_frac=.69),e('norm','state',to_frac=.20),
        e('decay','state',to_frac=.68),e('beta','state',to_frac=.88),e('state','readout'),e('readout','mul'),e('gate','mul',from_port='top',to_port='right'),e('mul','out')]
    hidden=tensor('hidden','B','T',d); heads=tensor('heads','B','T',h,hd)
    annotate_edges(es,{('x','qkv'):[hidden],('x','f'):[hidden],('x','z'):[hidden],('x','beta'):[hidden],
        ('qkv','conv'):[tensor('projected QKV','B','T',3*width)],('conv','norm'):[tensor('Q','B','T',h,hd),tensor('K','B','T',h,hd),tensor('V','B','T',h,hd)],
        ('norm','state'):[tensor('Q','B','T',h,hd),tensor('K','B','T',h,hd),tensor('V','B','T',h,hd)],('f','decay'):[heads],
        ('decay','state'):[tensor('g','B','T',h,hd)],('beta','state'):[tensor('beta','B','T',h)],('z','gate'):[heads],
        ('gate','mul'):[heads],('state','readout'):[heads],('readout','mul'):[heads],('mul','out'):[heads]})
    m={'id':'kda','title':'Kimi Delta Attention (KDA)','kind':'recurrent','count':f'{layers} layers','overview_level':3,
       'graph':graph(ns,es),'states':[conv_state('conv','conv',3*width,k,dtype='activation'),
           {'id':'recurrent','node':'state','kind':'recurrent','shape':['B',h,hd,hd],'dtype':'fp32_reference','capacity':'fixed','count':1,'logical':True}],
       'cost':{'kind':'kda','layers':layers,'hidden':d,'heads':h,'head_dim':hd,'kernel':k},
       'figure_detail':{'lines':['KDA decay is per key coordinate; β is per head.'], 'equations':[
           {'label':'Decay','formula':'S′ₜ = diag(exp(gₜ)) Sₜ₋₁'},
           {'label':'Correct + write','formula':'Sₜ = S′ₜ + βₜ kₜ(vₜ − S′ₜᵀ kₜ)ᵀ'},
           {'label':'Read','formula':'yₜ = Sₜᵀ qₜ'}]},
       'learning_detail':{'title':'Recurrent reference equation','equations':[
           {'label':'Normalize','formula':'q = q_raw / √(Σ q_raw² + 10⁻⁶) / √d; k = k_raw / √(Σ k_raw² + 10⁻⁶)'},
           {'label':'Decay','formula':'S′ₜ = diag(exp(gₜ)) Sₜ₋₁'},
           {'label':'Correct','formula':'δₜ = βₜ (vₜ − S′ₜᵀ kₜ)'},
           {'label':'Write','formula':'Sₜ = S′ₜ + kₜ δₜᵀ'},
           {'label':'Read','formula':'yₜ = Sₜᵀ qₜ'}],
           'lines':['FP32 state, inputs cast to FP32 for the reference recurrence; output cast to query dtype.',
           f'g = {lower:g} × sigmoid(exp(A_log) × (f + dt_bias)); A_log per head, dt_bias per key coordinate.',
           'Decode uses recurrence; longer sequences use chunked KDA with mathematically equivalent state updates.',
           'Per-head RMSNorm then multiply by sigmoid of the output bottleneck gate.']}}
    m['overview_level']=2
    m['abstraction']={'groups':[
        {'id':'qkvprep','members':['qkv','conv','norm'],'label':'Q/K/V + convolution','sub':f'Kernel {k} · L2 Q/K · scaled Q','lane':.16,'width':.30},
        {'id':'fdecay','members':['f','decay'],'label':'Vector forget gate','sub':f'D → {hd} → {width:,}','lane':.45,'width':.26,'role':'key'},
        {'id':'zgate','members':['z','gate'],'label':'Output gate','sub':f'D → {hd} → {width:,} · sigmoid','lane':.89,'width':.20},
        {'id':'readout','members':['readout','mul'],'label':'RMSNorm × sigmoid gate','lane':.40,'width':.60}]}
    if source is None:
        return m
    return attach(m,source,[p+'LinearAttention.forward',p+'ForgetGate.forward',p+'RMSNormGated.forward','recurrent_kimi_delta_attention','chunk_kimi_delta_attention','l2norm'],[
        (['qkv','conv','norm','beta','state','out'],'QKV causal convolution, normalized KDA, and output projection.',p+'LinearAttention.forward'),
        (['f','decay'],'Safe log decay is a vector, lower-bounded by the configured negative constant.',p+'ForgetGate.forward'),
        (['state'],'Decay each row of S before reading the old memory, write the delta and read with scaled Q.','recurrent_kimi_delta_attention'),
        (['z','gate','readout','mul'],'RMSNorm per head, learned gain and sigmoid gating.',p+'RMSNormGated.forward')])


def glm_mhc(c,source,layers):
    d,h,steps=c['hidden_size'],c['hc_mult'],c['hc_sinkhorn_iters'];size=(2+h)*h
    ns=[n('x','Hidden streams x',0,.50,.68,f'[B,T,{h},{fmt(d)}]',shape='text'),
        n('weights','Flatten + RMSNorm + linear',1,.50,.73,f'{fmt(h*d)} → {size}; split {h}/{h}/{h*h}'),
        n('pre','Pre gate',2,.17,.28,'σ(sₚ·wₚ+bₚ)+ε'),n('post','Post gate',2,.48,.27,'2σ(sₒ·wₒ+bₒ)'),
        n('comb','Residual matrix',2,.81,.31,f'Softmax + {steps} Sinkhorn steps','key'),
        n('collapse','Weighted stream sum',3,.17,.29,f'{h}D → D'),
        n('block','RMSNorm + core module',4,.17,.30,'Attention or FFN','key'),
        n('expand','Expand with post gate',5,.30,.49,f'D → {h} streams','key'),
        n('mix','Mix original streams',5,.80,.32,'combᵀ @ x','key'),
        n('sum','+',6,.50,shape='op'),n('out','Updated streams',7,.50,.65,f'[B,T,{h},{fmt(d)}]',shape='text')]
    es=[e('x','weights'),e('weights','pre',from_frac=.15),e('weights','post'),e('weights','comb',from_frac=.85),
        e('pre','collapse'),e('x','collapse',route='left',from_port='left',to_port='left'),e('collapse','block'),
        e('block','expand',to_frac=.25),e('post','expand',to_frac=.78),e('comb','mix'),e('x','mix',route='right',from_port='right',to_port='right'),
        e('expand','sum',to_port='left'),e('mix','sum',to_port='right'),e('sum','out')]
    streams=tensor('streams','B','T',h,d);hidden=tensor('hidden','B','T',d)
    annotate_edges(es,{('x','weights'):[streams],('x','collapse'):[streams],('x','mix'):[streams],
        ('weights','pre'):[tensor('pre logits','B','T',h)],('weights','post'):[tensor('post logits','B','T',h)],('weights','comb'):[tensor('comb logits','B','T',h,h)],
        ('pre','collapse'):[tensor('pre gates','B','T',h)],('collapse','block'):[hidden],('block','expand'):[hidden],
        ('post','expand'):[tensor('post gates','B','T',h)],('comb','mix'):[tensor('matrix','B','T',h,h)],('expand','sum'):[streams],('mix','sum'):[streams],('sum','out'):[streams]})
    m={'id':'mhc','title':'Manifold-constrained Hyper-Connections','kind':'other','count':f'{2*layers} independent wrappers','overview_level':3,'graph':graph(ns,es),
       'states':[],'cost':{'kind':'mhc','layers':2*layers,'hidden':d,'streams':h,'sinkhorn_steps':steps},
       'figure_detail':{'lines':[f'{h} streams → one D-wide core → {h} streams; residual mix is approximately doubly stochastic.',
           f'Final output uses unweighted mean over {h} streams.']},
       'learning_detail':{'title':'Exact mHC residual update','lines':[
           'Flatten streams, unweighted RMSNorm with norm_eps, project to pre N, post N, comb N² logits.',
           'Separate learned scalar and bias for each part: pre=σ(logits)+ε; post=2σ(logits).',
           'Comb: softmax over final axis + ε; normalize columns first; then N_iters−1 row/column pairs.',
           'Each normalization divides by sum + hc_eps (distinct from RMSNorm eps). Gates in FP32.',
           'Collapse: Σ_i pre_i x_i. Core operates on D features. y_i=post_i·core + Σ_j comb_ji·x_j.',
           'Two independent wrappers per decoder layer. Replicate token embedding at input and average streams at output.']}}
    m['short_title']='mHC'
    m['overview_level']=2
    m['abstraction']={'groups':[
        {'id':'core','members':['collapse','block'],'label':'Collapse + core','sub':f'{h}D → D · norm + attention/FFN','lane':.23,'width':.42,'role':'key'},
        {'id':'updated','members':['expand','mix','sum'],'label':'Expand + residual mix','sub':'post ⊙ core + combᵀ @ x','lane':.50,'width':.75,'role':'key'}]}
    if source is None:
        return m
    return attach(m,source,['Glm5NextTextHyperConnection.forward','Glm5NextTextDecoderLayer.forward','Glm5NextTextHyperHead.forward','Glm5NextTextModel.forward'],[
        (['weights','pre','post','comb','collapse'],'Project normalized streams; pre/post gates and Sinkhorn residual matrix.','Glm5NextTextHyperConnection.forward'),
        (['block','expand','mix','sum','out'],'Expand core output with post and add comb-transposed residual.','Glm5NextTextDecoderLayer.forward')])


def glm_indexer(c,source,layers):
    d,qr,h,hd,budget,g=(c[k] for k in ('hidden_size','q_lora_rank','index_n_heads','index_head_dim','index_topk','index_kpool'));tail=g-1
    ns=[n('qr','Normalized Q latent',0,.14,.24,f'[B,T,{qr}]',shape='text'),n('x','Normalized hidden x',0,.66,.54,f'[B,T,{fmt(d)}]',shape='text'),
        n('q','Index Q projection',1,.14,.25,f'{h} × {hd}'),n('k','Index K + LayerNorm',1,.40,.27,f'{hd} dims'),n('gate','Feature gate projection',1,.66,.25,f'{hd} dims'),
        n('w','Head weights',1,.90,.21,f'{h} · /√{h}'),
        n('pool','Group keys + gates',2,.52,.50,f'{g} valid tokens per group'),
        n('compress','Featurewise softmax pooling',3,.52,.58,'Softmax(gate + position bias) over tokens','key'),
        n('cache','Compressed index keys',4,.52,.47,f'ceil(S/{g}) × {hd}','key'),
        n('score','ReLU dot-product scores',5,.35,.65,f'q·k / √{hd}'),
        n('sum','Weighted head sum',6,.50,.68,'Σ_h wₕ ReLU(score)','key'),
        n('select',f'Top-{budget//g} complete groups',7,.50,.68,'Causal + packed sequence mask','key'),
        n('expand','Expand to original token IDs',8,.50,.80,f'≤ {budget:,} + {tail} unfinished tail'),
        n('out','Physical KV indices',9,.50,.65,f'[B,T,{budget+tail:,}] · int32 · −1 invalid',shape='text')]
    es=[e('qr','q'),e('x','k',from_frac=.15),e('x','gate'),e('x','w',from_frac=.90),e('k','pool',to_frac=.2),e('gate','pool',to_frac=.8),
        e('pool','compress'),e('compress','cache'),e('q','score',from_port='top',to_frac=.13),e('cache','score',to_frac=.80),e('score','sum'),
        e('w','sum',route='right',from_port='right',to_port='right'),e('sum','select'),e('select','expand'),e('expand','out')]
    annotate_edges(es,{('qr','q'):[tensor('Q latent','B','T',qr)],('x','k'):[tensor('hidden','B','T',d)],('x','gate'):[tensor('hidden','B','T',d)],('x','w'):[tensor('hidden','B','T',d)],
        ('q','score'):[tensor('index Q','B','T',h,hd)],('k','pool'):[tensor('index K','B','T',hd)],('gate','pool'):[tensor('gate','B','T',hd)],
        ('pool','compress'):[tensor('grouped key and gate','B','G',g,2*hd)],('compress','cache'):[tensor('pooled key','B','G',hd)],('cache','score'):[tensor('pooled key bank','B','G',hd)],
        ('score','sum'):[tensor('scores','B','T',h,'G')],('w','sum'):[tensor('head weights','B','T',h)],('sum','select'):[tensor('group scores','B','T','G')],
        ('select','expand'):[tensor('group IDs','B','T',budget//g)],('expand','out'):[dict(tensor('physical IDs','B','T',budget+tail),dtype='int32')]})
    m={'id':'indexer','title':'DSA · learned key-pool compression','kind':'index','count':f'{layers} layers','overview_level':3,'graph':graph(ns,es),
       'states':[{'id':'index_keys','node':'cache','kind':'index','count':1,'shape':['B','G',hd],'dtype':'activation','capacity':'growing','group_size':g,'group_rounding':'ceil','logical':True},
                 {'id':'tail','node':'pool','kind':'index','count':1,'shape':['B',g,2*hd],'dtype':'activation','capacity':'fixed','logical':True}],
       'cost':{'kind':'compressed_dsa_indexer','layers':layers,'hidden':d,'qrank':qr,'index_heads':h,'index_head_dim':hd,'group_size':g,'topk_groups':budget//g,'group_rounding':'ceil'},
       'figure_detail':{'lines':[f'Index compression {g}:1; main KV cache retains every original token latent.',
           f'Top {budget//g} full groups → {budget:,} original tokens, plus up to {tail} tail tokens.']},
       'learning_illustration':{'kind':'group_selection','tokens_per_group':g,'max_selected_groups':budget//g,'include_tail':True},
       'learning_detail':{'title':'Pool and select original token positions','lines':[
           'Pack valid tokens by cumulative counts into g-token groups; carry unfinished raw keys + gates padded with zeros.',
           'Append at rank counts−1 minus floor(past_count/g)×g; ignore zero increments (padding). Cache banks are updated from the previous complete-group index.',
           'Pool candidate groups including zero-padded slots; only complete groups can be selected. The raw new tail is retained.',
           'Each feature has its own gate: softmax(gates + learned within-group positional bias) along the token axis.',
           'Index Q comes from normalized MLA Q latent. No RoPE. Score = Σ_h (w_h/√H)·ReLU(q_h·k/√d).',
           '1-D packed mask uses the same cumulative counts as 2-D, not a list of lengths or boundaries.',
           'Right-align last T+1 counts. Δc = diff(counts); qcount = c[1:] with Δc=0 replaced by 0.',
           'Packed start = cummax(where(Δc>1, qcount−1, 0)); a jump starts a new sequence.',
           'first_group=floor(start/g); complete=floor(qcount/g). Mask groups outside [first_group, complete).',
           'Take torch.topk(min(budget/g, bank length)); −inf selections become −1. Expand g ranks per group; clamp to ≥−1 and pad to budget.',
           'Tail ranks = complete×g + [0,…,g−2], with ranks ≥ qcount set to −1. Append after budget.',
           'Convert ranks: searchsorted(full counts, rank, right=True)−1+counts[0,0]; cast int32. Padded queries select no tokens.',
           'Pinned indexer forward is no-grad. Main attention still reads original K/V latents.']}}
    m['overview_level']=2
    m['abstraction']={'groups':[
        {'id':'compress','members':['k','gate','pool','compress','cache'],'label':'Learned index key pooling','sub':f'K + gate + position bias · {g}:1','lane':.52,'width':.40,'role':'key'},
        {'id':'score','members':['score','sum'],'label':'Weighted ReLU index scores','sub':f'Σ_h wₕ ReLU(q·k/√{hd})','lane':.50,'width':.67,'role':'key'},
        {'id':'select','members':['select','expand'],'label':f'Causal Top-{budget//g} groups + expand','sub':f'{budget:,} tokens + up to {tail} tail','lane':.50,'width':.74,'role':'key'}],
        'bundles':[['x->k','x->gate']]}
    p='Glm5NextTextIndexer.forward'
    return attach(m,source,[p,'prepare_compression_groups','select_compression_indices','select_topk_indices'],[
        (['q','k','gate','w','pool','compress','cache','score','sum'],'Learned featurewise compression and head-weighted score.',p),
        (['select','expand','out'],'Select complete valid groups, expand ranks and append unfinished group, map to physical positions.','select_compression_indices')])


def glm_mla(c,source,layers):
    d,h,qr,kr,hd,vd,budget,g=(c[k] for k in ('hidden_size','num_attention_heads','q_lora_rank','kv_lora_rank','qk_nope_head_dim','v_head_dim','index_topk','index_kpool'))
    ns=[n('x','Normalized input x',0,.50,.70,f'[B,T,{fmt(d)}]',shape='text'),n('q','Q down projection',1,.23,.43,f'{fmt(d)} → {qr}'),
        n('kv','KV down projection',1,.76,.43,f'{fmt(d)} → {kr}'),n('qnorm','Q latent RMSNorm',2,.23,.43),n('cache','KV latent RMSNorm + cache',2,.76,.43,f'{kr} per token','key'),
        n('qexpand','Q up projection',3,.23,.43,f'{h} × {hd}'),n('expand','K/V up projection',3,.76,.43,f'{h} × ({hd}+{vd})'),
        n('ids','DSA physical IDs',4,.12,.25,f'≤ {budget+g-1:,}',shape='text'),
        n('attn','Selected-token attention',4,.64,.67,f'{h} heads · scale 1/√{hd} · NoPE','key'),
        n('out','Output projection',5,.64,.60,f'{fmt(h*vd)} → {fmt(d)}')]
    es=[e('x','q',from_frac=.2),e('x','kv',from_frac=.8),e('q','qnorm'),e('qnorm','qexpand'),e('kv','cache'),e('cache','expand'),e('qexpand','attn',to_frac=.15),e('expand','attn',to_frac=.85),e('ids','attn',from_port='right',to_port='left',kind='control'),e('attn','out')]
    annotate_edges(es,{('x','q'):[tensor('hidden','B','T',d)],('x','kv'):[tensor('hidden','B','T',d)],('q','qnorm'):[tensor('Q latent','B','T',qr)],('qnorm','qexpand'):[tensor('Q latent','B','T',qr)],('kv','cache'):[tensor('KV latent','B','T',kr)],('cache','expand'):[tensor('KV latent','B','S',kr)],('qexpand','attn'):[tensor('Q','B',h,'T',hd)],('expand','attn'):[tensor('K','B',h,'S',hd),tensor('V','B',h,'S',vd)],('ids','attn'):[dict(tensor('physical IDs','B','T',budget+g-1),dtype='int32')],('attn','out'):[tensor('AV','B','T',h*vd)]})
    module={'id':'mla','title':'NoPE MLA with compressed DSA','kind':'attention','count':f'{layers} layers','overview':False,'graph':graph(ns,es),
        'states':[{'id':'latent','node':'cache','kind':'kv','shape':['B','S',kr],'dtype':'activation','capacity':'growing','count':1,'logical':True}],
        'cost':{'kind':'mla','layers':layers,'hidden':d,'heads':h,'qrank':qr,'kvrank':kr,'nope':hd,'rope':0,'value_dim':vd,'topk':budget,'group_size':g,'topk_groups':budget//g},
        'figure_detail':{'lines':['Only KV latent is cached; selected IDs index original tokens.','No RoPE in Q or K.']},
        'learning_detail':{'title':'Compressed KV path','lines':['Q latent shared with indexer; Q up expands to attention heads.','KV latent is normalized and cached before per-head expansion.','The indexer compresses only its own index key bank. Main KV latent remains unpooled.']}}
    return attach(module,source,['Glm5NextTextAttention.forward','Glm5NextTextAttention.expand_kv','Glm5NextTextAttention.__init__'],[
        (['q','kv','qnorm','cache','qexpand','expand','ids','attn','out'],'NoPE query and compressed KV projections, selected-token attention and output.', 'Glm5NextTextAttention.forward')])


def glm_main(c,source,types,ffns):
    d,l,v,h=c['hidden_size'],c['num_hidden_layers'],c['vocab_size'],c['hc_mult']
    rec=types.count('linear_attention');full=l-rec
    labels=[('tokens','Token IDs [B,T]',None),('embed','Token embedding',f'D = {fmt(d)}'),('streams','Replicate embedding',f'{h} × D streams'),
        ('hc1','mHC collapse',f'{h}D → D'),('norm1','RMSNorm',None),('attention','Hybrid attention',f'{rec} KDA · {full} NoPE MLA + DSA'),
        ('hc2','mHC expand + residual mix',f'D → {h}D'),('hc3','mHC collapse',f'{h}D → D'),('norm2','RMSNorm',None),
        ('ffn','Clipped SwiGLU FFN',f'{ffns.count("dense")} dense · {ffns.count("sparse")} MoE'),('hc4','mHC expand + residual mix',f'D → {h}D'),
        ('mean','Mean over streams',f'{h}D → D'),('final','Final RMSNorm',None),('head','LM head',f'{fmt(d)} → {fmt(v)}'),('logits',f'Logits [B,T,{fmt(v)}]',None)]
    ns=[n(i,label,rank,.50,.73,sub,shape='text' if i in {'tokens','logits'} else 'box') for rank,(i,label,sub) in enumerate(labels)]
    refs={'hc1':(['mhc'],'other'),'hc3':(['mhc'],'other'),'attention':(['kda','indexer','mla'],'attention'),'ffn':(['moe','dense'],'expert')}
    for item in ns:
        if item['id'] in refs:
            m,k=refs[item['id']];item.update(refs=m,kind=k,role='strong')
    ids=[i[0] for i in labels];stream=tensor('streams','B','T',h,d);hidden=tensor('hidden','B','T',d)
    es=[]
    for a,b in zip(ids,ids[1:]):
        t=tensor('IDs','B','T') if a=='tokens' else tensor('logits','B','T',v) if a=='head' else stream if a in {'streams','hc2','hc4'} else hidden
        es.append(e(a,b,tensors=[t]))
    # The arrows carry the original streams via the residual mixing branch, whose output shape equals the expanded streams.
    es.extend([e('streams','hc2',route='right',from_port='right',to_port='right',tensors=[stream]),e('hc2','hc4',route='right',from_port='right',to_port='right',tensors=[stream])])
    return {'kind':'graph','hidden':d,'layers':l,'vocab':v,'context':c['max_position_embeddings'],'tied_embeddings':False,
       'execution':{'unit':'decoder layer','independent_parameter_layers':l,'executed_layers':l,'parameter_sharing':False,'layer_types':types,'ffn_types':ffns,'embedding_head_shared':False,'residual_streams':h},
       'graph':graph(ns,es,spine=ids,groups=[{'label':f'{l} independent layers','label_right':'11 × (3 KDA + 1 DSA) + 1 KDA','nodes':ids[3:11]}]),
       'abstraction':{'groups':[
           {'id':'attn_wrap','members':['hc1','norm1','attention','hc2'],'label':'Hybrid attention','sub':f'{rec} KDA · {full} NoPE MLA + DSA','wrapper':{'ref':'mhc','body':'attention','contract':f'{h}D → {h}D'},'width':.75},
           {'id':'ffn_wrap','members':['hc3','norm2','ffn','hc4'],'label':'Clipped SwiGLU FFN','sub':f'{ffns.count("dense")} dense · {ffns.count("sparse")} MoE','wrapper':{'ref':'mhc','body':'ffn','contract':f'{h}D → {h}D'},'width':.75}],
           'bundles':[['streams->hc1','streams->hc2'],['hc2->hc3','hc2->hc4']]},
       'evidence':[reference(source,'Glm5NextTextModel.forward'),reference(source,'Glm5NextTextDecoderLayer.forward')]}


def glm_next(c,source):
    d,l=c['hidden_size'],c['num_hidden_layers'];types=['indexed_attention' if x in {'deepseek_sparse_attention','full_attention'} else x for x in c['layer_types']];ffns=c['mlp_layer_types']
    rec=types.count('linear_attention');full=types.count('indexed_attention');dense=ffns.count('dense')
    if len(types)!=l or rec+full!=l or len(ffns)!=l or set(ffns)!={'dense','sparse'} or not c['mhc'] or c['qk_rope_head_dim'] or c['num_attention_heads']!=c['num_key_value_heads'] or c['index_topk']%c['index_kpool'] or not c['index_kpool_compress'] or not c['index_kpool_always_select_tail'] or any(t!='full' for i,t in enumerate(c['indexer_types']) if types[i]=='indexed_attention'):
        raise SpecError('Unreviewed GLM-5.3-Flash variant')
    from llm_architecture_diagrams.adapters.builders import dense_ffn
    kda=glm_kda(c,source,rec);hc=glm_mhc(c,source,l);index=glm_indexer(c,source,full);mla=glm_mla(c,source,full)
    m=routed_moe(d,l-dense,c['n_routed_experts'],c['num_experts_per_tok'],c['moe_intermediate_size'],c['n_shared_experts']*c['moe_intermediate_size'],'sigmoid_bias',scale=c['routed_scaling_factor'],normalizer_eps=1e-20)
    limit=c['swiglu_limit'];node(m,'act').update(label='Clipped SwiGLU',sub=f'SiLU(min(gate,{limit:g})) × clip(up,±{limit:g})')
    m['title']='Clipped SwiGLU MoE';m['overview']=False
    m['learning_detail']={'title':'Clipped expert activation','lines':[f'Clamp gate only above {limit:g}; clamp up to ±{limit:g}; then standard SiLU(gate) × up.',
        'Contiguous gate/up rows. Router bias only selects experts; normalized original sigmoid scores × routed scale; shared expert added directly.']}
    attach(m,source,['Glm5NextTextExperts._apply_gate','Glm5NextTextExperts.forward','Glm5NextTextTopkRouter.forward','Glm5NextTextMoE.forward'],[
        (['logits','scores','select','weights'],'Sigmoid scores, bias correction for selection and normalized original scores.','Glm5NextTextTopkRouter.forward'),
        (['up','act','down','merge'],'Clipped SwiGLU routed experts.','Glm5NextTextExperts._apply_gate'),(['shared','sum'],'Add shared expert.','Glm5NextTextMoE.forward')])
    ff=dense_ffn(d,c['intermediate_size'],dense);ff['title']='Dense clipped SwiGLU';ff['states']=[];ff['overview']=False
    node(ff,'silu').update(label=f'SiLU(clamp(gate, max={limit:g}))');node(ff,'up').update(sub=f'{d:,} → {c["intermediate_size"]:,} · clip ±{limit:g}')
    attach(ff,source,['Glm5NextTextMLP.forward'],[(['gate','up','silu','multiply','down'],'Clamp gate above limit and up symmetrically before SwiGLU.','Glm5NextTextMLP.forward')])
    main=glm_main(c,source,types,ffns)
    return main,[kda,hc,index,mla,m,ff]
