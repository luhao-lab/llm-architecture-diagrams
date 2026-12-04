"""Render published architecture overviews at their explicitly reviewed granularity.

These entries have module-level dataflows. Detailed operator and execution contracts
are admitted separately through the full-atlas builders.
"""
from __future__ import annotations

import json
from llm_architecture_diagrams.adapters.builders import n, e, graph, fmt, compact_schedule
from llm_architecture_diagrams.core.schema import validate_spec
from llm_architecture_diagrams.rendering.atlas import export_atlas_pdf, render_mechanism, save_view
from llm_architecture_diagrams.core.semantic_graph import architecture_ir
from llm_architecture_diagrams.rendering.review import review_overview


def chain(steps):
    nodes = []
    for rank, step in enumerate(steps):
        label, sub = step[:2]
        kind = step[2] if len(step) > 2 else 'other'
        node = n(f'n{rank}', label, rank, .5, .76, sub or None,
                 'key' if kind != 'other' else 'normal', 'text' if kind == 'text' else 'box')
        node['kind'] = kind
        nodes.append(node)
    return graph(nodes, [e(a['id'], b['id']) for a, b in zip(nodes, nodes[1:])],
                 spine=[node['id'] for node in nodes])


def module_graph_for(module):
    """Represent only the branches specified by the reviewed overview."""
    if module.get('graph'):
        return module['graph']
    if module.get('branches'):
        branches = module['branches']
        nodes = [n('x', 'Hidden states', 0, shape='text')]
        edges = []
        end_rank = max(len(branch) for branch in branches) + 1
        for i, branch in enumerate(branches):
            lane = (i + .5) / len(branches)
            prev = 'x'
            for j, (label, sub) in enumerate(branch):
                node_id = f'b{i}_{j}'
                nodes.append(n(node_id, label, j + 1, lane, .88/len(branches), sub or None))
                edges.append(e(prev, node_id, **({'from_frac':lane} if prev == 'x' else {})))
                prev = node_id
            edges.append(e(prev, 'merge', to_frac=lane))
        merge, sub = module['merge']
        nodes.append(n('merge', merge, end_rank, .5, .78, sub or None, 'key'))
        output, output_sub = module.get('output', ['Output projection', ''])
        nodes.append(n('out', output, end_rank+1, .5, .72, output_sub or None))
        edges.append(e('merge', 'out'))
        return graph(nodes, edges)
    return chain(module['steps'])


def heterogeneous_main(row, main):
    """Factor the exact heterogeneous schedule while drawing each mechanism once."""
    symbols = {'mamba':'M', 'moe':'E', 'attention':'*'}
    labels = {'M':('Mamba-2','recurrent'), 'E':('MoE','expert'), '*':('GQA','attention')}
    pattern = ''.join(symbols[block] for block in row['block_types'])
    if len(pattern) != row['layers']:
        raise ValueError(f"{row['id']}: incomplete block schedule")
    segments = compact_schedule(pattern)
    nodes=[n('tokens','Token IDs [B,T]',0,shape='text'),
           n('embedding','Token embedding',1,.5,.72,f"D = {fmt(row['hidden'])}")]
    stages=[]; records=[]; offset=0
    for index,(motif,repeats) in enumerate(segments):
        end=offset+len(motif)*repeats
        unit_runs=[]; cursor=0
        while cursor<len(motif):
            unit=next((value for value in ('M*E','ME') if motif.startswith(value,cursor)),motif[cursor])
            if unit_runs and unit_runs[-1][0]==unit:unit_runs[-1][1]+=1
            else:unit_runs.append([unit,1])
            cursor+=len(unit)
        display_repeats=repeats
        if len(unit_runs)==1:
            unit_runs[0][1]*=repeats;display_repeats=1
        stage=n(f'stage{index}',f'Blocks {offset+1}–{end}',index+2,.5,.86,shape='sequence')
        stage.update(pattern_repeat=display_repeats,pattern_rows=[{'repeat':count,'items':[
            {'label':labels[code][0],'kind':labels[code][1],'code':code} for code in unit]} for unit,count in unit_runs])
        nodes.append(stage);stages.append(stage);records.append({'label':f'{offset+1}–{end}','motif':motif,'repeat':repeats});offset=end
    remaining=list(range(len(stages)))
    for code,ref in [('M','mamba'),('*','gqa'),('E','moe')]:
        candidates=[i for i in remaining if code in records[i]['motif']] or [i for i,r in enumerate(records) if code in r['motif']]
        index=candidates[0] if ref=='moe' else candidates[-1]
        stages[index].setdefault('refs',[]).append(ref)
        if index in remaining:remaining.remove(index)
    rank=len(segments)+2
    nodes.extend([n('final','Final RMSNorm',rank,.5,.65),
                  n('head','LM head',rank+1,.5,.72,f"{fmt(row['hidden'])} → {fmt(row['vocab'])}"),
                  n('logits',f"Logits [B,T,{fmt(row['vocab'])}]",rank+2,shape='text')])
    spine=[node['id'] for node in nodes]
    main.update(kind='graph',layer_segments=records,execution={'unit':'block','independent_parameter_layers':len(pattern),'executed_layers':len(pattern),'motif':pattern,'parameter_sharing':False},
                graph=graph(nodes,[e(a,b) for a,b in zip(spine,spine[1:])],spine=spine,groups=[{'nodes':[stage['id'] for stage in stages],'label':f'{len(pattern)} independent blocks','label_right':'x + Op(RMSNorm(x))'}]))
    return main


def main_graph_for(row, modules):
    hidden, vocab, layers = row['hidden'], row['vocab'], row['layers']
    attention, ffn = row['attention'], row['ffn']
    attn_refs = [m['id'] for m in modules if m['id'] in row.get('attention_refs', [])]
    ffn_refs = [m['id'] for m in modules if m['id'] in row.get('ffn_refs', [])]
    main = {'hidden': hidden, 'vocab': vocab, 'layers': layers, 'context': row.get('context'),
            'tied_embeddings': row.get('tied_embeddings')}
    if row['block']=='heterogeneous':
        return heterogeneous_main(row,main)
    if row['block'] == 'pre' and vocab is not None:
        main.update(kind='decoder',
                    attention={'label': attention[0], 'sub': attention[1], 'kind':'attention', 'refs':attn_refs},
                    ffn={'label':ffn[0], 'sub':ffn[1], 'kind':'expert' if 'MoE' in ffn[0] else 'dense','refs':ffn_refs},
                    schedule=row['schedule'])
        if row.get('pattern'):
            main['layer_pattern'] = row['pattern']
        return main
    steps = [('tokens', 'Token IDs [B,T]', '', 'text', []),
             ('embedding', 'Token embedding', f'D = {fmt(hidden)}', 'other', [])]
    if row.get('embedding_norm'):
        steps.append(('embnorm', 'Embedding RMSNorm', '', 'other', []))
    block = row['block']
    if block == 'custom':
        steps.extend((f'block{i}', s[0], s[1], s[2], s[3] if len(s) > 3 else [])
                     for i,s in enumerate(row['blocks']))
    else:
        if block in {'hc','gated_hc'}:
            steps.append(('stream', 'Expand residual streams', row['stream_count'], 'other', []))
        steps.extend([('anorm', 'RMSNorm (pre)' if block in {'sandwich','gated'} else 'RMSNorm', '', 'other', []),
                      ('attention', attention[0], attention[1], 'attention', attn_refs)])
        if block in {'sandwich','gated'}:
            steps.append(('apost','RMSNorm (post)','','other',[]))
        if block=='scaled':steps.append(('ascale','Scale branch output','Residual multiplier','other',[]))
        steps.append(('sum1','Gated residual add' if block=='gated' else '+','','other',[]))
        steps.extend([('fnorm','RMSNorm (pre)' if block in {'sandwich','gated'} else 'RMSNorm','','other',[]),
                      ('ffn',ffn[0],ffn[1],'expert' if 'MoE' in ffn[0] else 'dense',ffn_refs)])
        if block in {'sandwich','gated'}:
            steps.append(('fpost','RMSNorm (post)','','other',[]))
        if block=='scaled':steps.append(('fscale','Scale branch output','Residual multiplier','other',[]))
        steps.append(('sum2','Gated residual add' if block=='gated' else '+','','other',[]))
        if row.get('layer_suffix'):
            steps.append(('suffix',row['layer_suffix'][0],row['layer_suffix'][1],'other',[]))
    steps.extend([('final',row.get('final_norm','Final RMSNorm'),'','other',[]),
                  ('head','LM head',f'{fmt(hidden)} → {fmt(vocab)}' if vocab else 'Vocabulary projection','other',[]),
                  ('logits',f'Logits [B,T,{fmt(vocab)}]' if vocab else 'Vocabulary logits','','text',[])])
    nodes=[]
    for rank,(id,label,sub,kind,refs) in enumerate(steps):
        node=n(id,label,rank,.5,.76,sub or None,'strong' if refs else 'normal',
               'text' if kind=='text' else 'op' if label=='+' else 'box')
        if kind not in {'text','other'}:node['kind']=kind
        if refs:node['refs']=refs
        nodes.append(node)
    edges=[e(a['id'],b['id']) for a,b in zip(nodes,nodes[1:])]
    if block!='custom':
        start='embnorm' if row.get('embedding_norm') else 'embedding'
        edges += [e(start,'sum1',residual=True,route='right',to_port='right'),e('sum1','sum2',residual=True,route='right',to_port='right')]
    spine=[nd['id'] for nd in nodes]
    grouping=[node['id'] for node in nodes if node['id'] not in {'tokens','embedding','embnorm','stream','final','head','logits'}]
    grouping=[id for id in grouping if next(node for node in nodes if node['id']==id)['label'] not in {'Expand residual streams','Collapse residual streams'}]
    # Insert documented auxiliary inputs in their own rank. The hidden-state
    # spine remains uninterrupted and the side path has separate semantics.
    for path in row.get('main_side_paths',[]):
        target=next(node for node in nodes if node['id']==path['target'])
        rank=target['rank']
        for node in nodes:
            if node['rank']>=rank:
                node['rank']+=1
        side=n(path['id'],path['label'],rank,.17,.28,path.get('sub'),shape='box')
        side['kind']='attention'
        nodes.append(side)
        grouping.append(side['id'])
        if path.get('source'):
            edges.append(e(path['source'],side['id'],from_port='top',from_frac=.07,to_port='bottom'))
        edges.append(e(side['id'],path['target'],from_port='top',to_port='bottom',to_frac=.07))
    label=row.get('block_label',f'{layers} layers')
    groups=[{'nodes':grouping,'label':label,'label_right':row['schedule'][1]}] if grouping else []
    main.update(kind='graph',graph=graph(nodes,edges,spine=spine,groups=groups))
    if row.get('execution'):
        main['execution']=row['execution']
    return main


def overview_spec(row):
    modules=[]
    for item in row['modules']:
        module={k:item[k] for k in ('id','title','kind')}
        module['graph']=module_graph_for(item)
        module['overview_level']=2
        module['overview']=item.get('overview',True)
        module['evidence']=item.get('evidence',row.get('module_evidence',[]))
        if item.get('count'):module['count']=item['count']
        if item.get('notes'):
            module['learning_detail']={'title':'Published mechanism overview','lines':item['notes']}
        modules.append(module)
    spec={'schema_version':1,'coverage':'overview','title':row['name'],'subtitle':row['architecture'],
          'parameter_summary':row['parameters'],'summary':f"{row['layers']} layers / blocks · D = {fmt(row['hidden'])}",
          'main':main_graph_for(row,modules),'modules':modules,'sources':row['sources'],
          'footnote':'Architecture overview · operator and execution contracts are pending'}
    return validate_spec(spec)


def publish_overview(spec, output):
    """Publish architecture and disclosed module diagrams with geometry checks."""
    output.mkdir(parents=True,exist_ok=True)
    manifest={'title':spec['title'],'views':{},'reviews':{},'coverage':'overview'}
    path=output/'architecture.svg'
    review=review_overview(spec,output/'reviews'/'architecture',path)
    manifest['views']['architecture']=[{'label':'Model dataflow','file':'architecture.svg'}]
    manifest['reviews']['architecture.svg']={'quality':review['quality_status'],'metrics':review['selected_metrics']}
    for module in spec['modules']:
        svg,geometry,_=render_mechanism(spec,module)
        file=f"mechanisms/{module['id']}.svg"
        result=save_view(svg,output/file,geometry)
        manifest['views'].setdefault('mechanisms',[]).append({'label':module['title'],'file':file})
        manifest['reviews'][file]=result
    (output/'canonical_ir.json').write_text(json.dumps(architecture_ir(spec),ensure_ascii=False,indent=2)+'\n')
    export_atlas_pdf(output,manifest,output/'learning_atlas.pdf')
    return manifest
