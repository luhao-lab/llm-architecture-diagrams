"""Compact graph views used in the workbench.

Groups contract connected FX nodes and keep all external dependencies.
Coordinates and presentation do not determine click targets or bindings.
"""
from copy import deepcopy

from llm_architecture_diagrams.core.semantic_graph import project_graph
from llm_architecture_diagrams.rendering.figure import FigureCanvas
from llm_architecture_diagrams.rendering.graph import Box, draw_graph, palette
from llm_architecture_diagrams.rendering.primitives import LINE, MUTED, TEAL

# Present connected runs as one block. The graph projection derives edges
# and rejects groups that would introduce dependencies between visible ports.
GROUPS = {
    'model': [
        ('stack', ['stack', 'getitem_2'], None, None),
        ('rope', ['rope', 'getitem', 'getitem_1'], 'RoPE factors', 'cos / sin'),
    ],
    'block': [
        ('attention', ['attention','getitem'], 'GQA', 'Attention update'),
    ],
    'gqa': [
        ('q_proj', ['q_proj','split_heads'], 'Q projection', None),
        ('k_proj', ['k_proj','split_heads_1'], 'K projection', None),
        ('v_proj', ['v_proj','split_heads_2'], 'V projection', None),
        ('append_cache', ['getitem_1','append_cache'], 'Append K cache', None),
        ('o_proj', ['getitem_2','merge_heads','o_proj'], 'Output projection', 'Merge heads → linear'),
    ],
    'swiglu': [
        ('gate_proj', ['gate_proj','silu'], 'Gate projection + SiLU', None),
    ],
    'core': [
        ('apply_mask', ['qk_scores','apply_mask'], 'Scaled QKᵀ + mask', None),
    ],
}

def render_study(original, route, title, component_name):
    raw = deepcopy(original)
    items = raw['nodes']
    aliases = {
        'attention':'GQA','core':'AttentionCore','q_norm':'Q RMSNorm','k_norm':'K RMSNorm',
        'add':'+','add_1':'+','getitem':'Rotated Q','weighted_values':'Weighted sum AV',
        'attention_probabilities':'Softmax','attention_mask':'Mask','repeat_kv':'Broadcast K', 'repeat_kv_1':'Broadcast V',
    }
    by_id = {node['id']: node for node in items}
    visible = by_id.keys()
    groups = [{'id': id, 'members': members, 'label': label or by_id[id]['label'],
               'sub': sub}
              for id, members, label, sub in GROUPS[route]]
    assert all(set(group['members']) <= visible for group in groups), (route, visible)
    for node in items:
        node['label'] = aliases.get(node['id'], node['label']) if route != 'model' else node['label']
        if route != 'model' or node['id'] not in {'input_ids', 'embedding', 'output_0_lm_head'}:
            node.pop('sub', None)
        node['role'] = 'normal'
        if node['id'] in ('attention','core','weighted_values','attention_probabilities','q_norm','k_norm','apply_rotary_pair'):
            node['kind'] = 'attention'
            node['role'] = 'strong' if node['id'] in ('attention','core') else 'key'
        if node['id'] in ('ffn','gate_proj','up_proj','mul','down_proj'):
            node['kind'],node['role'] = 'dense','key'
        if node['id'] in ('add','add_1'):
            node['shape'] = 'op'
    for edge in raw['edges']:
        # Detailed views keep their original wire hints. These layouts define
        # their own row positions, so the router starts from the projected edges.
        for hint in ('route','from_port','to_port','from_frac','to_frac','label'):
            edge.pop(hint,None)
    projected = project_graph(raw, {'groups':groups})
    nodes = {node['id']:node for node in projected['nodes']}
    if route == 'model':
        positions = {node: (.31, .40) for node in nodes}
        positions.update({
            'position_ids': (.60, .17), 'rope': (.60, .16),
            'attention_mask': (.76, .13), 'caches': (.91, .16),
        })
        # RoPE uses the embedding dtype and runs beside the token stream.
        ranks = {
            'input_ids': 0, 'position_ids': 0, 'embedding': 1,
            'rope': 2, 'attention_mask': 2, 'caches': 2,
            'stack': 3, 'final_norm': 4, 'lm_head': 5, 'output_0_lm_head': 6,
        }
        for node in nodes.values():
            node['rank'] = ranks[node['id']]
            if node['id'] in {'stack', 'rope'}:
                node.update(kind='attention', role='strong')
    elif route == 'gqa':
        positions = {
            'x':(.50,.62),'q_proj':(.20,.22),'q_norm':(.20,.23),'k_norm':(.47,.23),
            'k_proj':(.47,.22),'v_proj':(.80,.23),'apply_rotary_pair':(.34,.48),
            'cos':(.70,.12),'sin':(.85,.12),'past_key':(.70,.16),'past_value':(.90,.16),
            'getitem':(.17,.24),'append_cache':(.45,.24),'append_cache_1':(.84,.25),
            'attention_mask':(.635,.11),'core':(.56,.48),'o_proj':(.56,.45),
            'output_0_o_proj':(.56,.48),
        }
        rows = (('x',),('q_proj','k_proj','v_proj'),('q_norm','k_norm','cos','sin'),
                ('apply_rotary_pair','past_key','past_value'),
                ('getitem','append_cache','attention_mask','append_cache_1'),
                ('core',),('o_proj',),('output_0_o_proj',))
        for rank, row in enumerate(rows):
            for id in row:
                if id in nodes:
                    nodes[id]['rank'] = rank
    elif route == 'block':
        positions = {node:(.28,.39) for node in nodes}
        positions.update({'cos':(.53,.09),'sin':(.63,.09),'attention_mask':(.73,.09),
                          'past_key':(.835,.10),'past_value':(.945,.10)})
        main_order = ['x','attention_norm','attention','add','ffn_norm','ffn','add_1','output_0_add_1']
        for rank, id in zip((0,1,3,4,5,6,7,8),main_order):
            nodes[id]['rank'] = rank
        for id in ('cos','sin','attention_mask','past_key','past_value'):
            nodes[id]['rank'] = 2
    elif route == 'swiglu':
        positions = {node:(.5,.51) for node in nodes}
        positions.update({'gate_proj':(.29,.44),'up_proj':(.73,.34)})
    else:
        positions = {
            'repeat_kv':(.39,.22),'repeat_kv_1':(.77,.24),
            'q':(.12,.18),'k':(.39,.18),'v':(.77,.18),
            'attention_mask':(.58,.17),'apply_mask':(.27,.39),
            'attention_probabilities':(.27,.37),'weighted_values':(.66,.36),
            'output_0_weighted_values':(.66,.36),
            'output_1_attention_probabilities':(.25,.35),
        }
        nodes['attention_mask']['rank'] = 0
    for node in nodes.values():
        lane,width = positions.get(node['id'],(.50,.38))
        node.update(lane=lane,width=width)
    model_ports = {'rope': .2, 'attention_mask': .5, 'caches': .8}
    block_ports = dict(zip(('cos','sin','attention_mask','past_key','past_value'),(.18,.34,.50,.66,.82)))
    gqa_ports = {'getitem':.12,'append_cache':.36,'attention_mask':.62,'append_cache_1':.89}
    rotary_ports = {'q_proj':.16,'q_norm':.16,'k_proj':.42,'k_norm':.42,'cos':.70,'sin':.88}
    for edge in projected['edges']:
        origin,target = edge['from'],edge['to']
        assert nodes[origin]['rank'] < nodes[target]['rank'], (route,origin,target)
        if route == 'model' and target == 'stack' and origin in model_ports:
            edge.update(to_port='right', to_frac=model_ports[origin])
        if route == 'block' and target == 'attention' and origin in block_ports:
            edge.update(to_port='right',to_frac=block_ports[origin])
        if route == 'gqa' and target == 'core' and origin in gqa_ports:
            edge.update(to_frac=gqa_ports[origin])
        if route == 'gqa' and target == 'apply_rotary_pair' and origin in rotary_ports:
            edge.update(to_frac=rotary_ports[origin])
        if edge['kind']=='residual':
            edge.update(route='right',from_port='right',to_port='right')
    # Retain the two parallel Q/K lanes where the full RoPE call emits two outputs.
    ranks = max(node['rank'] for node in projected['nodes'])+1
    height = 95 + 55*ranks
    canvas = FigureCanvas(720,height,{})
    canvas.text(26,29,title,22,700,TEAL,'start')
    canvas.text(26,52,component_name,13,500,MUTED,'start')
    canvas.wire([(25,62),(695,62)],LINE,1,False)
    canvas.rect(22,73,676,height-85,'#F2F6F5','#A5B9B7',1,12)
    boxes = draw_graph(canvas,projected,Box(36,84,648,height-100),palette('attention'))
    return canvas.svg(), {name:(b.x,b.y,b.w,b.h) for name,b in boxes.items()}
