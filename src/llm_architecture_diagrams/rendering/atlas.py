"""Generate source-backed learning views from the architecture specification.

llm-diagrams render qwen4_35b_a3b --output output/learning_qwen4
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import html
import json
import math
from pathlib import Path
import re

from llm_architecture_diagrams.rendering.graph import Box, Canvas, SpecError, draw_graph, palette, validate_spec
from llm_architecture_diagrams.rendering.figure import FigureCanvas, compact_detail, compact_graph_height, details_height, draw_compact_detail, source_display_label
from llm_architecture_diagrams.core.semantic_graph import architecture_ir, module_graph
from llm_architecture_diagrams.execution.cost import PHASES, compare_models, phase_report, pretty_bytes
from llm_architecture_diagrams.rendering.primitives import (TEAL, INK, MUTED, WHITE, LINE, arrow, box_label,
                               draw_illustration, fit_text, mechanism_illustration, token_cells)


MARGIN=42
PHASE_LABELS={"train":"Training", "prefill":"Prefill", "decode":"Decode"}
CAPACITY_COLORS={"growing":"#496B9D","window":"#317C72","fixed":"#A47627"}


def title(c, spec, label, description=None):
    fit_text(c,MARGIN,49,label,c.width-2*MARGIN,30,700,TEAL,"start")
    fit_text(c,MARGIN,78,spec["title"]+("  ·  "+description if description else ""),c.width-2*MARGIN,15,500,MUTED,"start")
    c.wire([(MARGIN,95),(c.width-MARGIN,95)],LINE,1,False)


def footer(c,spec,extra=None):
    y=c.height-49
    c.wire([(MARGIN,y),(c.width-MARGIN,y)],LINE,1,False)
    fit_text(c,MARGIN,y+20,"Sources: " + " · ".join(source_display_label(s) for s in spec["sources"]),
             c.width-2*MARGIN,11,400,MUTED,"start")
    if extra:
        fit_text(c,MARGIN,y+37,extra,c.width-2*MARGIN,11,400,MUTED,"start")


def render_mechanism(spec,module):
    """A complete operator graph plus an optional typed conceptual illustration."""
    illustration=mechanism_illustration(module)
    graph=module_graph(module,3)
    detail=deepcopy(module.get('learning_detail',compact_detail(module,3)))
    # The larger mechanism visual supersedes the tiny overview inset.
    if illustration and illustration["kind"]=="group_selection":
        detail.pop("group_selection",None)
    depth=max(n['rank'] for n in graph['nodes'])+1
    gh=compact_graph_height(graph,60 if depth>=10 else 64)
    dh=details_height(detail)
    parallel=max(sum(n["rank"]==rank for n in graph["nodes"]) for rank in {n["rank"] for n in graph["nodes"]})
    left_w=max(675 if illustration else 820,220*parallel+100)
    right_w=580 if illustration else 0
    gap=40 if illustration else 0
    width=2*MARGIN+left_w+gap+right_w
    illustration_h=570 if illustration else 0
    body=max(gh+45+(0 if illustration else dh),illustration_h+dh+45 if illustration else 0)
    height=120+body+78
    geometry={}
    c=FigureCanvas(width,height,geometry)
    title(c,spec,module["title"],module.get("count", ""))
    c.panel="module:"+module["id"]
    x,y=MARGIN,120
    accent,tint,_=palette(module.get("kind"))
    c.text(x,y+16,"Module dataflow · disclosed operations" if spec.get("coverage")=="overview" else "Calculation graph · mathematical operations",18,700,accent,"start")
    c.rect(x,y+30,left_w,body-16,"#FAFCFC",LINE,1,9)
    spare=body-(gh+45+(0 if illustration else dh))
    graph_top=y+45+spare/2
    draw_graph(c,graph,Box(x+17,graph_top,left_w-34,gh),palette(module.get("kind")))
    if dh and not illustration:
        dy=graph_top+gh+5
        c.wire([(x+17,dy),(x+left_w-17,dy)],LINE,1,False)
        draw_compact_detail(c,detail,Box(x+20,dy+5,left_w-40,dh),palette(module.get("kind")))
    if illustration:
        # Panels are Q/A-oriented: graph at left and a compact worked example
        # at right. Only the left panel carries canonical execution edges.
        c.panel="illustration:"+module["id"]
        rx=x+left_w+gap
        right_h=illustration_h+dh+29
        ry=y+30+max(0,(body-16-right_h)/2)
        c.rect(rx,ry,right_w,right_h,WHITE,LINE,1,9)
        draw_illustration(c,Box(rx+20,ry+14,right_w-40,illustration_h),illustration)
        if dh:
            dy=ry+illustration_h+6
            c.wire([(rx+17,dy),(rx+right_w-17,dy)],LINE,1,False)
            draw_compact_detail(c,detail,Box(rx+20,dy+5,right_w-40,dh),palette(module.get("kind")))
    footer(c,spec,"Right-panel examples use schematic inputs or reduced shapes. Model dimensions are from the source specification." if illustration else "Disclosed module dependencies; operator-level validation pending." if spec.get("coverage")=="overview" else "Operator dependencies are from the model specification.")
    return c.svg(),geometry,illustration


def _state_total(report):
    if report["persistent_state_bytes_after"] is None:
        return "Known " + pretty_bytes(report["known_persistent_state_bytes_after"])
    return pretty_bytes(report["persistent_state_bytes_after"])


def _shape(shape):
    return " × ".join(f"{d:,}" for d in shape) if shape is not None else "—"


def _state_map(reports):
    keys={}
    for phase,report in reports.items():
        for mod in report["modules"]:
            for state in mod["states"]:
                row=keys.setdefault((mod["id"],state["id"]),{"title":mod["title"],"records":{}})
                row["records"][phase]=state
    return keys


def phase_summary(spec,reports):
    """Show logical dependencies and persistent state by phase, with exact shapes.

    No timing or parallel execution is guessed from an eager forward graph.
    """
    keys=_state_map(reports)
    width=1330; table_top=401; row=82
    table_height=78+len(keys)*row
    unknown=any(r["persistent_state_bytes_after"] is None for r in reports.values())
    height=table_top+table_height+110
    c=Canvas(width,height)
    scenario=reports["decode"]
    title(c,spec,"Execution phases",f"Batch {scenario['batch']} · prompt {scenario['past_tokens']:,} tokens · state activation {scenario['activation_bytes']} B/element")
    schedule=scenario["execution"]
    unit=schedule.get("unit","layer")
    depth=schedule.get("executed_layers")
    independent=schedule.get("independent_parameter_layers")
    desc=(f"{depth} executed {unit}s · {independent} independent parameter {unit}s" if depth is not None and independent is not None
          else "Execution depth is partially specified")
    c.text(MARGIN,122,desc,14,600,TEAL,"start")
    c.text(width-MARGIN,122,"Logical order · horizontal spacing is not duration",13,500,MUTED,"end")
    phase_x=MARGIN; gap=16; cell=(width-2*MARGIN-2*gap)/3
    for j,phase in enumerate(PHASES):
        report=reports[phase]; x=phase_x+j*(cell+gap); y=147
        c.rect(x,y,cell,235,"#F6F9F9",LINE,1.2,10)
        c.text(x+16,y+28,PHASE_LABELS[phase],21,700,TEAL,"start")
        c.text(x+cell-16,y+27,f"T={report['tokens']:,}",14,600,INK,"end")
        bw=(cell-46)/3; bh=46; yy=y+56
        input_labels={"train":"Training tokens","prefill":"Prompt tokens","decode":"Current token"}
        boxes=[Box(x+11+i*(bw+12),yy,bw,bh) for i in range(3)]
        output_label="Logits"
        for box,text_,sub,kind in zip(boxes,[input_labels[phase],"Decoder",output_label],
                                      [f"B×{report['tokens']:,}",str(depth)+" steps" if depth is not None else None,"LM head"],
                                      [None,"attention",None]):
            box_label(c,box,text_,sub,kind)
        for a,b in zip(boxes,boxes[1:]):arrow(c,a.port("right"),b.port("left"))
        sx=x+cell/2; state_box=Box(x+36,y+140,cell-72,53)
        if phase=="train":
            has_objective=bool(report.get("training"))
            box_label(c,state_box,"Loss → backward" if has_objective else "Potential backward dependencies",
                      "Objective specified in source" if has_objective else "Training objective unspecified",kind="other")
            c.wire([boxes[-1].port("bottom"),(boxes[-1].port("bottom")[0],state_box.y-8),(sx,state_box.y-8),(sx,state_box.y)],palette("other")[0],1.35)
        elif phase=="prefill":
            mode="State writes" if any(s["mode"] in {"write","read_update"} for m in report["modules"] for s in m["states"]) else "State initialization unspecified"
            box_label(c,state_box,mode,_state_total(report),kind="index")
            arrow(c,boxes[1].port("bottom"),(sx,state_box.y),palette("index")[0])
        else:
            before=pretty_bytes(report["known_persistent_state_bytes_before"])
            after=_state_total(report)
            box_label(c,state_box,"Prior state → updated state",f"{before} → {after}",kind="index")
            left=boxes[1].port("bottom",.27); right=boxes[1].port("bottom",.73)
            # Arrow direction shows read and write, only if a contract declares it.
            modes={s["mode"] for m in report["modules"] for s in m["states"]}
            if modes & {"read","read_update"}:
                arrow(c,(left[0],state_box.y),left,palette("index")[0])
                c.text(left[0]-5,state_box.y-9,"read",11,500,MUTED,"end")
            if modes & {"write","read_update"}:
                arrow(c,right,(right[0],state_box.y),palette("index")[0])
                c.text(right[0]+6,state_box.y-9,"write",11,500,MUTED,"start")
        c.text(x+cell/2,y+219,"Known persistent state: "+_state_total(report).replace("Known ", ""),13,500,MUTED)
    # Tabular state contracts preserve exact tensor dimensions instead of tiny labels.
    y=table_top
    c.text(MARGIN,y+22,"Persistent state contracts",20,700,TEAL,"start")
    c.text(width-MARGIN,y+22,"Shapes per layer · byte totals across participating layers",13,500,MUTED,"end")
    cols=[MARGIN+270,MARGIN+270+(width-2*MARGIN-270)/3,MARGIN+270+2*(width-2*MARGIN-270)/3]
    cw=(width-2*MARGIN-270)/3
    for j,phase in enumerate(PHASES):c.text(cols[j]+cw/2,y+58,PHASE_LABELS[phase],14,600,TEAL)
    y+=72
    if not keys:
        c.text(MARGIN,y+24,"No persistent state declaration is available for this model.",15,500,MUTED,"start")
    for (mid,sid),entry in keys.items():
        c.rect(MARGIN,y,width-2*MARGIN,row-4,WHITE,LINE,.8,5)
        r=next(iter(entry["records"].values()))
        fit_text(c,MARGIN+12,y+24,entry["title"],242,14,700,INK,"start")
        dtype=f"{r['dtype']} · {r['bytes_per_element']} B"
        fit_text(c,MARGIN+12,y+45,f"{r['label']} · {r['layers']} layers · {r['capacity']}",242,12,500,MUTED,"start")
        fit_text(c,MARGIN+12,y+63,dtype,242,11,400,MUTED,"start")
        for j,phase in enumerate(PHASES):
            state=entry["records"].get(phase); x=cols[j]+cw/2
            if not state or state["mode"]=="unknown":
                c.text(x,y+35,"Unknown",13,500,MUTED); continue
            if state["mode"]=="off":
                c.text(x,y+35,"Off",14,500,MUTED);continue
            c.text(x,y+20,state["mode"].replace("_"," / "),13,700,TEAL)
            fit_text(c,x,y+41,_shape(state["shape_after"]),cw-14,14,500)
            amount=state["bytes_after"]
            banks=f" · {state['tensor_count']} tensors" if state["tensor_count"]>1 else ""
            fit_text(c,x,y+62,("Logical " if state["logical_upper_bound"] else "")+pretty_bytes(amount)+banks,cw-14,12,500,MUTED)
        y+=row
    notice=("Partial coverage: additional buffers or accesses are unknown. " if unknown else "")+"Logical state bytes exclude allocator overhead, saved activations, gradients and communication."
    footer(c,spec,notice)
    return c.svg()


def phase_operation(module, phase):
    """Describe the actual logical work of a known mechanism; unknowns stay explicit."""
    kind=module.get("compute",{}).get("kind")
    if kind=="gdn":
        mode=module['compute'].get('execution_variant')
        if phase=='decode':return ("Recurrent delta update", "Decay → correct → read one token")
        return ("Chunked delta rule" if mode=='chunked' else "Sequence delta rule", "Sequence-equivalent state updates")
    if kind=="grouped_index_attention":
        return ("Score index groups → gather KV", "Complete new group when tail fills") if phase=="decode" else ("Build index groups + token K/V", "Per-query causal group selection")
    if kind=="ngram_embedding":
        return ("Hash context → gated lexical update", "Use retained token IDs and conv history") if phase=="decode" else ("Hash n-grams → gated convolution", "Process prompt with causal boundaries")
    if kind in {"gqa","indexed_attention","mla"}:
        return ("Attention over accessible K/V", "Use current token and declared history") if phase=="decode" else ("Causal attention over prompt", "Build declared K/V representation")
    if kind=="mamba":
        return ("Selective state update", "Current token and prior state") if phase=="decode" else ("Selective sequence scan", "Initialize and update state")
    return module["title"], "Source-declared state interfaces"


def render_phase_detail(spec, report):
    """Show phase-specific dataflow and actual state ports, avoiding repeated architecture panels."""
    phase=report["phase"]; width=1250
    if phase=="train":
        training=report.get('training') or {}; has_aux=bool(training.get('auxiliary'))
        router_aux=has_aux and 'router' in training['auxiliary'].lower()
        shift=92 if has_aux else 0
        height=725+shift; c=Canvas(width,height)
        title(c,spec,"Training dataflow",f"B={report['batch']} · T={report['tokens']:,} · cache-off reference scenario")
        x=MARGIN; gap=24; w=(width-2*MARGIN-3*gap)/4
        row=[Box(x+i*(w+gap),135,w,68) for i in range(4)]
        for b,label,sub,kind in zip(row,["Token IDs","Decoder forward","LM head","Next-token loss" if report.get('training') else "Objective unknown"],
                [f"[B,{report['tokens']}]","All executed layers",f"D → {spec['main']['vocab']:,}","Shifted labels" if report.get('training') else "Objective unspecified"],
                [None,"attention",None,"other"]):box_label(c,b,label,sub,kind)
        for a,b in zip(row,row[1:]):arrow(c,a.port('right'),b.port('left'))
        if report.get("training"):
            c.text(row[-1].port('top')[0],112,"Labels [B,T]",12,500,MUTED)
            arrow(c,(row[-1].port('top')[0],116),row[-1].port('top'))
            loss_input=row[-1]
            if has_aux:
                aux=Box(row[1].x,245,w,62)
                box_label(c,aux,"Router load-balancing loss" if router_aux else "Auxiliary loss","When output_router_logits is enabled" if router_aux else "Source-declared condition",kind="expert")
                arrow(c,row[1].port('bottom'),aux.port('top'),palette('expert')[0])
                c.text(row[1].port('bottom')[0]+8,226,"router logits" if router_aux else "auxiliary outputs",11,500,MUTED,"start")
                total=Box(row[-1].x,245,w,62)
                coef=training.get('auxiliary_coefficient')
                box_label(c,total,"Total loss",f"CE + {coef:g} × aux" if isinstance(coef,(int,float)) else "CE + weighted auxiliary",kind="other")
                arrow(c,row[-1].port('bottom'),total.port('top'),palette('other')[0])
                arrow(c,aux.port('right'),total.port('left'),palette('expert')[0])
                loss_input=total
            loss=Box(row[-1].x,245+shift,w,62);box_label(c,loss,"Backward","Differentiable adjoints",kind="other")
            arrow(c,loss_input.port('bottom'),loss.port('top'),palette('other')[0])
            grad=Box(x,245+shift,w*2+gap,62);box_label(c,grad,"Parameter gradients","Embedding, decoder and LM head",kind="other")
            arrow(c,loss.port('left'),grad.port('right'),palette('other')[0])
        c.wire([(MARGIN,333+shift),(width-MARGIN,333+shift)],LINE,1,False)
        c.text(MARGIN,363+shift,"What changes in training",19,700,TEAL,"start")
        notes=[]
        if router_aux:
            notes.append(("MoE routing gradients","Top-K IDs select experts; selected probability weights and expert operations carry gradients.","expert"))
        kinds={m.get('compute',{}).get('kind') for m in report['modules']}
        if 'gdn' in kinds:
            chunked=any(m.get('compute',{}).get('execution_variant')=='chunked' for m in report['modules'])
            notes.append(("Sequence computation",("Chunked GDN" if chunked else "GDN sequence evaluation")+" implements the recurrent-equivalent update across T tokens.","recurrent"))
        if 'grouped_index_attention' in kinds:notes.append(("Discrete selection","Selected group IDs are control edges; indexer training objective requires additional evidence.","index"))
        notes.append(("Activation and gradient memory","Persistent decode caches are off in this scenario; saved activations and backward workspace are separate.","other"))
        for i,(label,sub,kind) in enumerate(notes[:4]):
            cell=Box(MARGIN+(i%2)*((width-2*MARGIN)/2+4),389+shift+(i//2)*112,(width-2*MARGIN)/2-12,96)
            accent,tint,_=palette(kind);c.rect(cell.x,cell.y,cell.w,cell.h,tint,accent,1,8)
            fit_text(c,cell.x+12,cell.y+27,label,cell.w-24,16,700,accent,'start')
            import textwrap
            for j,line in enumerate(textwrap.wrap(sub,width=max(35,int((cell.w-24)/7.6)))[:3]):
                fit_text(c,cell.x+12,cell.y+48+j*16,line,cell.w-24,12,400,INK,'start')
        footer(c,spec,"Backward dependencies are logical; saved activations, optimizer state, MTP and measured memory require separate evidence." if report.get('training') else "The published training objective is unknown.")
        return c.svg()

    active=[m for m in report['modules'] if any(s['mode'] in {'read','write','read_update'} for s in m['states'])]
    row_heights=[max(210,88+78*len(m['states'])) for m in active]
    height=210+sum(row_heights)+20*max(0,len(active)-1)+83
    c=Canvas(width,max(height,395))
    desc=f"B={report['batch']} · "+(f"current T=1 · past S={report['past_tokens']:,}" if phase=='decode' else f"prompt T={report['tokens']:,} · initial state empty")
    title(c,spec,PHASE_LABELS[phase]+" state dataflow",desc)
    c.text(MARGIN,126,"Stateful mechanisms, once per applicable layer",18,700,TEAL,'start')
    c.text(width-MARGIN,126,"Shapes per layer · totals across all participating layers",12,500,MUTED,'end')
    y=150
    if not active:
        c.text(MARGIN,y+45,"No read/write state contracts have been established for this phase.",15,500,MUTED,'start')
    def state_bank(box,state,when):
        accent,tint,_=palette('index');c.rect(box.x,box.y,box.w,box.h,tint,accent,1.2,6)
        mid=box.x+box.w/2
        fit_text(c,mid,box.y+20,state['label'],box.w-14,15,600,INK)
        fit_text(c,mid,box.y+39,_shape(state['shape_'+when]),box.w-14,13,500,MUTED)
        banks=f" · {state['tensor_count']} tensors" if state['tensor_count']>1 else ""
        fit_text(c,mid,box.y+57,f"{state['bytes_per_element']} B/element · {pretty_bytes(state['bytes_'+when])}{banks}",box.w-14,11,400,MUTED)
    for mod,h in zip(active,row_heights):
        card=Box(MARGIN,y,width-2*MARGIN,h)
        c.rect(card.x,card.y,card.w,card.h,"#F8FAFA",LINE,1.1,9)
        label,sub=phase_operation(mod,phase)
        c.text(card.x+15,y+26,mod['title'],17,700,TEAL,'start')
        c.text(card.x+card.w-15,y+26,mod['state_coverage']['status']+" scope",12,500,MUTED,'end')
        left=card.x+15; bank_w=365; right=card.x+card.w-bank_w-15; center=card.x+card.w/2
        c.text(left+bank_w/2,y+52,"Prior state" if phase=='decode' else "Initialization",13,600,MUTED)
        c.text(right+bank_w/2,y+52,"Updated state",13,600,MUTED)
        op=Box(center-152,y+68,304,h-104)
        box_label(c,op,label,sub,kind='attention')
        lexical=mod.get('compute',{}).get('kind')=='ngram_embedding'
        input_label='Token IDs + residual streams' if lexical else ('Current hidden state' if phase=='decode' else 'Prompt hidden states')
        c.text(center,y+50,input_label,12,600,INK)
        arrow(c,(center,y+55),op.port('top'))
        arrow(c,op.port('bottom'),(center,y+h-17))
        c.text(center,y+h-5,"Updated residual streams" if lexical else "Output hidden state",11,500,MUTED)
        for j,state in enumerate(mod['states']):
            yy=y+67+j*77
            bank=Box(right,yy,bank_w,67);prior=Box(left,yy,bank_w,67)
            mode=state['mode']; accent=palette('index')[0]
            if phase=='decode' and mode in {'read','read_update'}:
                state_bank(prior,state,'before')
                arrow(c,prior.port('right'),(op.x,prior.y+prior.h/2),accent)
            elif j==0:
                box_label(c,prior,"No prior persistent buffer","Initialize from prompt or zero state")
            if mode in {'write','read_update'}:
                state_bank(bank,state,'after')
                arrow(c,(op.x+op.w,bank.y+bank.h/2),bank.port('left'),accent)
            elif mode=='unknown':box_label(c,bank,state['id'],"Unknown access")
        y+=h+20
    footer(c,spec,"Logical state access and shape estimates. Cache allocation, communication, kernel scheduling and latency require runtime evidence.")
    return c.svg()


def state_series(spec,context,batch,activation_bytes):
    limit=spec["main"].get("context") or max(context+1,32768)
    if context+1>limit:
        raise SpecError("Requested scenario exceeds the model context")
    points=sorted({s for s in [128,512,2048,8192,32768,131072,524288,context+1,limit] if 2<=s<=limit})
    rows=[]
    for length in points:
        report=phase_report(spec,"decode",length-1,batch,activation_bytes)
        totals=defaultdict(int)
        for mod in report["modules"]:
            for state in mod["states"]:
                if state["bytes_after"] is not None:
                    totals[state["capacity"]]+=state["bytes_after"]
        rows.append({"context":length,"capacity_bytes":dict(totals),"known_bytes":report["known_persistent_state_bytes_after"],
                     "complete":report["persistent_state_bytes_after"] is not None})
    return rows


def comparison_report(spec,reports,reference=None):
    decode=reports["decode"]
    result={"scenario":{"batch":decode["batch"],"prompt_tokens":decode["past_tokens"],"activation_bytes":decode["activation_bytes"]},
            "state_series":state_series(spec,decode["past_tokens"],decode["batch"],decode["activation_bytes"]),
            "coverage":decode["coverage"],"scope":"Logical declared state; forward FLOPs are modeled portions only.",
            "compute":[{"phase":phase,"tokens":r["tokens"],"known_forward_flops":r["known_forward_flops"],
                        "flops_per_current_token":r["known_forward_flops"]/(r["batch"]*r["tokens"]),
                        "modeled_modules":r["coverage"]["forward_cost"]["modeled_modules"]}
                       for phase,r in reports.items()]}
    by_phase={p:{m['id']:m for m in r['modules']} for p,r in reports.items()}
    rows=[]
    for module in spec['modules']:
        mid=module['id']; cost=module.get('cost',{}); state=by_phase['decode'][mid]
        known_state=sum(s['bytes_after'] or 0 for s in state['states'])
        per_token={}
        for phase in PHASES:
            compute=by_phase[phase][mid]['compute']
            per_token[phase]=(compute['known_forward_flops']/(reports[phase]['batch']*reports[phase]['tokens'])
                              if compute.get('known') else None)
        rows.append({'id':mid,'title':module['title'],'modeled_flops_per_token':per_token,
                     'state_bytes':known_state,'state_status':state['state_coverage']['status'],
                     'interpretation':cost_interpretation(cost,state)})
    rows.append({'id':'lm_head','title':'LM head','modeled_flops_per_token':{p:r['lm_head_flops']/(r['batch']*r['tokens']) if r['lm_head_flops'] is not None else None for p,r in reports.items()},
                 'state_bytes':0,'state_status':'stateless','interpretation':'Vocabulary projection; serving may compute selected logits only.'})
    result['module_rows']=rows
    if reference:
        ref=phase_report(reference,"decode",decode["past_tokens"],decode["batch"],decode["activation_bytes"])
        result["structure"]=compare_models(spec,reference)
        result["reference_sources"]=deepcopy(reference["sources"])
        old={m["id"]:m for m in reference["modules"]}
        result["module_titles"]={m["id"]:m["title"] for m in reference["modules"]+spec["modules"]}
        for m in spec["modules"]:
            if m["id"] not in old:continue
            a=mechanism_illustration(m);b=mechanism_illustration(old[m["id"]])
            # These descriptors expose the dimensions of source-backed custom
            # modules even when their arithmetic is not completely modeled.
            if a and b:
                dims=lambda d:{k:v for k,v in d.items() if type(v) is int and k!="layers"}
                if dims(a)!=dims(b) and result["structure"]["modules"][m["id"]]=="same_topology":
                    result["structure"]["modules"][m["id"]]="resized"
        result["models"]=[{"name":s["title"],"declared_state_bytes":r["known_persistent_state_bytes_after"],
                           "state_complete":r["persistent_state_bytes_after"] is not None,
                           "modeled_forward_flops":r["known_forward_flops"],"modeled_modules":r["coverage"]["forward_cost"]["modeled_modules"]}
                          for s,r in [(reference,ref),(spec,decode)]]
        result['dimension_changes']=[]
        for m in spec['modules']:
            previous=old.get(m['id'])
            if previous is None:continue
            a=dimension_facts(previous);b=dimension_facts(m)
            result['dimension_changes'].append({'id':m['id'],'title':m['title'],'changes':[
                {'label':name,'before':a[name],'after':value} for name,value in b.items() if name in a and a[name]!=value]})
    return result


def cost_interpretation(cost, record):
    kind=cost.get('kind')
    if kind=='grouped_index_attention':
        g=cost['group_size']; k=cost['topk_groups']
        return f"Score S/{g} index groups; attend ≤{g*k:,}+{g-1} tokens. Original KV still grows with S."
    if kind=='ngram_embedding':
        table=cost['table_rows_approx']*cost['head_dim']/1e9
        return f"≈{table:.2f}B table weights; each token looks up {cost['embedding_dim']:,} features."
    if kind=='residual_streams':
        return f"{cost['streams']}D residual width; gate projections and D-width core. Activation/communication depend on implementation."
    if kind=='gdn':return 'Fixed FP32 reference state and convolution history; recurrence-equivalent work per token.'
    if kind=='moe':return f"{cost['topk']} of {cost['experts']} routed experts plus shared branch; dispatch traffic depends on placement."
    if kind in {'gqa','indexed_attention','mla'}:return 'Attention pair count and declared K/V representation determine logical work and state.'
    if record['state_coverage']['status']=='stateless':return 'No declared persistent sequence state.'
    return 'Use declared shapes and modeled operations; implementation costs require evidence.'


def dimension_facts(module):
    """Comparable scalar mechanism facts, independent of the drawing's node IDs."""
    values={**(mechanism_illustration(module) or {}),**module.get('cost',{})}
    fields={'hidden':'D','heads':'Q heads','query_heads':'Q heads','kv_heads':'KV heads','head_dim':'head dim',
            'key_heads':'Q/K heads','value_heads':'V heads','key_dim':'key dim','value_dim':'value dim',
            'experts':'experts','topk':'top-k','width':'expert width','shared_width':'shared width',
            'streams':'streams','bottleneck':'HC rank','index_heads':'index Q heads','index_head_dim':'index dim',
            'group_size':'group size','topk_groups':'selected groups','table_rows_approx':'table rows (approx.)',
            'embedding_dim':'lookup features','layers':'instances'}
    return {label:values[key] for key,label in fields.items() if type(values.get(key)) is int}


def _series_chart(c,box,rows):
    max_bytes=max((v for row in rows for v in row["capacity_bytes"].values()),default=0)
    if max_bytes<=0:
        c.text(box.x+box.w/2,box.y+box.h/2,"No state capacity estimate is available.",15,500,MUTED);return
    x0,y0,w,h=box.x+76,box.y+24,box.w-96,box.h-70
    positives=[v for row in rows for v in row["capacity_bytes"].values() if v>0]
    low,high=math.log2(rows[0]["context"]),math.log2(rows[-1]["context"])
    if high==low: high=low+1
    low_y=math.floor(math.log2(min(positives)))
    high_y=math.ceil(math.log2(max_bytes))
    if high_y==low_y: high_y+=1
    px=lambda v:x0+w*(math.log2(v)-low)/(high-low)
    py=lambda v:y0+h*(1-(math.log2(v)-low_y)/(high_y-low_y))
    c.text(x0,y0-12,"Logical bytes (log₂ scale)",12,500,MUTED,"start")
    step=max(1,math.ceil((high_y-low_y)/5))
    for power in range(low_y,high_y+1,step):
        value=2**power; y=py(value)
        c.wire([(x0,y),(x0+w,y)],"#DDE5E5",.8,False)
        c.text(x0-8,y+4,pretty_bytes(value),11,400,MUTED,"end")
    c.wire([(x0,y0),(x0,y0+h),(x0+w,y0+h)],MUTED,1,False)
    # Keep both endpoints and avoid crowding labels for nearby context sizes.
    labeled=[rows[0]]
    for row in rows[1:-1]:
        if px(row["context"])-px(labeled[-1]["context"])>=64 and px(rows[-1]["context"])-px(row["context"])>=64:
            labeled.append(row)
    if len(rows)>1:labeled.append(rows[-1])
    for row in labeled:
        c.text(px(row["context"]),y0+h+18,f"{row['context']:,}",10,400,MUTED)
    c.text(x0+w/2,y0+h+37,"Context after decode (log₂ scale)",13,600,MUTED)
    for name,color in CAPACITY_COLORS.items():
        if not any(row["capacity_bytes"].get(name,0) for row in rows): continue
        ps=[(px(row["context"]),py(row["capacity_bytes"][name])) for row in rows if row["capacity_bytes"].get(name,0)>0]
        c.wire(ps,color,2.3,False)
        for x,y in ps:c.circle(x,y,3.4,WHITE,color,1.8)


def render_comparison(spec,report):
    rows=report["state_series"]; scenario=report["scenario"]
    structure=report.get("structure")
    import textwrap
    cost_rows=report["module_rows"]
    comparison_rows=report.get("dimension_changes",[])
    table_end=625+60*len(cost_rows)
    comparison_h=max(370,70*len(comparison_rows)+85) if structure else 0
    width=1380; height=table_end+95+comparison_h
    c=Canvas(width,height)
    title(c,spec,"Cost and state comparison",f"Decode · B={scenario['batch']} · prompt={scenario['prompt_tokens']:,} · {scenario['activation_bytes']} B/element for activation-typed state")
    c.text(MARGIN,129,"State growth with sequence length",20,700,TEAL,"start")
    c.text(width-MARGIN,129,"Known declared buffers",13,500,MUTED,"end")
    chart=Box(MARGIN,157,width-480,356)
    _series_chart(c,chart,rows)
    right=Box(width-MARGIN-361,162,361,356)
    c.rect(right.x,right.y,right.w,right.h,"#F7F9F9",LINE,1,8)
    c.text(right.x+14,right.y+32,"Current context",16,700,TEAL,"start")
    now=next(row for row in rows if row["context"]==scenario["prompt_tokens"]+1)
    c.text(right.x+14,right.y+58,f"S = {now['context']:,}",14,500,INK,"start")
    y=right.y+90
    for name,color in CAPACITY_COLORS.items():
        c.circle(right.x+21,y-5,5,color,color,0)
        c.text(right.x+34,y,name.capitalize(),14,600,MUTED,"start")
        value=now["capacity_bytes"].get(name)
        c.text(right.x+right.w-14,y,pretty_bytes(value) if value is not None else "Not declared",14,600,INK,"end")
        y+=40
    c.wire([(right.x+14,y-10),(right.x+right.w-14,y-10)],LINE,1,False)
    c.text(right.x+14,y+13,"Known total",15,700,TEAL,"start")
    c.text(right.x+right.w-14,y+13,pretty_bytes(now["known_bytes"]),15,700,INK,"end")
    c.text(right.x+14,y+42,"Declared coverage" if now["complete"] else "Partial coverage",13,600,MUTED,"start")
    c.text(right.x+14,y+68,"Excludes allocator and undeclared buffers.",11,400,MUTED,"start")
    c.text(MARGIN,555,"Modeled work per token and architectural cost drivers",19,700,TEAL,"start")
    c.text(width-MARGIN,555,"Logical forward arithmetic · GFLOPs",13,500,MUTED,"end")
    columns=[MARGIN+10,MARGIN+245,MARGIN+365,MARGIN+480,MARGIN+645]
    for x,label in zip(columns,["Mechanism","Train/prefill","Decode","Known state","Why it costs this much"]):
        c.text(x,591,label,13,600,TEAL,"start")
    y=610
    for row in cost_rows:
        c.rect(MARGIN,y,width-2*MARGIN,56,"#F7F9F9",LINE,.8,5)
        fit_text(c,columns[0],y+22,row['title'],225,14,600,INK,"start")
        for x,phase in zip(columns[1:3],('prefill','decode')):
            value=row['modeled_flops_per_token'][phase]
            c.text(x,y+32,f"{value/1e9:.3f}" if value is not None else "Unknown",14,600,INK,"start")
        state=row['state_status'];amount=row['state_bytes']
        c.text(columns[3],y+22,pretty_bytes(amount) if state!='unknown' else "Unknown",13,600,INK,"start")
        c.text(columns[3],y+41,state,11,400,MUTED,"start")
        for j,line in enumerate(textwrap.wrap(row['interpretation'],width=86)[:3]):
            fit_text(c,columns[4],y+19+j*14,line,width-MARGIN-columns[4]-8,12,400,INK,'start')
        y+=60
    c.text(MARGIN,y+20,"Forward subsets exclude normalization/activation details, selection overhead, backward and communication.",12,500,MUTED,'start')
    if structure:
        y+=43
        c.wire([(MARGIN,y),(width-MARGIN,y)],LINE,1,False);y+=30
        c.text(MARGIN,y,"Model-to-model comparison",19,700,TEAL,'start')
        c.text(width-MARGIN,y,"Matched decode scenario · explicit configuration differences",13,500,MUTED,'end')
        left=MARGIN;right_x=width*.57;y+=32
        c.text(left,y,"Source-backed dimensions (reference → current)",15,700,TEAL,'start')
        c.text(right_x,y,"Known declared state",15,700,TEAL,'start')
        max_state=max([m['declared_state_bytes'] for m in report['models']]+[1]);bar_w=width-MARGIN-right_x
        for i,m in enumerate(report['models']):
            yy=y+34+i*58
            fit_text(c,right_x,yy,m['name'],bar_w-155,13,600,INK,'start')
            value=m['declared_state_bytes'];c.text(width-MARGIN,yy,pretty_bytes(value)+('' if m['state_complete'] else ' · partial'),12,600,MUTED,'end')
            c.rect(right_x,yy+8,bar_w*value/max_state,14,"#98BAB6",TEAL,1,3)
        for i,entry in enumerate(comparison_rows):
            yy=y+32+i*70
            fit_text(c,left,yy,entry['title'],right_x-left-15,14,600,INK,'start')
            changes=' · '.join(f"{v['label']} {v['before']:,} → {v['after']:,}" for v in entry['changes']) or 'No scalar change in compared fields.'
            for j,line in enumerate(textwrap.wrap(changes,width=105)[:3]):
                fit_text(c,left,yy+20+j*15,line,right_x-left-18,12,400,MUTED,'start')
        c.text(right_x,y+166,"Modeled arithmetic per decode token",15,700,TEAL,'start')
        max_flops=max([m['modeled_forward_flops'] for m in report['models']]+[1])
        for i,m in enumerate(report['models']):
            yy=y+194+i*47
            fit_text(c,right_x,yy,m['name'],bar_w-150,13,500,INK,'start')
            value=m['modeled_forward_flops'];c.text(width-MARGIN,yy,f"{value/1e9:.2f} GFLOPs",12,600,MUTED,'end')
            c.rect(right_x,yy+7,bar_w*value/max_flops,10,"#CCD9EF",palette('attention')[0],1,2)
        scope_same=set(report['models'][0]['modeled_modules'])==set(report['models'][1]['modeled_modules'])
        c.text(right_x,y+300,"Same modeled module coverage; remaining work excluded." if scope_same else "Different modeled module coverage; compare cautiously.",11,400,MUTED,'start')

    sources=deepcopy(spec)
    if report.get("reference_sources"):
        sources["sources"]+=report["reference_sources"]
    footer(c,sources,"Estimates use state contracts and logical dimensions; no measured GPU latency, throughput or allocation is implied.")
    return c.svg()


def parse_chrome_trace(data,category=None,max_events=100):
    """Read complete-duration Chrome trace slices (microseconds)."""
    events=data.get("traceEvents",[]) if isinstance(data,dict) else data
    if not isinstance(events,list):raise SpecError("Expected a Chrome traceEvents array")
    names={(e.get("pid"),e.get("tid")):str(e.get("args",{}).get("name")) for e in events
           if e.get("ph")=="M" and e.get("name")=="thread_name" and e.get("args",{}).get("name")}
    candidates=[e for e in events if e.get("ph")=="X" and (category is None or category in str(e.get("cat","")).split(","))]
    if not candidates: raise SpecError("No complete events matched the trace category")
    if len(candidates)>max_events:raise SpecError(f"{len(candidates)} slices matched; select a narrower category (limit {max_events})")
    rows=[]
    for e in candidates:
        ts,dur=e.get("ts"),e.get("dur")
        if type(ts) not in (int,float) or type(dur) not in (int,float) or not math.isfinite(ts) or not math.isfinite(dur) or dur<0:
            raise SpecError("Invalid duration slice")
        key=(e.get("pid"),e.get("tid")); name=names.get(key,f"PID {key[0]} / TID {key[1]}")
        rows.append({"track":f"{name} [{key[0]}:{key[1]}]","start_us":ts,"duration_us":dur,"label":str(e.get("name","slice"))})
    start=min(e["start_us"] for e in rows)
    for e in rows:e["start_us"]-=start
    return sorted(rows,key=lambda e:(e["track"],e["start_us"],-e["duration_us"]))


def trace_tracks(events):
    """Allocate overlapping intervals to separate visible subtracks."""
    tracks=defaultdict(list)
    for e in sorted(events,key=lambda e:(e["track"],e["start_us"],-e["duration_us"])):
        bins=tracks[e["track"]]
        for row in bins:
            last=row[-1]
            if last["start_us"]+last["duration_us"]<=e["start_us"]:
                row.append(e);break
        else:bins.append([e])
    return tracks


def render_trace(events,descriptor):
    tracks=trace_tracks(events); height=176+44*sum(len(rows) for rows in tracks.values())
    width=1220;c=Canvas(width,height)
    c.text(MARGIN,49,"Measured execution trace",30,700,TEAL,"start")
    fit_text(c,MARGIN,78,descriptor,width-2*MARGIN,14,500,MUTED,"start")
    x0=315; w=width-MARGIN-x0; end=max(e["start_us"]+e["duration_us"] for e in events) or 1
    y=115
    for name,bins in tracks.items():
        for j,row in enumerate(bins):
            fit_text(c,MARGIN,y+21,name+(f" / nest {j+1}" if len(bins)>1 else ""),x0-MARGIN-12,14,500,MUTED,"start")
            c.rect(x0,y,w,32,"#F3F6F6",LINE,.7,4)
            for e in row:
                start=x0+w*e["start_us"]/end; span=w*e["duration_us"]/end
                color,tint,_=palette("attention")
                if span>0:c.rect(start,y+3,span,26,tint,color,1,3)
                else:c.wire([(start,y+3),(start,y+29)],color,1,False)
                if span>48:fit_text(c,start+span/2,y+20,e["label"],span-6,13,500,INK)
            y+=44
    c.wire([(x0,y),(x0+w,y)],MUTED,1,False)
    for i in range(6):
        x=x0+w*i/5;c.wire([(x,y),(x,y+6)],MUTED,1,False);c.text(x,y+22,f"{end*i/5:,.1f}",11,400,MUTED)
    c.text(x0+w/2,y+43,"Time (µs) · relative to first selected event",13,600,TEAL)
    return c.svg()


def save_view(svg,path,geometry=None,png=True):
    from llm_architecture_diagrams.rendering.review import inspect_rendered_text, wire_intrusions, ambiguous_rails
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(svg,encoding="utf-8")
    if not png:return {"svg":str(path.name),"quality":"not_rasterized"}
    import fitz
    with fitz.open("svg",svg.encode("utf-8")) as doc:
        page=doc[0]; spans,clipped,collisions=inspect_rendered_text(page)
        intrusions=wire_intrusions(geometry) if geometry else []
        rails=ambiguous_rails(geometry) if geometry else []
        page.get_pixmap(matrix=fitz.Matrix(1.65,1.65),alpha=False).save(path.with_suffix(".png"))
    defects={"text_outside_canvas":clipped,"text_collisions":collisions,"wire_node_intrusions":intrusions,"ambiguous_shared_rails":rails}
    return {"svg":path.name,"png":path.with_suffix('.png').name,"quality":"passed" if not any(defects.values()) else "failed","defects":defects}


def _write_json(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def make_index(spec,manifest):
    sections=[]
    for kind,views in manifest["views"].items():
        cards=[]
        for v in views:
            filename=v["file"]
            cards.append(f'<a class="card" href="{html.escape(filename)}"><img loading="lazy" src="{html.escape(filename)}" alt="{html.escape(v["label"])}"><b>{html.escape(v["label"])}</b></a>')
        sections.append(f'<section><h2>{html.escape(kind.title())}</h2><div class="grid">{"".join(cards)}</div></section>')
    return f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{html.escape(spec['title'])} – learning views</title><style>
    *{{box-sizing:border-box}}body{{margin:0;background:#f5f7f7;color:#25383f;font:16px Arial,sans-serif}}main{{max-width:1320px;margin:auto;padding:30px 20px}}h1{{color:#235a5f;margin-bottom:5px}}p{{color:#51666d}}h2{{font-size:19px;color:#235a5f;margin:28px 0 12px}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,430px),1fr));gap:16px}}.card{{display:flex;flex-direction:column;justify-content:space-between;gap:12px;padding:12px;background:white;border:1px solid #d5dfdf;border-radius:8px;color:inherit;text-decoration:none}}img{{width:100%;height:350px;object-fit:contain}}b{{font-size:15px}}@media(max-width:600px){{img{{height:auto;max-height:450px}}}}</style><main><h1>{html.escape(spec['title'])}</h1><p>Source-backed learning views · open a diagram for full resolution.</p>{''.join(sections)}</main></html>'''


def export_atlas_pdf(directory, manifest, destination):
    """Fit each original vector diagram proportionally to a common page format."""
    import fitz

    width, height = 1640, 1320
    content = fitz.Rect(20, 20, width - 20, height - 42)
    total = sum(len(views) for views in manifest['views'].values())
    bookmarks = []
    with fitz.open() as atlas:
        for section, views in manifest['views'].items():
            if len(views) > 1:
                bookmarks.append([1, section.title(), len(atlas) + 1])
            for view in views:
                source_path = directory / Path(view['file']).with_suffix('.svg')
                with fitz.open('svg', source_path.read_bytes()) as svg:
                    with fitz.open('pdf', svg.convert_to_pdf()) as source:
                        page = atlas.new_page(width=width, height=height)
                        page.show_pdf_page(content, source, 0, keep_proportion=True)
                number = len(atlas)
                page.insert_textbox(
                    fitz.Rect(20, height - 30, width - 20, height - 7),
                    f"{number:02d} / {total:02d}  |  {manifest['title']}",
                    fontsize=12, fontname='helv', color=(.31, .37, .41), align=1,
                )
                bookmarks.append([2 if len(views) > 1 else 1, view['label'], number])
        atlas.set_toc(bookmarks)
        atlas.set_metadata({'title': f"{manifest['title']} | Learning Atlas"})
        atlas.save(destination, garbage=4, deflate=True)


def publish_learning(spec,output,*,prompt_tokens=4096,batch=1,activation_bytes=2,reference=None,trace=None,trace_category=None,trace_label=None,schedule=None,png=True,stage_views=True,geometry_review=True,pdf=False):
    validate_spec(spec)
    if reference:validate_spec(reference)
    output.mkdir(parents=True,exist_ok=True)
    reports={p:phase_report(spec,p,prompt_tokens,batch,activation_bytes) for p in PHASES}
    manifest={"title":spec["title"],"scenario":{"batch":batch,"prompt_tokens":prompt_tokens,"activation_bytes":activation_bytes},"views":{},"reviews":{}}
    def register(kind,path,label,review):
        filename=path.with_suffix('.png') if png else path
        rel=str(filename.relative_to(output));manifest["views"].setdefault(kind,[]).append({"label":label,"file":rel})
        manifest["reviews"][str(path.relative_to(output))]=review
    from llm_architecture_diagrams.rendering.figure import render_figure
    path=output/'architecture.svg'
    if geometry_review and png:
        from llm_architecture_diagrams.rendering.review import review_overview
        review=review_overview(spec,output/'reviews'/'architecture',path)
        register("architecture",path,"Model dataflow",{"quality":review["quality_status"],"metrics":review["selected_metrics"]})
    else:
        geometry={};svg=render_figure(spec,audit=geometry);register("architecture",path,"Model dataflow",save_view(svg,path,geometry,png))
    for module in spec["modules"]:
        svg,geometry,descriptor=render_mechanism(spec,module)
        path=output/'mechanisms'/(module['id']+'.svg')
        review=save_view(svg,path,geometry,png);review['illustration']=descriptor["kind"] if descriptor else None
        register("mechanisms",path,module['title'],review)
    for scope in spec.get('learning_scopes',[]):
        svg,geometry,_=render_mechanism(spec,scope)
        path=output/'scopes'/(scope['id']+'.svg')
        register('additional scopes',path,scope['title'],save_view(svg,path,geometry,png))
    path=output/'execution.svg';register("execution",path,"Training · Prefill · Decode",save_view(phase_summary(spec,reports),path,png=png))
    if stage_views:
        for phase,report in reports.items():
            path=output/'stages'/(phase+'.svg')
            register("execution",path,PHASE_LABELS[phase]+" dataflow",save_view(render_phase_detail(spec,report),path,png=png))
        _write_json(output/'stages'/'execution.json',reports)
    data=comparison_report(spec,reports,reference)
    path=output/'comparison.svg';register("comparison",path,"Logical state and cost comparison",save_view(render_comparison(spec,data),path,png=png))
    if schedule is not None:
        from llm_architecture_diagrams.rendering.schedule import render_schedule
        path=output/"schedule.svg";register("execution",path,"Source-backed logical schedule",save_view(render_schedule(schedule),path,png=png))
        _write_json(output/"schedule.json",schedule)
    if trace is not None:
        events=parse_chrome_trace(trace,trace_category)
        path=output/'trace.svg';register("execution",path,"Measured trace",save_view(render_trace(events,trace_label or f"Imported Chrome trace · category: {trace_category or 'all'} · {len(events)} complete slices"),path,png=png))
        _write_json(output/'trace_events.json',events)
    _write_json(output/'canonical_ir.json',architecture_ir(spec));_write_json(output/'execution.json',reports);_write_json(output/'comparison.json',data)
    _write_json(output/'manifest.json',manifest)
    (output/'index.html').write_text(make_index(spec,manifest),encoding="utf-8")
    if pdf:
        export_atlas_pdf(output, manifest, output/'learning_atlas.pdf')
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--spec',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--reference-spec',type=Path);p.add_argument('--prompt-tokens',type=int,default=4096)
    p.add_argument('--batch',type=int,default=1);p.add_argument('--activation-bytes',type=int,default=2)
    p.add_argument('--trace',type=Path,help='Optional Chrome trace JSON containing complete events');p.add_argument('--trace-category');p.add_argument('--trace-label');p.add_argument('--schedule',type=Path,help='Optional source-backed logical schedule JSON')
    p.add_argument('--no-png',action='store_true');p.add_argument('--no-stage-views',action='store_true')
    p.add_argument('--pdf',action='store_true',help='Export a vector PDF with a uniform page size')
    args=p.parse_args()
    try:
        manifest=publish_learning(json.loads(args.spec.read_text()),args.output,prompt_tokens=args.prompt_tokens,batch=args.batch,
                      activation_bytes=args.activation_bytes,reference=json.loads(args.reference_spec.read_text()) if args.reference_spec else None,
                      trace=json.loads(args.trace.read_text()) if args.trace else None,trace_category=args.trace_category,trace_label=args.trace_label,
                      schedule=json.loads(args.schedule.read_text()) if args.schedule else None,png=not args.no_png,stage_views=not args.no_stage_views,pdf=args.pdf)
        failed=[k for k,v in manifest['reviews'].items() if v['quality']=='failed']
        print(f"{len(manifest['reviews'])} views published to {args.output}")
        if failed:p.error('Geometry defects in '+', '.join(failed))
    except (SpecError,ValueError,KeyError,OSError,ImportError) as exc:p.error(str(exc))


if __name__=='__main__':main()
