"""Deterministic, source-backed LLM architecture diagrams.

The renderer consumes a semantic specification. Model-specific logic lives in
adapters.py. SVG output requires only the Python standard library.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import textwrap
from dataclasses import dataclass
from html import escape
from pathlib import Path

INK = "#25383F"
MUTED = "#51666D"
TEAL = "#23646B"
LINE = "#334A52"
WHITE = "#FFFFFF"
NORM = "#FFFFFF"
PALETTE = {
    "attention": ("#4C6494", "#C8D8F1", "#F0F4FC"),
    "index": ("#317C72", "#C9E5DB", "#EFF8F4"),
    "recurrent": ("#956921", "#F0D49D", "#FCF5E7"),
    "expert": ("#A75D46", "#EBBFAE", "#FAEEE9"),
    "dense": ("#58775B", "#D5E6D7", "#F1F7F1"),
    "other": ("#6B6590", "#E3DDF0", "#F6F3FA"),
}

def readable_label(value):
    """Expand opaque implementation abbreviations in the presentation layer."""
    value = re.sub(r"\bDW\b", "Depthwise", str(value))
    # Expert widths can be narrower than the residual width. Use the linear
    # layer's position when the conventional 'up/down' name misleads.
    match = re.fullmatch(r"(Up|Down) ([\d,]+)\s*→\s*([\d,]+)", value)
    if match:
        direction, left, right = match.groups()
        a, b = int(left.replace(",", "")), int(right.replace(",", ""))
        if (direction == "Up" and a > b) or (direction == "Down" and a < b):
            value = f"{'Input' if direction == 'Up' else 'Output'} linear {left}→{right}"
    return value


class SpecError(ValueError):
    """Invalid or unsupported architecture description."""

@dataclass(frozen=True)
class Box:
    x: float
    y: float
    w: float
    h: float

    def port(self, side: str, fraction: float = .5) -> tuple[float, float]:
        if side == "top":
            return self.x + self.w * fraction, self.y
        if side == "bottom":
            return self.x + self.w * fraction, self.y + self.h
        if side == "left":
            return self.x, self.y + self.h * fraction
        if side == "right":
            return self.x + self.w, self.y + self.h * fraction
        raise SpecError(f"Unknown port {side!r}")

class Canvas:
    def __init__(self, width: float, height: float):
        self.width, self.height = width, height
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">']
        self.rect(0, 0, width, height, WHITE, WHITE, 0, 0)

    def rect(self, x, y, w, h, fill=WHITE, stroke=LINE, sw=1.4, r=8, dash=None):
        dashed=f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{r:g}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:g}"{dashed}/>')

    def text(self, x, y, value, size=18, weight=400, fill=INK, anchor="middle", family="Arial,Helvetica,sans-serif"):
        self.parts.append(f'<text x="{x:g}" y="{y:g}" font-family="{family}" font-size="{size:g}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{escape(readable_label(value))}</text>')

    def circle(self, x, y, r, fill=WHITE, stroke=LINE, sw=1.4):
        self.parts.append(f'<circle cx="{x:g}" cy="{y:g}" r="{r:g}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:g}"/>')

    def wire(self, points, color=LINE, width=1.9, arrow=True):
        points = list(points)
        compact = [points[0]]
        for point in points[1:]:
            if math.dist(compact[-1], point) > .01:
                compact.append(point)
        if len(compact) < 2:
            return
        coords = " ".join(f"{x:g},{y:g}" for x,y in compact)
        self.parts.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="{width:g}" stroke-linecap="round" stroke-linejoin="round"/>')
        if arrow:
            (x0,y0),(x,y) = compact[-2:]
            length = math.dist((x0,y0),(x,y))
            ux,uy = (x-x0)/length,(y-y0)/length
            a = min(9, max(5, length * .85))
            p1=(x-a*ux+a*.45*uy,y-a*uy-a*.45*ux)
            p2=(x-a*ux-a*.45*uy,y-a*uy+a*.45*ux)
            self.parts.append(f'<polygon points="{x:g},{y:g} {p1[0]:g},{p1[1]:g} {p2[0]:g},{p2[1]:g}" fill="{color}"/>')

    def dotted(self, points, color, spacing=8.5, radius=1.65):
        for p0,p1 in zip(points,points[1:]):
            length = math.dist(p0,p1)
            steps = max(1,round(length/spacing))
            for i in range(steps):
                t=i/steps
                self.circle(p0[0]+t*(p1[0]-p0[0]),p0[1]+t*(p1[1]-p0[1]),radius,color,color,0)
        self.circle(*points[-1],radius,color,color,0)

    def node(self, box: Box, item: dict, colors):
        accent, key, _ = colors
        label = readable_label(item["label"])
        sub = readable_label(item["sub"]) if item.get("sub") else None
        shape = item.get("shape", "box")
        cx, cy = box.x+box.w/2, box.y+box.h/2
        if shape == "op":
            self.circle(cx,cy,box.h/2,WHITE,LINE,1.5)
            self.text(cx,cy+6,label,20,700)
            return
        if shape == "text":
            self.text(cx,cy+5,label,15,600)
            return
        if shape == "sequence" and item.get("pattern_rows"):
            self.layer_pattern_node(box,item)
            return
        if shape == "sequence":
            self.rect(box.x,box.y,box.w,box.h,WHITE,LINE,1.4,8)
            self.text(cx,box.y+19,label,15,700)
            items=item["items"]
            gap=4
            width=(box.w-14-gap*(len(items)-1))/len(items)
            for i,entry in enumerate(items):
                x=box.x+7+i*(width+gap)
                color,fill,_=palette(entry.get("kind"))
                self.rect(x,box.y+29,width,25,fill,color,1,4)
                self.text(x+width/2,box.y+46,entry["label"],min(12,(width-5)/max(1,len(entry["label"]))/.6),700,color)
            return
        role = item.get("role","normal")
        fill, stroke, text_color = NORM, LINE, INK
        if role == "key":
            fill, stroke = key, accent
        elif role == "strong":
            fill, stroke, text_color = accent, accent, WHITE
        self.rect(box.x,box.y,box.w,box.h,fill,stroke,1.5,7)
        size = min(18, max(12, (box.w-16)/max(1,len(label))/.58))
        if sub:
            self.text(cx,cy-1,label,size,700,text_color)
            small = min(14,max(10,(box.w-14)/max(1,len(sub))/.55))
            self.text(cx,cy+small+3,sub,small,400,WHITE if role=="strong" else MUTED)
        else:
            self.text(cx,cy+size*.35,label,size,700,text_color)

    def layer_pattern_node(self, box, item, scale=1.0):
        """Show a repeated layer recipe in execution order, bottom to top."""
        self.rect(box.x,box.y,box.w,box.h,WHITE,LINE,1.35,8)
        repeat=item["pattern_repeat"]
        title=item["label"] if repeat==1 else f"{item['label']}  ·  repeat ×{repeat}"
        anchor=item.get("expansion_anchor")
        if anchor:
            label=anchor["label"]
            size=11*scale
            label_width=max(42*scale,len(label)*size*.58+10*scale)
            self.text(box.x+10*scale,box.y+19*scale,title,
                      min(14*scale,(box.w-label_width-24*scale)/max(1,len(title))/.56),700,anchor="start")
            self.text(box.x+box.w-9*scale,box.y+19*scale,label,size,700,palette(anchor["kind"])[0],"end")
        else:
            self.text(box.x+box.w/2,box.y+19*scale,title,min(14*scale,(box.w-14)/max(1,len(title))/.56),700)
        rows=item["pattern_rows"]
        gutter=46*scale
        gap=15*scale
        max_items=max(len(row["items"]) for row in rows)
        cell=min(108*scale,(box.w-gutter-20*scale-gap*(max_items-1))/max_items)
        for index,row in enumerate(reversed(rows)):
            y=box.y+(28+34*index)*scale
            self.text(box.x+gutter*.52,y+15*scale,f"×{row['repeat']}",12*scale,700,TEAL)
            items=row["items"]
            total=cell*len(items)+gap*(len(items)-1)
            left=box.x+gutter+(box.w-gutter-8*scale-total)/2
            for i,entry in enumerate(items):
                x=left+i*(cell+gap)
                self.pattern_cell(Box(x,y,cell,24*scale),entry,scale)
                if i:
                    self.wire([(x-gap+2*scale,y+12*scale),(x-2*scale,y+12*scale)],MUTED,1.1)
            if index:
                cx=box.x+gutter/2
                self.wire([(cx,y-2*scale),(cx,y-8*scale)],MUTED,1.05)

    def pattern_cell(self, box, entry, scale):
        accent,fill,_=palette(entry.get("kind"))
        self.rect(box.x,box.y,box.w,box.h,fill,accent,1,4)
        self.text(box.x+box.w/2,box.y+15*scale,entry["label"],min(12*scale,(box.w-6)/max(1,len(entry["label"]))/.57),700,accent)

    def svg(self):
        return "\n".join(self.parts+["</svg>"])+"\n"

def palette(kind):
    return PALETTE.get(kind, PALETTE["other"])

def validate_graph(graph: dict, name: str):
    nodes=graph.get("nodes")
    if not isinstance(nodes,list) or not nodes:
        raise SpecError(f"{name}: nodes must be a nonempty list")
    ids=set()
    for n in nodes:
        if not isinstance(n.get("id"),str) or not n["id"] or n["id"] in ids:
            raise SpecError(f"{name}: node IDs must be unique nonempty strings")
        ids.add(n["id"])
        if not isinstance(n.get("label"),str) or not n["label"]:
            raise SpecError(f"{name}: node {n['id']} needs label")
        if not isinstance(n.get("rank"),int) or n["rank"]<0:
            raise SpecError(f"{name}: node {n['id']} requires nonnegative rank")
        if not 0 <= float(n.get("lane",.5)) <= 1 or not 0 < float(n.get("width",.5)) <= 1:
            raise SpecError(f"{name}: invalid lane or width for {n['id']}")
        if n.get("shape","box") not in {"box","op","text","sequence"}:
            raise SpecError(f"{name}: invalid shape for {n['id']}")
        if n.get("shape")=="sequence":
            rows=n.get("pattern_rows")
            if rows is not None:
                if (not rows or type(n.get("pattern_repeat")) is not int or n["pattern_repeat"]<1
                    or any(type(row.get("repeat")) is not int or row["repeat"]<1 for row in rows)):
                    raise SpecError(f"{name}: sequence node {n['id']} needs positive repeat counts")
                item_rows=[row.get("items",[]) for row in rows]
            else:
                item_rows=[n.get("items",[])]
            if any(not items or any(not isinstance(item.get("label"),str) or not item["label"] for item in items) for items in item_rows):
                raise SpecError(f"{name}: sequence node {n['id']} needs labeled items")
    for edge in graph.get("edges",[]):
        if edge.get("from") not in ids or edge.get("to") not in ids:
            raise SpecError(f"{name}: edge references missing node: {edge}")
        for k in ("from_frac","to_frac"):
            if k in edge and not 0<=float(edge[k])<=1:
                raise SpecError(f"{name}: invalid {k}")
    for group in graph.get("groups",[]):
        if not group.get("nodes") or any(i not in ids for i in group["nodes"]):
            raise SpecError(f"{name}: invalid group membership")
    spine=graph.get("spine",[])
    if spine:
        ranks={node["id"]:node["rank"] for node in nodes}
        forward={(edge["from"],edge["to"]) for edge in graph.get("edges",[])
                 if not edge.get("feedback") and not edge.get("residual")}
        if len(set(spine))!=len(spine) or not set(spine)<=ids or len(spine)<2:
            raise SpecError(f"{name}: invalid backbone path")
        if any((a,b) not in forward or ranks[a]>=ranks[b] for a,b in zip(spine,spine[1:])):
            raise SpecError(f"{name}: backbone must follow actual forward edges")
        lane=graph.get("spine_lane",.5)
        if not 0<=lane<=1:
            raise SpecError(f"{name}: invalid backbone lane")

def validate_spec(spec: dict):
    if spec.get("schema_version")!=1:
        raise SpecError("schema_version must be 1")
    if not spec.get("title") or not spec.get("sources"):
        raise SpecError("title and source evidence are required")
    modules=spec.get("modules",[])
    ids=[m.get("id") for m in modules]
    if any(not isinstance(i,str) or not i for i in ids) or len(ids)!=len(set(ids)):
        raise SpecError("Module IDs must be unique nonempty strings")
    main=spec.get("main",{})
    if main.get("kind")=="decoder":
        for k in ("layers","hidden","vocab"):
            if not isinstance(main.get(k),int) or main[k]<=0:
                raise SpecError(f"main.{k} must be a positive integer")
        for k in ("attention","ffn"):
            if not main.get(k,{}).get("label"):
                raise SpecError(f"main.{k}.label is required")
            if any(i not in ids for i in main[k].get("refs",[])):
                raise SpecError(f"main.{k} has an unknown module reference")
        pattern=main.get("layer_pattern")
        if pattern:
            runs=pattern.get("runs",[])
            if not runs or any(not r.get("label") or not isinstance(r.get("count"),int) or r["count"]<1 for r in runs):
                raise SpecError("layer_pattern requires nonempty runs with positive counts")
            if not isinstance(pattern.get("repeats"),int) or pattern["repeats"]<1:
                raise SpecError("layer_pattern.repeats must be positive")
            if sum(r["count"] for r in runs)*pattern["repeats"]!=main["layers"]:
                raise SpecError("layer_pattern must cover all decoder layers")
            if not pattern.get("summary"):
                raise SpecError("layer_pattern requires a summary")
    elif main.get("kind")=="graph":
        validate_graph(main["graph"],"main")
        card=main.get("schedule_card")
        if card:
            rows=card.get("rows",[])
            if not rows or any(not isinstance(row.get("label"),str) or not isinstance(row.get("value"),str) for row in rows):
                raise SpecError("Layer schedule needs readable rows")
        segments=main.get("layer_segments",card.get("rows",[]) if card else [])
        if any("motif" in row or "repeat" in row for row in segments):
            if any(not isinstance(row.get("motif"),str) or type(row.get("repeat")) is not int or row["repeat"]<1 for row in segments):
                raise SpecError("Invalid layer schedule motif")
            expanded="".join(row["motif"]*row["repeat"] for row in segments)
            if expanded!=main.get("execution",{}).get("motif") or len(expanded)!=main["layers"]:
                raise SpecError("Layer schedule must match the complete execution motif")
            patterns=sorted((node for node in main["graph"]["nodes"] if node.get("pattern_rows")),key=lambda node:node["rank"])
            if patterns:
                visual=["".join("".join(item.get("code","") for item in row["items"])*row["repeat"]
                                for row in node["pattern_rows"])*node["pattern_repeat"] for node in patterns]
                if visual != [row["motif"]*row["repeat"] for row in segments]:
                    raise SpecError("Inline layer patterns must match the execution segments")
        for n in main["graph"]["nodes"]:
            if any(i not in ids for i in n.get("refs",[])):
                raise SpecError(f"main node {n['id']} has an unknown module reference")
    else:
        raise SpecError("main.kind must be 'decoder' or 'graph'")
    from semantic_graph import main_graph, module_graph, validate_tensors
    main_graph(main)
    if main.get("abstraction"):
        if main["kind"]!="graph":
            raise SpecError("Backbone abstraction requires an explicit canonical graph")
        projected=main_graph(main,2)
        if any(ref not in ids for node in projected["nodes"] for ref in node.get("refs",[])):
            raise SpecError("Backbone abstraction references an unknown module")
    from semantic_graph import canonical_graph
    scope_ids=set()
    for scope in spec.get("learning_scopes",[]):
        if not scope.get("id") or scope['id'] in scope_ids or scope['id'] in ids or not scope.get('title') or not scope.get('evidence'):
            raise SpecError("Learning scopes require distinct IDs, titles and evidence")
        scope_ids.add(scope['id']);canonical_graph(scope['graph'])
    for m in modules:
        if not m.get("title") or m["id"] not in ids:
            raise SpecError("Every module needs id and title")
        validate_graph(m["graph"],m["id"])
        if "learning_illustration" in m:
            from visual_primitives import validate_illustration
            validate_illustration(m["learning_illustration"])
        if "figure_graph" in m:
            validate_graph(m["figure_graph"],m["id"]+" figure graph")
        for detail_key in ("detail","overview_detail","figure_detail","learning_detail"):
            detail=m.get(detail_key)
            if detail and "graph" in detail:
                validate_graph(detail["graph"],m["id"]+" "+detail_key)
            if detail and "group_selection" in detail:
                selection=detail["group_selection"]
                if (not isinstance(selection,dict)
                        or type(selection.get("tokens_per_group")) is not int
                        or not 2<=selection["tokens_per_group"]<=8
                        or type(selection.get("max_selected_groups")) is not int
                        or selection["max_selected_groups"]<1
                        or type(selection.get("include_tail",False)) is not bool):
                    raise SpecError(f"{m['id']}: invalid grouped-selection illustration")
        if m.get("detail_anchor") and m["detail_anchor"] not in {node["id"] for node in m["graph"]["nodes"]}:
            raise SpecError(f"{m['id']}: unknown detail anchor")
        module_graph(m,2)
        state_ids=set()
        for state in m.get("states",[]):
            if not isinstance(state.get("id"),str) or not state["id"] or state["id"] in state_ids or state.get("node") not in {node["id"] for node in m["graph"]["nodes"]}:
                raise SpecError(f"{m['id']}: invalid state ID or anchor")
            state_ids.add(state.get("id"))
            validate_tensors([{"name":state["id"],"shape":state["shape"]}])
            if state.get("capacity") not in {"fixed","growing","window"} or state.get("count",1)<1:
                raise SpecError(f"{m['id']}: invalid state capacity")
            if state.get("capacity")=="window" and (type(state.get("window")) is not int or state["window"]<=0):
                raise SpecError(f"{m['id']}: invalid state window")
            if "G" in state["shape"] and (type(state.get("group_size")) is not int or state["group_size"]<1):
                raise SpecError(f"{m['id']}: grouped state requires a positive group size")
            if "access" in state and (set(state["access"])!={"train","prefill","decode"}
                    or any(mode not in {"off","write","read","read_update","unknown"} for mode in state["access"].values())):
                raise SpecError(f"{m['id']}: invalid execution-stage state access")
    return spec

def variable_rank_pitches(graph):
    """Reserve extra rank height for layer recipes and wrapped modules."""
    if not any(n.get("pattern_rows") or n.get("wrapper") for n in graph["nodes"]):
        return None
    ranks=max(n["rank"] for n in graph["nodes"])+1
    pitches=[64]*ranks
    for node in graph["nodes"]:
        if node.get("pattern_rows"):
            pitches[node["rank"]]=max(pitches[node["rank"]],46+34*len(node["pattern_rows"]))
        if node.get("wrapper"):
            pitches[node["rank"]]=max(pitches[node["rank"]],105)
    return pitches

def label_rank_padding(graph):
    """Provide local rank gaps for short labels on upward tensor edges."""
    ranks={node["id"]:node["rank"] for node in graph["nodes"]}
    padding=[0]*(max(ranks.values())+1)
    for edge in graph.get("edges",[]):
        if (edge.get("label") and edge.get("route","auto")=="auto"
                and edge.get("from_port","top")=="top" and edge.get("to_port","bottom")=="bottom"
                and ranks[edge["to"]]==ranks[edge["from"]]+1):
            padding[ranks[edge["from"]]]=8
            padding[ranks[edge["to"]]]=8
    return padding


def graph_height(graph):
    padding=sum(label_rank_padding(graph))
    pitches=variable_rank_pitches(graph)
    if pitches:
        return sum(pitches)+100+padding
    ranks=max(n["rank"] for n in graph["nodes"])+1
    pitch=84 if any(n.get("shape")=="sequence" for n in graph["nodes"]) else (64 if graph.get("groups") else 57)
    return ranks*pitch+76+padding

def detail_height(detail,width=410):
    if not detail:
        return 0
    return 52+sum(height+8 for _,height in detail_sections(detail,width))

def detail_sections(detail,width):
    """Size each visual section independently, leaving room for legible text."""
    sections=[]
    if "graph" in detail:
        sections.append(("graph",graph_height(detail["graph"])-76))
    if detail.get("equations"):
        sections.append(("equations",len(detail["equations"])*58))
    if detail.get("metrics"):
        sections.append(("metrics",len(detail["metrics"])*31))
    if detail.get("lines"):
        sections.append(("lines",len(wrapped_detail_lines(detail,width))*21))
    return sections

def wrapped_detail_lines(detail,width):
    lines=[]
    for item in detail.get("lines",[]):
        if isinstance(item,str):
            item={"text":item}
        for line in textwrap.wrap(item["text"],width=max(20,int((width-36)/8))):
            lines.append((line,item.get("important",False)))
    return lines

def layout_graph(graph, region: Box, *, node_scale=1.0):
    """Rank/lane layout. Ranks grow in the forward direction, bottom to top."""
    ranks=max(n["rank"] for n in graph["nodes"])+1
    base_pitches=variable_rank_pitches(graph) or [1]*ranks
    label_padding=label_rank_padding(graph)
    # Added rank padding opens space between nodes rather than inflating boxes.
    base_heights=[(region.h-sum(label_padding))*weight/sum(base_pitches) for weight in base_pitches]
    if min(base_heights)<37:
        label_padding=[0]*ranks
        base_heights=[region.h*weight/sum(base_pitches) for weight in base_pitches]
    pitches=[height+padding for height,padding in zip(base_heights,label_padding)]
    centers=[region.y+region.h-sum(pitches[:rank])-pitch/2 for rank,pitch in enumerate(pitches)]
    if min(pitches)<37:
        raise SpecError("Insufficient graph height for the selected ranks")
    boxes={}
    for n in graph["nodes"]:
        pitch=base_heights[n["rank"]]
        height=min(pitch-12*node_scale,(44 if n.get("sub") else 34)*node_scale)
        if n.get("shape")=="op":
            height=min(pitch-8*node_scale,30*node_scale)
        if n.get("shape")=="text":
            height=min(pitch-8*node_scale,(32 if n.get("sub") else 22)*node_scale)
        if n.get("wrapper"):
            height=min(pitch-12*node_scale,78*min(node_scale,1.25))
        if n.get("shape")=="sequence":
            height=(28+34*len(n["pattern_rows"]) if n.get("pattern_rows") else 62)*node_scale
            if pitch<height+10*node_scale:
                raise SpecError("Insufficient height for sequence nodes")
        width=height if n.get("shape")=="op" else region.w*n.get("width",.5)
        if n.get("shape")=="text":
            # Side branches should connect near visible text, not the edge of
            # an otherwise invisible full-width label rectangle.
            chars=max(len(str(n["label"])),len(str(n.get("sub",""))))
            width=min(width,16*node_scale*chars*.56+12)
        if n.get("shape")=="sequence":
            items=max(len(row["items"]) for row in n["pattern_rows"]) if n.get("pattern_rows") else len(n["items"])
            space=(width-(66+15*(items-1))*node_scale) if n.get("pattern_rows") else (width-14-4*(items-1))
            if space/items<24:
                raise SpecError("Sequence items are too narrow; divide the layer recipe into smaller motifs")
        cx=region.x+region.w*n.get("lane",.5)
        x=min(max(cx-width/2, region.x),region.x+region.w-width)
        cy=centers[n["rank"]]
        boxes[n["id"]]=Box(x,cy-height/2,width,height)
    # Fail fast on conflicting nodes sharing a rank.
    for i,n in enumerate(graph["nodes"]):
        a=boxes[n["id"]]
        for m in graph["nodes"][i+1:]:
            if n["rank"]!=m["rank"]:
                continue
            b=boxes[m["id"]]
            if min(a.x+a.w,b.x+b.w)>max(a.x,b.x)+.1:
                raise SpecError(f"Nodes {n['id']} and {m['id']} overlap in rank {n['rank']}")
    return boxes

def align_adjacent_ports(a,b,pa,pb,free_from,free_to):
    """Use a shared x coordinate if a vertical edge fits both node faces."""
    if not (free_from or free_to):
        return pa,pb
    lo=max(a.x+5,b.x+5);hi=min(a.x+a.w-5,b.x+b.w-5)
    if lo>hi:
        return pa,pb
    if free_from and free_to:
        x=min(hi,max(lo,(pa[0]+pb[0])/2))
    elif free_from and lo<=pb[0]<=hi:
        x=pb[0]
    elif free_to and lo<=pa[0]<=hi:
        x=pa[0]
    else:
        return pa,pb
    return (x,pa[1]),(x,pb[1])


def ordered_vertical_ports(index,edge,edges,lookup,boxes,pa,pb):
    """Align labelled parallel edges without merging or reordering any ports."""
    if not edge.get("label") or edge.get("route","auto")!="auto":
        return None
    source,target=edge["from"],edge["to"]
    if any(lookup[node].get("shape","box")!="box" for node in (source,target)):
        return None
    lo=max(boxes[source].x+7,boxes[target].x+7)
    hi=min(boxes[source].x+boxes[source].w-7,boxes[target].x+boxes[target].w-7)
    # Each port owns an interval between its immediate neighbours.  Choosing
    # within that interval preserves the Q/K/V ordering and leaves distinct rails.
    for node,key,side,point,other_key in ((source,"from","top",pa,"to"),(target,"to","bottom",pb,"from")):
        for other_index,other in enumerate(edges):
            if other_index==index or other[key]!=node:
                continue
            other_rank=lookup[other[other_key]]["rank"]
            rank=lookup[node]["rank"]
            default=side if (key=="from" and other_rank>rank) or (key=="to" and other_rank<rank) else None
            if other.get(f"{key}_port",default)!=side:
                continue
            other_x=boxes[node].port(side,other.get(f"{key}_frac",.5))[0]
            if abs(other_x-point[0])<1:
                return None
            midpoint=(other_x+point[0])/2
            if other_x<point[0]:
                lo=max(lo,midpoint+4)
            else:
                hi=min(hi,midpoint-4)
    if lo>hi:
        return None
    x=min(hi,max(lo,(pa[0]+pb[0])/2))
    low,high=sorted((pa[1],pb[1]))
    if any(other.x-2<x<other.x+other.w+2 and other.y<high and other.y+other.h>low
           for node,other in boxes.items() if node not in (source,target)):
        return None
    return (x,pa[1]),(x,pb[1])


def draw_graph(c,graph,region,colors,*,node_scale=1.0):
    boxes=layout_graph(graph,region,node_scale=node_scale)
    lookup={n["id"]:n for n in graph["nodes"]}
    edges=graph.get("edges",[])
    # A node may consume and emit tensors along the same side. Separate the
    # ports for consecutive forward edges so the side rail cannot look as if
    # it bypasses the operation (for example V -> KV cache -> weighted sum).
    port_overrides={}
    for node in graph["nodes"]:
        if node.get("shape","box") not in {"box","sequence"}:
            continue
        for side in ("left","right"):
            incoming=[(i,e) for i,e in enumerate(edges)
                      if e["to"]==node["id"] and e.get("to_port")==side
                      and e.get("route")==side and lookup[e["from"]]["rank"]<node["rank"]]
            outgoing=[(i,e) for i,e in enumerate(edges)
                      if e["from"]==node["id"] and e.get("from_port")==side
                      and e.get("route")==side and lookup[e["to"]]["rank"]>node["rank"]]
            for i,in_edge in incoming:
                for j,out_edge in outgoing:
                    if abs(in_edge.get("to_frac",.5)-out_edge.get("from_frac",.5))<.05:
                        port_overrides[i,"to_frac"]=.75
                        port_overrides[j,"from_frac"]=.25
    for group in graph.get("groups",[]):
        inside=[boxes[i] for i in group["nodes"]]
        x=min(b.x for b in inside)-10
        top=min(b.y for b in inside)
        bottom=max(b.y+b.h for b in inside)
        w=max(b.x+b.w for b in inside)+10-x
        if group.get("span_width"):
            x,w=region.x,region.w
        adjacent=[b for id,b in boxes.items() if id not in group["nodes"]
                  and b.x<x+w and b.x+b.w>x]
        y=max([top-20]+[b.y+b.h+4 for b in adjacent if b.y+b.h<=top])
        y=min(y,top-10)
        lower=min([bottom+10]+[b.y-4 for b in adjacent if b.y>=bottom])
        h=max(bottom+3,lower)-y
        label_y=min(y+14,top-2)
        c.rect(x,y,w,h,"#E0EDEC",TEAL,1.6,11)
        label=group.get("label","")
        if group.get("label_right"):
            right=group["label_right"]
            c.text(x+10,label_y,label,min(12,(w*.45-10)/max(1,len(label))/.56),700,TEAL,"start")
            c.text(x+w-10,label_y,right,min(12,(w*.45-10)/max(1,len(right))/.56),700,TEAL,"end")
        else:
            c.text(x+10,label_y,label,12,700,TEAL,"start")
    # Connect multiple branches to a visible shared input bus.
    for n in graph["nodes"]:
        outgoing=[edge for edge in graph.get("edges",[]) if edge["from"]==n["id"]]
        if n.get("shape")=="text" and len(outgoing)>1:
            points=[boxes[n["id"]].port(edge.get("from_port","top"),edge.get("from_frac",.5)) for edge in outgoing]
            if all(abs(p[1]-points[0][1])<.1 for p in points):
                c.wire([(min(p[0] for p in points),points[0][1]),(max(p[0] for p in points),points[0][1])],arrow=False)
    # Use ports rather than drawing wires through node interiors.
    for index,edge in enumerate(edges):
        a,b=boxes[edge["from"]],boxes[edge["to"]]
        same=lookup[edge["from"]]["rank"]==lookup[edge["to"]]["rank"]
        if same:
            forward=a.x<b.x
            default_from,default_to=("right","left") if forward else ("left","right")
        else:
            up=lookup[edge["to"]]["rank"]>lookup[edge["from"]]["rank"]
            default_from,default_to=("top","bottom") if up else ("bottom","top")
        sp=edge.get("from_port",default_from)
        tp=edge.get("to_port",default_to)
        pa=a.port(sp,port_overrides.get((index,"from_frac"),edge.get("from_frac",.5)))
        pb=b.port(tp,port_overrides.get((index,"to_frac"),edge.get("to_frac",.5)))
        route=edge.get("route","auto")
        rank_gap=lookup[edge["to"]]["rank"]-lookup[edge["from"]]["rank"]
        vertical_forward=rank_gap>0 and sp=="top" and tp=="bottom"
        adjacent=rank_gap==1 and vertical_forward
        if route=="auto" and vertical_forward:
            # Explicitly ordered tensor ports may move together if the common
            # x remains within both ports' exclusive intervals.
            ordered=ordered_vertical_ports(index,edge,edges,lookup,boxes,pa,pb)
            if ordered is not None:
                pa,pb=ordered
            free_from=(math.isclose(edge.get("from_frac",.5),.5) and lookup[edge["from"]].get("shape","box")=="box"
                       and sum(e["from"]==edge["from"] for e in edges)==1)
            free_to=(math.isclose(edge.get("to_frac",.5),.5) and lookup[edge["to"]].get("shape","box")=="box"
                     and sum(e["to"]==edge["to"] for e in edges)==1)
            aligned_from,aligned_to=align_adjacent_ports(a,b,pa,pb,free_from,free_to)
            if abs(aligned_from[0]-aligned_to[0])<.5:
                x=aligned_from[0]
                low,high=sorted((aligned_from[1],aligned_to[1]))
                unobstructed=not any(other.x-2<x<other.x+other.w+2
                                     and other.y<high and other.y+other.h>low
                                     for id,other in boxes.items() if id not in (edge["from"],edge["to"]))
                if unobstructed:
                    pa,pb=aligned_from,aligned_to
        short_offset=(route=="auto" and adjacent and abs(pa[0]-pb[0])<=min(30,max(10,1.3*abs(pa[1]-pb[1]))))
        if route in ("right","left"):
            track=region.x+region.w-3 if route=="right" else region.x+3
            lead=pa[1]-10 if sp=="top" else pa[1]+10 if sp=="bottom" else pa[1]
            points=[pa,(pa[0],lead),(track,lead),(track,pb[1]),pb]
        elif route=="direct" or same or short_offset or abs(pa[0]-pb[0])<.5 or abs(pa[1]-pb[1])<.5:
            points=[pa,pb]
        elif tp in ("left","right"):
            points=[pa,(pa[0],pb[1]),pb]
        elif sp in ("left","right"):
            points=[pa,(pb[0],pa[1]),pb]
        else:
            ym=(pa[1]+pb[1])/2
            points=[pa,(pa[0],ym),(pb[0],ym),pb]
        if hasattr(c,"record_edge"):
            c.record_edge(edge,points)
        color=palette("index")[0] if edge.get("kind")=="control" else INK
        c.wire(points,color=color,arrow=edge.get("arrow",True))
        if edge.get("label"):
            if route in ("right","left"):
                c.text(track+(-8 if route=="right" else 8),(pa[1]+pb[1])/2,edge["label"],12,600,MUTED,"end" if route=="right" else "start")
            else:
                a_seg,b_seg=max(zip(points,points[1:]),key=lambda pair:math.dist(*pair))
                mid_x,mid_y=(a_seg[0]+b_seg[0])/2,(a_seg[1]+b_seg[1])/2
                vertical=abs(a_seg[0]-b_seg[0])<.5
                gap=max(a.y-b.y-b.h,b.y-a.y-a.h)
                if not vertical and gap<26 and len(edge["label"])<=4:
                    # A short inline wire label fits in a narrow rank gap.
                    # The white backing keeps the text distinct from the wire.
                    label_width=max(10,6.2*len(edge["label"])+4)
                    c.rect(mid_x-label_width/2,mid_y-5.5,label_width,11,WHITE,WHITE,0,2)
                    c.text(mid_x,mid_y+3,edge["label"],10,600,MUTED)
                else:
                    c.text(mid_x+(7 if vertical else 0),mid_y+(4 if vertical else -3),edge["label"],12,600,MUTED,"start" if vertical else "middle")
    for n in graph["nodes"]:
        c.node(boxes[n["id"]],n,palette(n["kind"]) if n.get("kind") else colors)
    return boxes

def draw_decoder(c,main,region,module_positions,modules):
    """A pre-norm decoder template; one layer describes the repeated execution."""
    x,y,w,h=region.x,region.y,region.w,region.h
    cx=x+w*.51
    outer=Box(x+8,y+33,w-16,h-145)
    block=Box(x+24,y+151,w-48,382)
    c.rect(outer.x,outer.y,outer.w,outer.h,"#F0F2F1",LINE,1.8,20)
    c.rect(block.x,block.y,block.w,block.h,"#D2E5E1",TEAL,1.8,17)
    c.text(block.x+14,block.y+31,f"{main['layers']} ×",28,700,TEAL,"start")
    c.text(block.x+14,block.y+51,main.get("layer_label","Decoder layers"),13.5,600,TEAL,"start")
    c.text(cx,y+20,f"Logits  [B, T, {main['vocab']:,}]",19,700)
    c.text(cx,y+h-15,main.get("input_label","Input text"),19,600)
    node_y={"head":y+48,"final":y+105,"embed":y+609,"tokens":y+695}
    def box_at(top,width,height):
        return Box(cx-width/2,top,width,height)
    boxes={
        "head":box_at(node_y["head"],268,40),
        "final":box_at(node_y["final"],232,34),
        "embed":box_at(node_y["embed"],268,43),
        "tokens":box_at(node_y["tokens"],260,38),
    }
    # Fixed operation spacing keeps decoder depth visually distinct from layer count.
    boxes.update({
        "sum2":Box(cx-15,y+191,30,30),
        "ffn":box_at(y+231,284,50),
        "norm2":box_at(y+297,232,34),
        "sum1":Box(cx-15,y+351,30,30),
        "attention":box_at(y+399,284,54),
        "norm1":box_at(y+472,232,36),
    })
    from semantic_graph import decoder_graph
    graph=decoder_graph(main)
    nodes={node["id"]:node for node in graph["nodes"]}
    for edge in graph["edges"]:
        if not edge.get("residual") and edge["to"] in boxes:
            c.wire([boxes[edge["from"]].port("top"),boxes[edge["to"]].port("bottom")])
    c.wire([boxes["head"].port("top"),(cx,y+27)])
    c.wire([(cx,y+h-34),boxes["tokens"].port("bottom")])
    rail=block.x+block.w-28
    for edge in (edge for edge in graph["edges"] if edge.get("residual")):
        begin=next(e["to"] for e in graph["edges"] if e["from"]==edge["from"] and not e.get("residual"))
        a=boxes[begin].port("bottom"); branch=(a[0],a[1]+12)
        target=boxes[edge["to"]].port("right")
        c.wire([branch,(rail,branch[1]),(rail,target[1]),target],width=1.8)
        c.circle(*branch,3,LINE,LINE,0)
    for id in ("head","final","embed","tokens","norm1","norm2"):
        c.node(boxes[id],nodes[id],palette("other"))
    for id in ("sum1","sum2"):
        c.node(boxes[id],nodes[id],palette("other"))
    for id in ("attention","ffn"):
        info=main[id]
        colors=palette(info.get("kind","attention" if id=="attention" else "expert"))
        refs=[ref for ref in info.get("refs",[]) if ref in module_positions]
        c.node(boxes[id],{"label":info["label"],"sub":info.get("sub"),"role":"strong" if refs else "key"},colors)
        for j,module_id in enumerate(refs):
            dst=module_positions[module_id]
            start=boxes[id].port("right",(j+1)/(len(refs)+1))
            accent=palette(modules[module_id].get("kind"))[0]
            # Leave a gap where the expansion crosses the residual rail.
            c.dotted([start,(rail-7,start[1])],accent)
            c.dotted([(rail+7,start[1]),(x+w-4,start[1]),(dst.x,dst.y+dst.h/2)],accent)
    # Compact callouts and schedule, outside the repeated block.
    def callout(box,label,value,color=TEAL):
        left=block.x+14 if block.y<box.y<block.y+block.h else outer.x+13
        c.text(left,box.y+13,label,13,600,MUTED,"start")
        c.text(left,box.y+32,value,17,700,color,"start")
        c.dotted([(left+89,box.y+box.h/2),box.port("left")],color,6,1.2)
    callout(boxes["head"],"Vocabulary",f"{main['vocab']:,}")
    callout(boxes["embed"],"Embedding dim",f"{main['hidden']:,}")
    if main.get("context"):
        callout(boxes["attention"],"Config context",f"{main['context']:,}",palette("attention")[0])
    if main["ffn"].get("callout"):
        note=main["ffn"]["callout"]
        callout(boxes["ffn"],note["label"],note["value"],palette(main["ffn"].get("kind"))[0])
    c.text(cx+16,block.y+block.h+20,f"[B, T, {main['hidden']:,}]",14,600,MUTED,"start")
    schedule=main.get("schedule",[])
    for i,line in enumerate(schedule[:3]):
        c.text(outer.x+13,block.y+block.h+18+i*17,line,14 if i else 16,600 if i else 700,TEAL if i==0 else INK,"start")
    if "tied_embeddings" in main:
        c.text(outer.x+12,outer.y+outer.h-11,"Tied embedding & LM head" if main["tied_embeddings"] else "Untied embedding & LM head",13,500,MUTED,"start")

def draw_detail(c,detail,region,colors):
    accent,key,bg=colors
    c.rect(region.x,region.y,region.w,region.h,bg,accent,1.15,10,dash="4 4")
    c.text(region.x+16,region.y+30,detail.get("title","Operator details"),20,700,accent,"start")
    c.wire([(region.x+16,region.y+41),(region.x+region.w-16,region.y+41)],key,1.1,False)
    x,y,w=region.x+18,region.y+52,region.w-36
    for section,height in detail_sections(detail,region.w):
        if section=="graph":
            draw_graph(c,detail["graph"],Box(x,y,w,height),colors)
        elif section=="equations":
            equations=detail["equations"]
            # Listed in forward order; draw from bottom to top as in the model flow.
            for i,equation in enumerate(reversed(equations)):
                top=y+i*58
                label=equation["label"]+(" · "+equation["meaning"] if equation.get("meaning") else "")
                c.text(x+22,top+15,label,min(14,(w-29)/max(1,len(label))/.56),700,accent,"start")
                formula=equation["formula"]
                font_size=min(23,(w-29)/max(1,len(formula))/.54)
                c.text(x+22,top+39,formula,font_size,600,INK,"start","Times New Roman,serif")
                if detail.get("equation_flow"):
                    c.circle(x+6,top+29,4,accent,accent,0)
                    if i:
                        c.wire([(x+6,top+25),(x+6,top-25)],color=accent,width=1.4)
        elif section=="metrics":
            for i,metric in enumerate(detail["metrics"]):
                top=y+i*31
                label=metric["label"]
                value=metric["value"]
                c.text(x,top+21,label,min(14,(w*.56)/max(1,len(label))/.56),600,MUTED,"start")
                c.text(x+w,top+21,value,min(20,(w*.42)/max(1,len(value))/.57),700,accent,"end")
        else:
            for i,(line,important) in enumerate(wrapped_detail_lines(detail,region.w)):
                c.text(x,y+15+i*21,line,14,700 if important else 400,accent if important else MUTED,"start")
        y+=height+8

def draw_layer_pattern(c,pattern,region):
    """A compact visual schedule for a repeated heterogeneous decoder."""
    x,y,w=region.x,region.y,region.w
    c.text(x+4,y+20,"Layer pattern",19,700,TEAL,"start")
    c.text(x+w-4,y+20,f"{pattern['repeats']} repeats",17,700,MUTED,"end")
    runs=pattern["runs"]
    gap=8
    usable=w-8-gap*(len(runs)-1)
    total=sum(run["count"] for run in runs)
    widths=[usable*run["count"]/total for run in runs]
    if min(widths)<110:
        widths=[usable/len(runs)]*len(runs)
    pos=x+4
    for run,section in zip(runs,widths):
        color,fill,_=palette(run.get("kind"))
        c.rect(pos,y+31,section,37,fill,color,1.2,6)
        c.text(pos+section/2,y+55,f"{run['count']} × {run['label']}",18,700,color)
        pos+=section+gap
    c.text(x+4,y+88,pattern["summary"],14,600,MUTED,"start")

def render(spec: dict, view="overview") -> str:
    validate_spec(spec)
    if view not in {"main","overview","detailed"}:
        raise SpecError(f"Unknown diagram view {view!r}")
    if view in {"main","overview"}:
        from figure import render_figure
        return render_figure(spec,level=1 if view=="main" else 2)
    modules=[m for m in spec["modules"] if m.get("expand",True)
             and (view=="detailed" or m.get("overview",True))]
    main=spec["main"]
    # The caller may supply modules in any order. Place their expansions in
    # the same top-to-bottom order as their parent operations in the main flow.
    parents=([main["ffn"],main["attention"]] if main["kind"]=="decoder"
             else sorted(main["graph"]["nodes"],key=lambda node:-node["rank"]))
    refs=list(dict.fromkeys(ref for parent in parents for ref in parent.get("refs",[])))
    order={ref:i for i,ref in enumerate(refs)}
    modules.sort(key=lambda module:order.get(module["id"],len(order)))
    details={}
    for m in modules:
        detail=m.get("overview_detail",m.get("detail")) if view=="overview" else m.get("detail")
        if detail and detail.get("expand",True):
            details[m["id"]]=detail
    # A single module gets one adjacent column. Multiple independent modules
    # may have their own small, vertically anchored detail insets.
    stacked=bool(details) and len(modules)==1
    third=bool(details) and not stacked
    main_w,key_w,detail_w=560,660,410
    main_x=42
    key_x=main_x+main_w+52
    detail_x=key_x+key_w+36
    width=(detail_x+detail_w if third else key_x+key_w if modules else main_x+main_w)+42
    module_heights=[graph_height(m["graph"]) for m in modules]
    detail_heights=[detail_height(details.get(m["id"]),key_w if stacked else detail_w) for m in modules]
    row_heights=[max(mh,dh) for mh,dh in zip(module_heights,detail_heights)]
    gap=24
    module_body=sum(row_heights)+gap*max(0,len(modules)-1)
    if stacked:
        module_body=module_heights[0]+detail_heights[0]+34
    decoder=main["kind"]=="decoder"
    pattern=main.get("layer_pattern") if decoder else None
    show_pattern=bool(pattern and len(pattern["runs"])<=4)
    main_h=790 if decoder else graph_height(main["graph"])+45
    from figure import main_presentation_graph, expansion_ports, schedule_card_height, draw_schedule_card
    card=main.get("schedule_card",{}) if not decoder else {}
    card_h=schedule_card_height(card)
    main_total=main_h+(102 if show_pattern else 0)+card_h
    body=max(main_total,module_body)
    top=150
    height=top+body+80
    c=Canvas(width,height)
    right=width-42
    title=spec["title"]
    params=spec.get("parameter_summary","")
    c.text(main_x,52,title,min(43,(width-84)*.53/max(1,len(title))/.56),700,TEAL,"start")
    c.text(main_x+1,82,spec.get("subtitle","Source-backed architecture"),17,500,MUTED,"start")
    c.text(right,50,params,min(28,(width-84)*.43/max(1,len(params))/.56),700,INK,"end")
    if not decoder:
        c.text(right,81,spec.get("summary",""),16,500,MUTED,"end")
    c.wire([(main_x,104),(right,104)],"#B9C8C8",1.25,False)
    def header(x,label,color):
        c.text(x,129,label,17,700,color,"start")
    header(main_x,"Model data flow",TEAL)
    if modules:
        header(key_x,"Key modules",MUTED)
    if third:
        header(detail_x,"Operator details",MUTED)
    positions={}
    detail_positions={}
    y=top+(body-module_body)/2
    for module,mh,dh,rh in zip(modules,module_heights,detail_heights,row_heights):
        module_id=module["id"]
        if stacked:
            positions[module_id]=Box(key_x,y,key_w,mh)
            c.text(key_x,y+mh+21,"Operator details",16,700,MUTED,"start")
            detail_positions[module_id]=Box(key_x,y+mh+34,key_w,dh)
        else:
            p=Box(key_x,y+(rh-mh)/2,key_w,mh)
            positions[module_id]=p
            if dh:
                graph_area=Box(p.x+18,p.y+48,p.w-36,p.h-76)
                anchor=module.get("detail_anchor")
                boxes=layout_graph(module["graph"],graph_area)
                center=boxes[anchor].port("right")[1] if anchor else p.y+p.h/2
                detail_y=max(y,min(y+rh-dh,center-dh/2))
                detail_positions[module_id]=Box(detail_x,detail_y,detail_w,dh)
        y+=rh+gap
    lookup={m["id"]:m for m in modules}
    main_y=top+(body-main_total)/2
    if decoder:
        if show_pattern:
            draw_layer_pattern(c,pattern,Box(main_x+8,main_y,main_w-16,95))
            main_y+=102
            main={**main,"schedule":pattern.get("annotation",[])}
        draw_decoder(c,main,Box(main_x,main_y,main_w,main_h),positions,lookup)
    else:
        box=Box(main_x+32,main_y+40,main_w-64,main_h-80)
        c.rect(main_x+10,main_y+12,main_w-20,main_h+card_h-24,"#F0F2F1",LINE,1.8,18)
        display_graph=main_presentation_graph(main,spec["modules"],level=3)
        boxes=draw_graph(c,display_graph,box,palette("other"))
        if card:
            draw_schedule_card(c,card,Box(main_x+33,main_y+main_h-20,main_w-66,card_h))
        for node in main["graph"]["nodes"]:
            visible_refs=[ref for ref in node.get("refs",[]) if ref in positions]
            for ref,fraction in zip(visible_refs,expansion_ports(display_graph,node["id"],len(visible_refs))):
                b=positions[ref]
                start=boxes[node["id"]].port("right",fraction)
                c.dotted([start,(main_x+main_w,start[1]),(b.x,b.y+b.h/2)],palette(lookup[ref].get("kind"))[0])
    for m in modules:
        p=positions[m["id"]]
        colors=palette(m.get("kind"))
        accent,_,_=colors
        c.text(p.x+5,p.y+25,m["title"],22,700,accent,"start")
        c.text(p.x+p.w-5,p.y+24,m.get("count",""),15,600,MUTED,"end")
        c.rect(p.x,p.y+34,p.w,p.h-34,WHITE,accent,1.5,12,dash="5 5")
        from semantic_graph import module_graph
        graph_boxes=draw_graph(c,module_graph(m,3),Box(p.x+18,p.y+48,p.w-36,p.h-76),colors)
        if m["id"] in detail_positions:
            detail_box=detail_positions[m["id"]]
            if third:
                anchor=m.get("detail_anchor")
                y_anchor=graph_boxes[anchor].port("right")[1] if anchor else p.y+p.h/2
                c.dotted([(p.x+p.w,y_anchor),detail_box.port("left")],accent,6,1.4)
            draw_detail(c,details[m["id"]],detail_box,colors)
    fy=top+body+18
    c.wire([(main_x,fy),(right,fy)],"#BAC9CC",1.2,False)
    sources=spec["sources"]
    label="Sources: "+" · ".join(s["label"] if isinstance(s,dict) else s for s in sources)
    c.text(main_x,fy+21,label,12 if len(label)<180 else 10.5,500,MUTED,"start")
    c.text(right,fy+44,"B = batch · T = sequence · dotted lines expand modules",12,500,MUTED,"end")
    if spec.get("footnote"):
        c.text(main_x,fy+44,spec["footnote"],12,500,MUTED,"start")
    return c.svg()

def main_cli():
    from adapters import from_config
    parser=argparse.ArgumentParser(description="Render a source-backed LLM architecture diagram")
    inputs=parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--config",type=Path,help="Supported Hugging Face model config.json")
    inputs.add_argument("--spec",type=Path,help="Explicit architecture JSON specification")
    parser.add_argument("--name")
    parser.add_argument("--view",choices=("main","overview","detailed"),default="overview",help="L1, L2 or L3 architecture")
    parser.add_argument("--output",required=True,type=Path,help="Output SVG path")
    parser.add_argument("--png",action="store_true",help="Export PNG using PyMuPDF (optional)")
    parser.add_argument("--dump-spec",type=Path,help="Save normalized architecture specification")
    parser.add_argument("--dump-ir",type=Path,help="Export canonical computation graph and derived views")
    parser.add_argument("--review-dir",type=Path,help="Audit and compare alternative overview layouts")
    reviewers=parser.add_mutually_exclusive_group()
    reviewers.add_argument("--review-command",help="Optional visual reviewer command as JSON argv")
    reviewers.add_argument("--review-decision",type=Path,help="Saved visual review decision(s)")
    parser.add_argument("--max-refinements",type=int,default=1)
    parser.add_argument("--require-vision",action="store_true",help="Fail if the configured visual reviewer fails")
    args=parser.parse_args()
    try:
        if args.config:
            spec=from_config(json.loads(args.config.read_text()),name=args.name)
        else:
            spec=json.loads(args.spec.read_text())
            if args.name:
                spec["title"]=args.name
        if (args.review_command or args.review_decision or args.require_vision) and not args.review_dir:
            raise SpecError("Visual reviewer options require --review-dir")
        if args.review_dir:
            if args.view!="overview":
                raise SpecError("Visual review applies to the overview")
            from visual_review import parse_command, review_overview
            command=parse_command(args.review_command) if args.review_command else None
            decision=json.loads(args.review_decision.read_text()) if args.review_decision else None
            review_overview(spec,args.review_dir,args.output,png=args.png,command=command,decision=decision,
                            max_refinements=args.max_refinements,require_vision=args.require_vision)
        else:
            svg=render(spec,view=args.view)
            args.output.parent.mkdir(parents=True,exist_ok=True)
            args.output.write_text(svg,encoding="utf-8")
        if args.dump_spec:
            args.dump_spec.parent.mkdir(parents=True,exist_ok=True)
            args.dump_spec.write_text(json.dumps(spec,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        if args.dump_ir:
            from semantic_graph import architecture_ir
            args.dump_ir.parent.mkdir(parents=True,exist_ok=True)
            args.dump_ir.write_text(json.dumps(architecture_ir(spec),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        if args.png and not args.review_dir:
            try:
                import fitz
            except ImportError as exc:
                raise SpecError("PNG output requires PyMuPDF; SVG has been written.") from exc
            doc=fitz.open("svg",svg.encode("utf-8"))
            doc[0].get_pixmap(matrix=fitz.Matrix(1.8,1.8),alpha=False).save(args.output.with_suffix(".png"))
        print(args.output)
    except (SpecError,KeyError,TypeError,ValueError,ImportError,OSError) as exc:
        parser.error(str(exc))

if __name__=="__main__":
    main_cli()
