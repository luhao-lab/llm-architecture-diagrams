"""Compact, publication-style overview composed from the same architecture spec."""
from __future__ import annotations

import math
import re
from copy import deepcopy
from itertools import combinations
from dataclasses import dataclass

from llm_architecture_diagrams.rendering.graph import Box, Canvas, draw_graph, graph_height, label_rank_padding, layout_graph, palette, readable_label
from llm_architecture_diagrams.core.semantic_graph import decoder_graph, main_graph, module_graph

INK="#30383C"
TEXT="#38484C"
MUTED="#617075"
TEAL="#235A5F"
WHITE="#FFFFFF"

TERM_DEFINITIONS = {
    "GQA": "Grouped-query attention",
    "GDN": "Gated DeltaNet",
    "QSA": "Qwen Sparse Attention",
    "HC": "Hyper-connection in Qwen source (Gated Residual)",
    "MLA": "Multi-head latent attention",
    "PLE": "Per-layer embedding",
    "MoE": "Mixture of experts",
    "NoPE": "No positional encoding",
    "FFN": "Feed-forward network",
    "SSM": "State-space model",
    "Depthwise": "Per-channel convolution",
    "RoPE": "Rotary position embedding",
}


def source_display_label(source):
    """Show pinned revisions and a short content fingerprint on source-backed figures."""
    if not isinstance(source,dict):
        return str(source)
    label=source["label"]
    digest=source.get("sha256")
    if not digest:
        return label+" [main]" if "/blob/main/" in source.get("url","") else label
    match=re.search(r"/blob/([0-9a-f]{7,40}|v\d+(?:\.\d+)+)/",source.get("url",""),re.IGNORECASE)
    if match:
        revision=match.group(1)
        short=revision if revision.startswith("v") else revision[:7]
        if short not in label:
            label+=f" @{short}"
    return f"{label} [sha:{digest[:7]}]"


def source_footer_label(sources):
    labels = [source_display_label(source) for source in sources]
    if len(labels) > 8:
        labels = labels[:2] + [f"{len(labels)-2} additional pinned references in the evidence panel"]
    return "Sources: " + " · ".join(labels)


def glossary_lines(terms, width):
    """One short legend for terms actually displayed, wrapped at term boundaries."""
    lines, current = [], ""
    for term, definition in TERM_DEFINITIONS.items():
        if term not in terms:
            continue
        entry = f"{term} = {definition}"
        candidate = f"{current}   ·   {entry}" if current else entry
        if current and len(candidate) * 5.6 > width:
            lines.append(current)
            current = entry
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


@dataclass(frozen=True)
class LayoutProfile:
    main_width: int
    main_pitch: int
    key_width: int
    module_pitch: int
    single_module_pitch: int
    gutter: int
    margin: int
    panel_gap: int
    compact_decoder: bool = False
    center_single: bool = False


# Decoder geometry is fixed because its callouts and residual rails have
# dedicated positions. The profiles vary only the surrounding composition.
LAYOUT_PROFILES = {
    "baseline": LayoutProfile(525, 55, 548, 47, 47, 62, 46, 25),
    "compact": LayoutProfile(475, 51, 505, 47, 49, 44, 38, 21),
    "balanced": LayoutProfile(505, 53, 570, 47, 56, 50, 42, 24),
    "spacious": LayoutProfile(540, 58, 640, 51, 58, 60, 46, 27),
    "adaptive": LayoutProfile(505, 53, 560, 47, 56, 48, 42, 23),
    "single-compact": LayoutProfile(530, 53, 480, 68, 68, 39, 34, 21, True),
    "module-grid": LayoutProfile(430, 51, 470, 47, 47, 58, 32, 22),
    "module-grid-wide": LayoutProfile(465, 53, 515, 49, 52, 54, 36, 24),
    "module-grid-main": LayoutProfile(570, 56, 430, 49, 52, 54, 36, 24),
    "single-centered": LayoutProfile(505, 53, 480, 68, 75, 44, 34, 21, False, True),
    "module-grid-readable": LayoutProfile(530, 52, 445, 52, 52, 40, 28, 20),
}


def composition_kind(spec, modules=None):
    modules = module_order(spec) if modules is None else modules
    if not modules:
        return "main-only"
    if len(modules) == 1:
        return "single-focus"
    return "multi-focus"


def available_profiles(spec, modules=None):
    modules = module_order(spec) if modules is None else modules
    main = spec["main"]
    profiles = [name for name in LAYOUT_PROFILES if name not in ("single-compact","single-centered","module-grid","module-grid-wide","module-grid-main","module-grid-readable")]
    if len(modules)>=3:
        profiles.extend(("module-grid","module-grid-wide","module-grid-readable"))
        if main["kind"]=="graph":
            profiles.append("module-grid-main")
    if main["kind"] == "decoder" and not main.get("layer_pattern") and len(modules) <= 1:
        profiles.append("single-compact")
    if main["kind"] == "graph" and len(modules) == 1:
        profiles.append("single-centered")
    return profiles


def adaptive_layout(main, graphs, details):
    ranks=[max(n["rank"] for n in g["nodes"])+1 for g in graphs.values()]
    main_ranks=11 if main["kind"]=="decoder" else max(n["rank"] for n in main["graph"]["nodes"])+1
    main_height=770 if main["kind"]=="decoder" else main_ranks*53+56
    overhead=sum(details_height(d)+48 for d in details.values())+23*max(0,len(graphs)-1)
    pitch=max(45,min(64,round((main_height-overhead)/max(1,sum(ranks)))))
    parallel=max((sum(n["rank"]==r for n in g["nodes"])
                  for g in graphs.values() for r in range(max(n["rank"] for n in g["nodes"])+1)),default=1)
    width=max(500,min(630,490+35*max(0,parallel-2)))
    return LayoutProfile(505,53,width,pitch,pitch,48,42,23)


class FigureCanvas(Canvas):
    def __init__(self, width, height, audit=None, *, main_node_scale=1.0):
        super().__init__(width, height)
        self.audit = audit
        self.panel = "main"
        self.main_node_scale = main_node_scale
        self.module_node_scale = 1.0
        self.used_terms = set()
        if audit is not None:
            audit.update(nodes=[], wires=[], edges=[])

    def text(self, x, y, value, size=18, weight=400, fill=INK, anchor="middle", family="Arial,Helvetica,sans-serif"):
        value = readable_label(value)
        self.used_terms.update(term for term in TERM_DEFINITIONS if re.search(rf"\b{re.escape(term)}\b", value))
        super().text(x,y,value,size,weight,fill,anchor,family)

    def record_edge(self, edge, points):
        if self.audit is not None:
            self.audit["edges"].append({
                "panel":self.panel, "from":edge["from"], "to":edge["to"],
                "points":list(points),
            })

    def wire(self, points, color=INK, width=1.35, arrow=True):
        points = list(points)
        if self.audit is not None:
            self.audit["wires"].append({"panel": self.panel, "points": points})
        super().wire(points,color,width,arrow)

    def node(self, box, item, colors):
        shape=item.get("shape","box")
        label=readable_label(item["label"])
        sub=readable_label(item["sub"]) if item.get("sub") else None
        scale=self.main_node_scale if self.panel=="main" else self.module_node_scale
        # Geometry may grow to balance columns. Typography should remain consistent
        # with the surrounding mechanisms instead of scaling with empty space.
        font_scale=min(scale,1.12)
        if self.audit is not None and shape != "text":
            self.audit["nodes"].append({
                "panel":self.panel, "label":label, "id":item.get("id"),
                "box":[box.x,box.y,box.w,box.h], "font_scale":font_scale,
            })
        accent,tint,_=colors
        cx,cy=box.x+box.w/2,box.y+box.h/2
        if item.get("wrapper"):
            wrapper=item["wrapper"]
            border,background,_=palette(wrapper.get("kind","other"))
            self.rect(box.x,box.y,box.w,box.h,background,border,1.45,8)
            contract=wrapper["contract"]
            contract_size=min(11*font_scale,box.w*.28/max(1,len(contract))/.56)
            title_size=min(12.5*font_scale,(box.w-29-len(contract)*contract_size*.56)/max(1,len(wrapper["title"]))/.56)
            self.text(box.x+10,box.y+16*font_scale,wrapper["title"],title_size,700,border,"start")
            self.text(box.x+box.w-10,box.y+16*font_scale,contract,contract_size,600,border,"end")
            inner=Box(box.x+9,box.y+24*font_scale,box.w-18,box.h-30*font_scale)
            strong=item.get("role")=="strong"
            self.rect(inner.x,inner.y,inner.w,inner.h,accent if strong else tint,accent,1.15,6)
            text_color=WHITE if strong else INK
            size=min(15.5*font_scale,(inner.w-12)/max(1,len(label))/.56)
            midpoint=inner.y+inner.h/2
            self.text(cx,midpoint-1 if sub else midpoint+size*.34,label,size,600,text_color)
            if sub:
                small=min(12*font_scale,(inner.w-12)/max(1,len(sub))/.53)
                self.text(cx,midpoint+small+2,sub,small,400,WHITE if strong else MUTED)
            return
        if shape=="sequence" and item.get("pattern_rows"):
            self.layer_pattern_node(box,item,scale)
            return
        if shape=="sequence":
            self.rect(box.x,box.y,box.w,box.h,WHITE,INK,1.4,8)
            self.text(cx,box.y+19*scale,label,min(15*scale,(box.w-14)/max(1,len(label))/.56),700,INK)
            items=item["items"]
            gap=4
            cell=(box.w-14-gap*(len(items)-1))/len(items)
            for i,entry in enumerate(items):
                x=box.x+7+i*(cell+gap)
                color,fill,_=palette(entry.get("kind"))
                self.rect(x,box.y+29*scale,cell,25*scale,fill,color,1,4)
                self.text(x+cell/2,box.y+46*scale,entry["label"],min(12*scale,(cell-5)/max(1,len(entry["label"]))/.6),700,color)
            return
        if shape=="op":
            self.circle(cx,cy,box.h/2,WHITE,INK,1.25)
            self.text(cx,cy+5*scale,label,17*scale,600,INK)
            return
        if shape=="text":
            size=min(13.5*font_scale,(box.w-8)/max(1,len(label))/.56)
            self.text(cx,cy+(-1 if sub else 4*font_scale),label,size,600,MUTED)
            if sub:
                small=min(11.2*font_scale,(box.w-8)/max(1,len(sub))/.53)
                self.text(cx,cy+small+1,sub,small,400,MUTED)
            return
        role=item.get("role","normal")
        fill,color,stroke=WHITE,INK,INK
        if role=="key":
            fill,stroke=tint,accent
        if role=="strong":
            fill,color,stroke=accent,WHITE,accent
        self.rect(box.x,box.y,box.w,box.h,fill,stroke,1.25,6)
        size=min(15.5*font_scale,(box.w-12)/max(1,len(label))/.56)
        if sub:
            small=min(12*font_scale,(box.w-12)/max(1,len(sub))/.53)
            words=sub.split()
            split=min(range(1,len(words)),key=lambda i:max(len(" ".join(words[:i])),len(" ".join(words[i:]))),default=0)
            lines=[" ".join(words[:split])," ".join(words[split:])] if split else []
            wrapped=min(12*font_scale,(box.w-12)/max(len(line) for line in lines)/.53) if lines else 0
            sub_color=WHITE if role=="strong" else MUTED
            if wrapped>small*1.15 and box.h>=size+2.35*wrapped+6:
                self.text(cx,cy-wrapped*.8,label,size,600 if role!="normal" else 500,color)
                for i,line in enumerate(lines):
                    self.text(cx,cy+wrapped*(.25+i*1.1),line,wrapped,400,sub_color)
            else:
                self.text(cx,cy-1,label,size,600 if role!="normal" else 500,color)
                self.text(cx,cy+small+2,sub,small,400,sub_color)
        else:
            self.text(cx,cy+size*.34,label,size,600 if role!="normal" else 500,color)

    def layer_pattern_node(self, box, item, scale=1.0):
        # Nested recipe wires belong to the recipe, not its enclosing box.
        parent=self.panel
        self.panel=f"{parent}:pattern:{item['id']}"
        try:
            super().layer_pattern_node(box,item,scale)
        finally:
            self.panel=parent

    def pattern_cell(self, box, entry, scale):
        if self.audit is not None:
            self.audit["nodes"].append({
                "panel":self.panel,"label":entry["label"],
                "box":[box.x,box.y,box.w,box.h],
            })
        super().pattern_cell(box,entry,scale)

    def local_frame(self, box, color):
        """Dotted rounded outline, rendered as geometry for reliable PNG export."""
        r=10
        points=[]
        for cx,cy,start in ((box.x+box.w-r,box.y+r,-90),(box.x+box.w-r,box.y+box.h-r,0),
                            (box.x+r,box.y+box.h-r,90),(box.x+r,box.y+r,180)):
            for angle in range(start,start+91,15):
                a=math.radians(angle)
                points.append((cx+r*math.cos(a),cy+r*math.sin(a)))
        self.dotted(points+[points[0]],color,spacing=5.6,radius=1.05)


def compact_graph_height(graph, pitch=47):
    ranks=max(n["rank"] for n in graph["nodes"])+1
    if any(n.get("shape")=="sequence" for n in graph["nodes"]):
        return ranks*84+sum(label_rank_padding(graph))
    return ranks*(max(64,pitch) if graph.get("groups") else pitch)+sum(label_rank_padding(graph))


def module_order(spec):
    main=spec["main"]
    parents=([main["ffn"],main["attention"]] if main["kind"]=="decoder"
             else sorted(main_graph(main,2)["nodes"],key=lambda node:-node["rank"]))
    refs=list(dict.fromkeys(ref for parent in parents for ref in parent.get("refs",[])))
    order={ref:i for i,ref in enumerate(refs)}
    modules=[m for m in spec["modules"] if m.get("expand",True) and m.get("overview",True)]
    return sorted(modules,key=lambda module:order.get(module["id"],len(order)))


def main_presentation_graph(main, modules, level=2):
    """Derive the backbone and carry the linked module's semantic color."""
    graph=main_graph(main,level)
    spine=graph.get("spine",[])
    if spine:
        spine_edges=set(zip(spine,spine[1:]))
        lane=graph.get("spine_lane",.5)
        for node in graph["nodes"]:
            if node["id"] in spine:
                node["lane"]=lane
        for edge in graph["edges"]:
            if (edge["from"],edge["to"]) in spine_edges:
                edge.update(from_port="top",to_port="bottom",from_frac=.5,to_frac=.5,route="direct")
    lookup={module["id"]:module for module in modules}
    claimed_wrappers=set()
    for node in sorted(graph["nodes"],key=lambda n:-n["rank"]):
        wrapper=node.get("wrapper")
        if wrapper:
            ref=wrapper["ref"]
            linked=lookup[ref]
            wrapper.update(title=linked.get("short_title",linked["title"]),kind=linked.get("kind","other"))
            node["expansion_refs"]=[r for r in node.get("refs",[]) if r!=ref or ref not in claimed_wrappers]
            claimed_wrappers.add(ref)
        if node.get("kind"):
            continue
        linked=next((lookup[ref] for ref in node.get("refs",[]) if ref in lookup),None)
        if linked:
            node["kind"]=linked.get("kind","other")
    return graph


def expansion_ports(graph, node_id, count):
    occupied=[]
    for edge in graph["edges"]:
        if edge["from"] == node_id and edge.get("from_port") == "right":
            occupied.append(edge.get("from_frac",.5))
        if edge["to"] == node_id and edge.get("to_port") == "right":
            occupied.append(edge.get("to_frac",.5))
    wrapped=next(node for node in graph["nodes"] if node["id"]==node_id).get("wrapper")
    slots=[.38,.64,.84,.48,.74,.92] if wrapped else [.25,.5,.75,.15,.85,.38,.62]
    if count>len(slots):
        slots=[(i+1)/(2*count+1) for i in range(2*count)]
    # Prefer the middle for a single detail if it is not occupied.
    if count==1 and not occupied:
        return [.5]
    chosen=[]
    for _ in range(count):
        slot=max((slot for slot in slots if slot not in chosen),
                 key=lambda slot:min([abs(slot-other) for other in occupied+chosen] or [.5]))
        chosen.append(slot)
    return sorted(chosen)


def schedule_card_height(card):
    if not card:
        return 0
    return 38+sum(34 if row.get("items") else 22 for row in card["rows"])+(19 if card.get("legend") else 0)


def draw_schedule_card(c, card, region):
    if not card:
        return
    x,y,w=region.x,region.y,region.w
    c.wire([(x,y),(x+w,y)],"#C8D1D1",1,False)
    c.text(x,y+20,card.get("title","Layer schedule"),14,700,TEAL,"start")
    y+=25
    if card.get("legend"):
        c.text(x,y+11,card["legend"],11.5,500,MUTED,"start")
        y+=19
    for row in card["rows"]:
        items=row.get("items",[])
        c.text(x,y+(20 if items else 14),str(row["label"]),12.5,600,MUTED,"start")
        if items:
            gap=21
            cell=min(105,(w-92-gap*(len(items)-1))/len(items))
            for i,item in enumerate(items):
                left=x+92+i*(cell+gap)
                accent,tint,_=palette(item.get("kind"))
                c.rect(left,y+2,cell,26,tint,accent,1.1,5)
                c.text(left+cell/2,y+19,item["label"],min(12.5,(cell-8)/max(1,len(item["label"]))/.56),600,accent)
                if i:
                    c.wire([(left-gap+3,y+15),(left-3,y+15)],MUTED,1.1)
            y+=34
        else:
            value=row["value"]
            c.text(x+92,y+14,value,min(13.5,(w-92)/max(1,len(value))/.57),600,INK,"start")
            y+=22


def compact_detail(module, level=None):
    if (level if level is not None else module.get("overview_level",2))==1:
        return {}
    detail=module.get("figure_detail",module.get("overview_detail",module.get("detail",{}))) or {}
    return detail if detail.get("expand",True) else {}


def details_height(detail):
    height=0
    if detail.get("flow"):
        height+=60
    elif detail.get("graph"):
        height+=compact_graph_height(detail["graph"])+27
    if detail.get("group_selection"):
        height+=89
    if detail.get("equations"):
        height+=23+len(detail["equations"])*23
    height+=23*len(detail.get("facts",detail.get("metrics",[])))
    height+=18*len(detail.get("lines",[]))
    return height+10 if height else 0


def draw_group_selection(c, selection, region):
    """Show compressed keys and the original token groups selected for attention."""
    accent,tint,_=palette("index")
    x,y,w=region.x,region.y,region.w
    group_size=selection["tokens_per_group"]
    topk=selection["max_selected_groups"]
    c.text(x,y+13,"Grouped index keys (illustration)",13,700,accent,"start")
    c.text(x+w,y+13,"green = selected",10,500,accent,"end")
    c.text(x,y+36,"Index key",11,500,MUTED,"start")
    c.text(x,y+62,"Token keys",11,500,MUTED,"start")
    cell=min(13,(w-116)/3/(group_size+1))
    for i in range(3):
        center=x+105+(i+.5)*(w-108)/3
        selected=i==0 or (i==2 and topk>=2)
        color=accent if selected else "#BCC6C8"
        fill=tint if selected else "#F0F2F2"
        c.rect(center-7.5,y+24,15,12,fill,color,1.15,2)
        c.wire([(center,y+49),(center,y+36)],color,1.0)
        start=center-group_size*cell/2
        for j in range(group_size):
            c.rect(start+j*cell,y+50,cell-1.2,13,fill,color,1,1.8)
    capacity=topk*group_size
    caption=f"Top {topk:,} groups → ≤{capacity:,} token KV"
    if selection.get("include_tail"):
        caption+=f" + 0–{group_size-1} tail"
    c.text(x,y+82,caption,min(12,(w-4)/max(1,len(caption))/.53),600,accent,"start")


def draw_compact_detail(c,detail,region,colors):
    accent,tint,_=colors
    x,y,w=region.x,region.y,region.w
    if not detail:
        return
    if detail.get("flow"):
        c.text(x,y+13,detail.get("title","Detail"),13,700,accent,"start")
        labels=detail["flow"]
        gap=15
        cell=(w-gap*(len(labels)-1))/len(labels)
        for i,label in enumerate(labels):
            left=x+i*(cell+gap)
            c.rect(left,y+23,cell,27,WHITE,accent,1,5)
            label=readable_label(label)
            c.text(left+cell/2,y+40,label,min(12,(cell-8)/max(1,len(label))/.55),500,INK)
            if i:
                c.wire([(left-gap+2,y+36.5),(left,y+36.5)],accent,1.1)
        y+=60
    elif detail.get("graph"):
        c.text(x,y+17,detail.get("title","Detail"),15,700,accent,"start")
        gh=compact_graph_height(detail["graph"])
        draw_graph(c,detail["graph"],Box(x+8,y+25,w-16,gh),colors)
        y+=gh+27
    if detail.get("group_selection"):
        draw_group_selection(c,detail["group_selection"],Box(x,y,w,89))
        y+=89
    if detail.get("equations"):
        c.text(x,y+14,detail.get("title","State update"),13,700,accent,"start")
        y+=24
        for equation in detail["equations"]:
            label=equation["label"]
            formula=equation["formula"]
            c.text(x,y+13,label,11.5,500,MUTED,"start")
            c.text(x+110,y+13,formula,min(17,(w-110)/max(1,len(formula))/.53),500,INK,"start","Times New Roman,serif")
            y+=23
    for fact in detail.get("facts",detail.get("metrics",[])):
        label,value=fact["label"],str(fact["value"])
        # An inline annotation rather than a large numerical card.
        c.text(x,y+16,label,12,500,MUTED,"start")
        c.text(x+w,y+16,value,min(14,(w*.65)/max(1,len(value))/.56),700,accent,"end")
        y+=23
    for line in detail.get("lines",[]):
        text=line if isinstance(line,str) else line["text"]
        c.text(x,y+13,text,min(12,(w-4)/max(1,len(text))/.53),400,MUTED,"start")
        y+=18


def module_reference_label(module, source=None):
    """Short semantic identifier for a detail panel in a distant column."""
    title=module["title"]
    abbreviation=re.search(r"\(([A-Z][A-Z0-9-]{1,5})\)",title)
    if abbreviation:
        return abbreviation.group(1)
    if source and source.get("pattern_rows"):
        match=next((entry for row in source["pattern_rows"] for entry in row["items"]
                    if entry.get("kind")==module.get("kind")),None)
        if match:
            return match["label"]
    identifier=module["id"].replace("_"," ")
    if len(identifier)<=4:
        return identifier.upper()
    short=title.split(" ")[0]
    return short if len(short)<=8 else identifier[:8]


def expansion_route(boxes, source_id, start, boundary_x, target_y):
    """Route an expansion connector through a clear lane inside the backbone."""
    source=boxes[source_id]
    obstacles=[box for identifier,box in boxes.items() if identifier!=source_id]
    def clear(a,b):
        if abs(a[1]-b[1])<.01:
            return not any(box.y+3<a[1]<box.y+box.h-3 and
                           max(min(a[0],b[0]),box.x+3)<min(max(a[0],b[0]),box.x+box.w-3)
                           for box in obstacles)
        return not any(box.x+3<a[0]<box.x+box.w-3 and
                       max(min(a[1],b[1]),box.y+3)<min(max(a[1],b[1]),box.y+box.h-3)
                       for box in obstacles)
    direct=[start,(boundary_x,start[1])]
    if clear(*direct):
        return direct
    preferred=("top","bottom") if target_y<start[1] else ("bottom","top")
    for port in preferred:
        origin=source.port(port,.86)
        lane=origin[1]+(-8 if port=="top" else 8)
        points=[origin,(origin[0],lane),(boundary_x,lane)]
        if all(clear(a,b) for a,b in zip(points,points[1:])):
            return points
    return direct


def reference_callout(c, start, boundary, label, color, points=None):
    """Connect to a semantic reference badge, not to a downstream operation."""
    c.dotted(points or [start,boundary],color,6.6,1.3)
    size=min(12,42/max(1,len(label))/.56)
    width=10+len(label)*size*.56
    c.rect(boundary[0]+4,boundary[1]-10,width,20,WHITE,color,1.1,5)
    c.text(boundary[0]+4+width/2,boundary[1]+4,label,size,700,color)


def module_target_y(target, origin_y):
    """Attach expansion links to the nearest clear point on the panel edge."""
    return min(target.y+target.h-18,max(target.y+18,origin_y))


def module_columns(modules, heights, gap, grid=False, shared_anchors=()):
    """Balance complete panels, keeping related variants adjacent when possible."""
    if not modules:
        return []
    if not grid:
        return [modules]
    def column_height(column):
        return sum(heights[item["id"]] for item in column)+gap*max(0,len(column)-1)
    def split_cost(columns):
        left,right=map(column_height,columns)
        ids={m["id"] for m in columns[0]}
        separated=sum(bool(ids & refs) and not refs <= ids for refs in shared_anchors)
        return max(left,right)+24*separated,abs(left-right),separated
    # The first expansion stays near the top-left of the module region. Explore
    # the remaining partitions in stable original order to avoid a tall column.
    candidates=[]
    for size in range(len(modules)-1):
        for peers in combinations(range(1,len(modules)),size):
            left={0,*peers}
            candidates.append([[m for i,m in enumerate(modules) if i in left],
                               [m for i,m in enumerate(modules) if i not in left]])
    return min(candidates,key=split_cost)


def decoder_row_tops(compact):
    return ([44,87,139,177,231,280,319,379,480,560] if compact
            else [53,111,179,221,289,342,389,464,580,689])


def draw_model(c,main,region,module_positions,modules,*,compact=False,distant_refs=()):
    """A compact common decoder with direct residuals and external callouts."""
    x,y,w,h=region.x,region.y,region.w,region.h
    sx = w / (530 if compact else 580)
    sy = h / (630 if compact else 770)
    f = min(sx,sy,1.25)
    outer=Box(x+158*sx,y+32*sy,w-172*sx,(512 if compact else 638)*sy)
    core=Box(outer.x+22*sx,y+(123 if compact else 157)*sy,outer.w-44*sx,(307 if compact else 365)*sy)
    cx=outer.x+outer.w*.48
    c.rect(outer.x,outer.y,outer.w,outer.h,"#EEEFEF",INK,1.65,21)
    c.rect(core.x,core.y,core.w,core.h,"#C8DEDA",TEAL,1.45,18)
    def box_at(top,width,height):
        return Box(cx-width*sx/2,y+top*sy,width*sx,height*sy)
    row_tops=decoder_row_tops(compact)
    boxes={
        "head":box_at(row_tops[0],235,35),"final":box_at(row_tops[1],207,32),
        "sum2":Box(cx-13*sy,y+row_tops[2]*sy,26*sy,26*sy),"ffn":box_at(row_tops[3],246,45),
        "norm2":box_at(row_tops[4],207,32),"sum1":Box(cx-13*sy,y+row_tops[5]*sy,26*sy,26*sy),
        "attention":box_at(row_tops[6],246,48),"norm1":box_at(row_tops[7],207,33),
        "embed":box_at(row_tops[8],235,38),"tokens":box_at(row_tops[9],218,34),
    }
    graph=decoder_graph(main)
    nodes={node["id"]:node for node in graph["nodes"]}
    for edge in graph["edges"]:
        if not edge.get("residual") and edge["to"] in boxes:
            c.wire([boxes[edge["from"]].port("top"),boxes[edge["to"]].port("bottom")])
    c.wire([boxes["head"].port("top"),(cx,y+23*sy)])
    c.text(cx,y+15*sy,nodes["logits"]["label"],16*f,600,INK)
    c.wire([(cx,y+h-22*sy),boxes["tokens"].port("bottom")])
    c.text(cx,y+h-7*sy,main.get("input_label","Input text"),16*f,500,INK)
    rail=core.x+core.w-18*sx
    for edge in (edge for edge in graph["edges"] if edge.get("residual")):
        norm=next(e["to"] for e in graph["edges"] if e["from"]==edge["from"] and not e.get("residual"))
        a=boxes[norm].port("bottom")
        branch=(a[0],a[1]+(7 if compact else 12)*sy)
        b=boxes[edge["to"]].port("right")
        c.wire([branch,(rail,branch[1]),(rail,b[1]),b],INK,1.35)
        c.circle(*branch,2.4,INK,INK,0)
    for key in ("head","final","embed","tokens","norm1","norm2"):
        c.node(boxes[key],nodes[key],palette("other"))
    for key in ("sum1","sum2"):
        c.node(boxes[key],nodes[key],palette("other"))
    for key in ("ffn","attention"):
        info=main[key]
        color=palette(info.get("kind"))
        refs=[ref for ref in info.get("refs",[]) if ref in module_positions]
        c.node(boxes[key],{"label":info["label"],"sub":info.get("sub"),
                           "role":"strong" if key=="attention" else "key"},color)
        for index,ref in enumerate(refs):
            target=module_positions[ref]
            a=boxes[key].port("right",(index+1)/(len(refs)+1))
            accent=palette(modules[ref].get("kind"))[0]
            c.dotted([a,(rail-7*sx,a[1])],accent,6.6,1.35)
            if ref in distant_refs:
                reference_callout(c,(rail+7*sx,a[1]),(outer.x+outer.w,a[1]),
                                  module_reference_label(modules[ref]),accent)
            else:
                c.dotted([(rail+7*sx,a[1]),(outer.x+outer.w,a[1]),(target.x,module_target_y(target,a[1]))],accent,6.6,1.35)
    def callout(key,label,value,color=TEAL):
        box=boxes[key]
        mid=box.y+box.h/2
        c.text(x,mid-9*sy,label,14*f,600,INK,"start")
        c.text(x,mid+13*sy,value,18*f,700,color,"start")
        c.dotted([(x+134*sx,mid),(box.x,mid)],color,6.3,1.15)
    callout("head","Vocabulary",f"{main['vocab']:,}")
    if main.get("context"):
        callout("attention","Context (config)",f"{main['context']:,}",palette("attention")[0])
    if main["ffn"].get("callout"):
        note=main["ffn"]["callout"]
        callout("ffn",note["label"],note["value"],palette(main["ffn"].get("kind"))[0])
    callout("embed","Embedding width",fmt_int(main["hidden"]))
    c.text(outer.x+13*sx,core.y+core.h+23*sy,f"{main['layers']} ×",23*f,700,TEAL,"start")
    c.text(outer.x+13*sx,core.y+core.h+42*sy,"Independent layers",12*f,600,MUTED,"start")
    pattern=main.get("layer_pattern")
    if pattern:
        text=" → ".join(f"{run['count']}× {run['label']}" for run in pattern["runs"])
        c.text(outer.x+outer.w-13*sx,core.y+core.h+23*sy,text,13*f,700,TEAL,"end")
        c.text(outer.x+outer.w-13*sx,core.y+core.h+42*sy,f"{pattern['repeats']} repeats",12*f,500,MUTED,"end")
    elif len(main.get("schedule",[]))>2:
        for i,line in enumerate(main["schedule"][1:3]):
            c.text(outer.x+outer.w-13*sx,core.y+core.h+(21+i*18)*sy,line,12*f,600,MUTED,"end")


def fmt_int(value):
    return f"{value:,}"


def render_figure(spec, *, profile="auto", expanded_modules=(), audit=None, level=2):
    modules=module_order(spec) if level==2 else []
    main=spec["main"]
    decoder=main["kind"]=="decoder"
    if not decoder:
        main={**main,"graph":main_presentation_graph(main,spec["modules"])}
    profiles=available_profiles(spec,modules)
    if profile=="auto":
        profile=("single-compact" if "single-compact" in profiles else
                 "module-grid" if "module-grid" in profiles else "baseline")
    if profile not in profiles:
        raise ValueError(f"Layout profile {profile} does not fit this composition")
    expanded = set(expanded_modules)
    visible = {module["id"] for module in modules}
    if not expanded <= visible:
        raise ValueError("Expanded modules must be present in the overview")
    details={m["id"]:compact_detail(m,3 if m["id"] in expanded else None) for m in modules}
    if profile=="module-grid-main":
        # Use reviewed compact wording when available. The full mechanism
        # view retains the original notes and math.
        details={mid:{**detail,"lines":detail.get("compact_lines",detail.get("lines",[]))}
                 for mid,detail in details.items()}
    graphs={m["id"]:module_graph(m,3 if m["id"] in expanded else m.get("overview_level",2)) for m in modules}
    layout=adaptive_layout(main,graphs,details) if profile=="adaptive" else LAYOUT_PROFILES[profile]
    margin=layout.margin
    key_w=layout.key_width
    pitch=layout.single_module_pitch if len(modules)==1 else layout.module_pitch
    # A full operator expansion needs clearance for its original edge labels.
    full={m["id"] for m in modules if m.get("overview_level")==3}|expanded
    graph_heights={mid:compact_graph_height(graph,max(pitch,68) if mid in full else pitch)
                   for mid,graph in graphs.items()}
    heights={m["id"]:34+graph_heights[m["id"]]+details_height(details[m["id"]])+14 for m in modules}
    gap=layout.panel_gap
    module_h=sum(heights.values())+gap*max(0,len(modules)-1)
    if decoder:
        base_main_h=630 if layout.compact_decoder else 770
    elif (any(node.get("shape")=="sequence" or node.get("wrapper") for node in main["graph"]["nodes"])
          or any(len(group["nodes"])==1 for group in main["graph"].get("groups",[]))):
        base_main_h=graph_height(main["graph"])+32
    else:
        ranks=max(node["rank"] for node in main["graph"]["nodes"])+1
        base_main_h=ranks*layout.main_pitch+56
    card=main.get("schedule_card",{}) if not decoder else {}
    card_h=schedule_card_height(card)
    base_main_h+=card_h
    grid=profile in ("module-grid","module-grid-wide","module-grid-main","module-grid-readable")
    parents=[main["attention"],main["ffn"]] if decoder else main["graph"]["nodes"]
    expanded_ids=set(graphs)
    shared_anchors=[set(parent.get("refs",[])) & expanded_ids for parent in parents]
    columns=module_columns(modules,heights,gap,grid,[refs for refs in shared_anchors if len(refs)>1])
    column_heights=[sum(heights[m["id"]] for m in column)+gap*max(0,len(column)-1)
                    for column in columns]
    # The backbone is a dedicated full-height column. Match the key-module
    # region without inflating an otherwise short backbone merely to stack
    # all expansions below one another.
    body=max(base_main_h,max(column_heights,default=0))
    main_h=body
    natural_graph_heights=graph_heights.copy()
    module_scales={mid:1.08 if grid else 1.0 for mid in graph_heights}
    if grid:
        for i,column in enumerate(columns):
            spare=body-column_heights[i]
            for module in column:
                mid=module["id"]
                extra=min(round(spare*heights[mid]/max(1,column_heights[i])),
                          round(natural_graph_heights[mid]*(.45 if len(column)==1 else .72)))
                graph_heights[mid]+=extra
                heights[mid]+=extra
                module_scales[mid]=min(1.20,max(1.08,graph_heights[mid]/natural_graph_heights[mid]))
            column_heights[i]=sum(heights[m["id"]] for m in column)+gap*max(0,len(column)-1)
    right_h=max(column_heights,default=0)
    scale=max(1.08,min(1.62,main_h/base_main_h)) if modules else 1.0
    base_w=(530 if layout.compact_decoder else 580) if decoder else layout.main_width
    if grid:
        main_w=math.ceil(max(base_w*1.05,key_w*.93))
    else:
        main_w=math.ceil(max(base_w*1.12,key_w*1.05,base_w*min(scale,1.25))) if modules else base_w
    column_gap=gap+8
    column_widths=[key_w]*len(columns)
    if grid and len(columns)==2:
        # A column containing more parallel projections needs additional
        # horizontal space. Transfer width without growing the full canvas.
        def parallel_width(column):
            return max(sum(n["rank"]==rank for n in graphs[m["id"]]["nodes"])
                       for m in column for rank in {n["rank"] for n in graphs[m["id"]]["nodes"]})
        shift=max(-48,min(48,22*(parallel_width(columns[0])-parallel_width(columns[1]))))
        column_widths=[key_w+shift,key_w-shift]
    key_x=margin+main_w+layout.gutter
    column_xs=[key_x+sum(column_widths[:i])+column_gap*i for i in range(len(columns))]
    right_w=sum(column_widths)+column_gap*max(0,len(columns)-1)
    width=key_x+right_w+margin if modules else main_w+2*margin
    top=136 if modules else 121
    # Bound footer space using the visible graph and notes, then draw only
    # the abbreviations encountered while painting.
    anticipated=readable_label(str((main,graphs,details,spec.get("footnote",""))))
    potential_terms={term for term in TERM_DEFINITIONS if re.search(rf"\b{re.escape(term)}\b",anticipated)}
    glossary_size=12 if grid else 10.5
    glossary_width=(width-2*margin)*10.5/glossary_size
    footer_lines=max(1,len(glossary_lines(potential_terms,glossary_width)))
    footnote_height=18 if spec.get("footnote") else 0
    height=top+body+66+footnote_height+16*(footer_lines-1)
    c=FigureCanvas(width,height,audit,main_node_scale=scale)
    title_x=margin+main_w*(158+(580-172)*.48)/580 if decoder else margin+main_w/2
    c.text(title_x,55,spec["title"],min(43,(main_w-30)/max(1,len(spec["title"]))/.56),700,TEAL)
    c.text(title_x,84,spec.get("parameter_summary") or spec.get("subtitle",""),18,600,INK)
    if not decoder and main.get("context"):
        c.text(title_x,105,f"Context (config): {main['context']:,}",14,500,MUTED)
    positions={}
    main_y=top
    y=top+(body-right_h)/2
    if len(modules)==1 and not layout.center_single:
        ref=modules[0]["id"]
        linked_y=None
        if decoder:
            row_tops=decoder_row_tops(layout.compact_decoder)
            sy=main_h/(630 if layout.compact_decoder else 770)
            for key,index,node_height in (("attention",6,48),("ffn",3,45)):
                if ref in main[key].get("refs",[]):
                    linked_y=main_y+(row_tops[index]+node_height/2)*sy
                    break
        else:
            graph=main["graph"]
            linked=[node["id"] for node in graph["nodes"] if ref in node.get("refs",[])]
            if linked:
                region=Box(margin+30,main_y+28,main_w-60,main_h-56-card_h)
                main_boxes=layout_graph(graph,region,node_scale=scale)
                linked_y=sum(main_boxes[node].y+main_boxes[node].h/2 for node in linked)/len(linked)
        if linked_y is not None:
            y=min(top+body-module_h,max(top,linked_y-(module_h+28)/2))
    for i,column in enumerate(columns):
        x=column_xs[i]
        cy=y if len(columns)==1 else top+(body-column_heights[i])/2 if len(column)==1 else top
        for module in column:
            mh=heights[module["id"]]
            positions[module["id"]]=Box(x,cy+28,column_widths[i],mh-28)
            cy+=mh+gap
    lookup={m["id"]:m for m in modules}
    distant_refs={m["id"] for column in columns[1:] for m in column}
    reference_labels={}
    for ref in distant_refs:
        source=next((node for node in main["graph"]["nodes"] if ref in node.get("refs",[])),None) if not decoder else None
        reference_labels[ref]=module_reference_label(lookup[ref],source)
    if audit is not None:
        audit.update(width=width,height=height,main_height=main_h,
                     backbone_height=main_h,natural_backbone_height=base_main_h,
                     module_height=right_h,body_height=body,layout=profile,
                     inset_module=None,inset_box=None,
                     main_width=main_w,module_width=right_w,
                     module_columns=len(columns),
                     module_panel_area=sum(w*h for w,h in zip(column_widths,column_heights)),
                     module_positions={mid:(p.x,p.y,p.w,p.h) for mid,p in positions.items()},
                     composition=composition_kind(spec,modules),
                     body_box=(margin,top,width-2*margin,body),
                     main_box=(margin,top,main_w,main_h),
                     module_box=(key_x,top,right_w,body) if modules else None,
                     module_column_boxes=[(x,top,w,body) for x,w in zip(column_xs,column_widths)])
    c.text(margin+10,top-12,"Model dataflow",18,700,TEAL,"start")
    if modules:
        c.text(key_x,top-12,"Key modules",18,700,MUTED,"start")
    if decoder:
        draw_model(c,main,Box(margin,main_y,main_w,main_h),positions,lookup,compact=layout.compact_decoder,distant_refs=distant_refs)
    else:
        outer=Box(margin+10,main_y+8,main_w-20,main_h-16)
        c.rect(outer.x,outer.y,outer.w,outer.h,"#EEEFEF",INK,1.65,21)
        display_graph=deepcopy(main["graph"])
        if grid:
            for group in display_graph.get("groups",[]):
                ranks=[node["rank"] for node in display_graph["nodes"] if node["id"] in group["nodes"]]
                # Expand the group header across the full column only when
                # every node at its ranks is already inside the group.
                group["span_width"]=all(node["id"] in group["nodes"] or not min(ranks)<=node["rank"]<=max(ranks)
                                        for node in display_graph["nodes"])
        for node in display_graph["nodes"]:
            refs=[ref for ref in node.get("expansion_refs",node.get("refs",[])) if ref in positions]
            if node.get("pattern_rows") and len(refs)==1:
                kind=lookup[refs[0]].get("kind")
                match=next((entry for row in node["pattern_rows"] for entry in row["items"]
                            if entry.get("kind")==kind),None)
                if match is not None:
                    node["expansion_anchor"]={"label":match["label"],"kind":kind}
        boxes=draw_graph(c,display_graph,Box(outer.x+20,outer.y+20,outer.w-40,outer.h-40-card_h),palette("other"),node_scale=scale)
        if card:
            draw_schedule_card(c,card,Box(outer.x+24,outer.y+outer.h-card_h-12,outer.w-48,card_h))
        for node in display_graph["nodes"]:
            refs=[ref for ref in node.get("expansion_refs",node.get("refs",[])) if ref in positions]
            for ref,fraction in zip(refs,expansion_ports(display_graph,node["id"],len(refs))):
                target=positions[ref]
                box=boxes[node["id"]]
                a=box.port("right",fraction)
                if node.get("wrapper") and ref==node["wrapper"]["ref"]:
                    a=(box.x+box.w,box.y+16*min(scale,1.12))
                if node.get("expansion_anchor"):
                    a=(box.x+box.w,box.y+15*scale)
                accent=palette(lookup[ref].get("kind"))[0]
                path=expansion_route(boxes,node["id"],a,outer.x+outer.w,target.y+target.h/2)
                boundary=path[-1]
                if c.audit is not None:
                    c.audit["wires"].append({"panel":"main","points":path})
                if ref in distant_refs:
                    reference_callout(c,path[0],boundary,reference_labels[ref],accent,path)
                else:
                    c.dotted(path+[(target.x,module_target_y(target,boundary[1]))],accent,6.6,1.3)
    for module in modules:
        mid=module["id"]
        c.panel="module:"+mid
        p=positions[mid]
        colors=palette(module.get("kind"))
        accent,_,_=colors
        module_title=module["title"]
        if mid in distant_refs:
            label=reference_labels[mid]
            if label.lower() not in module_title.lower():
                module_title=f"{label} · {module_title}"
        title_room=p.w-12-len(module.get("count",""))*7.5
        c.text(p.x,p.y-9,module_title,min(20,title_room/max(1,len(module_title))/.56),700,accent,"start")
        c.text(p.x+p.w,p.y-10,module.get("count",""),13,600,MUTED,"end")
        c.local_frame(p,accent)
        graph_region=Box(p.x+15,p.y+8,p.w-30,graph_heights[mid])
        c.module_node_scale=module_scales[mid]
        draw_graph(c,graphs[mid],graph_region,colors,node_scale=module_scales[mid])
        c.module_node_scale=1.0
        detail=details[mid]
        if detail:
            dy=graph_region.y+graph_region.h+2
            c.wire([(p.x+15,dy),(p.x+p.w-15,dy)],"#D5DADB",1,False)
            draw_compact_detail(c,detail,Box(p.x+18,dy+5,p.w-36,details_height(detail)),colors)
    fy=top+body+22
    c.wire([(margin,fy),(width-margin,fy)],"#D8DEDE",1,False)
    source=source_footer_label(spec["sources"])
    c.text(margin,fy+18,source,min(11,(width-2*margin)/max(1,len(source))/.56),400,MUTED,"start")
    if spec.get("footnote"):
        c.text(margin,fy+36,spec["footnote"],11,400,MUTED,"start")
    for i,line in enumerate(glossary_lines(c.used_terms,glossary_width)):
        c.text(margin,fy+36+footnote_height+i*16,line,glossary_size,400,MUTED,"start")
    return c.svg()
