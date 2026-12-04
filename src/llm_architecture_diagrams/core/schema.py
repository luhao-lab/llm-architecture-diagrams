"""Structural validation for the versioned architecture specification."""
from __future__ import annotations


class SpecError(ValueError):
    """The architecture specification violates a semantic or graph contract."""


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
    schedule=main.get("execution",{})
    if "execution_order" in schedule:
        order=schedule["execution_order"]
        count=schedule.get("independent_parameter_layers")
        if (type(count) is not int or count<1 or not isinstance(order,list)
                or len(order)!=schedule.get("executed_layers")
                or any(type(i) is not int or not 0<=i<count for i in order)
                or set(order)!=set(range(count))):
            raise SpecError("Execution order must visit every independent parameter layer and match execution depth")
        if "cache_slots" in schedule:
            slots=schedule["cache_slots"]
            if (not isinstance(slots,list) or len(slots)!=len(order)
                    or any(type(i) is not int for i in slots) or set(slots)!=set(range(len(order)))):
                raise SpecError("Independent execution cache slots must cover every visit exactly once")
    from llm_architecture_diagrams.core.semantic_graph import main_graph, module_graph, validate_tensors
    main_graph(main)
    if main.get("abstraction"):
        if main["kind"]!="graph":
            raise SpecError("Backbone abstraction requires an explicit canonical graph")
        projected=main_graph(main,2)
        if any(ref not in ids for node in projected["nodes"] for ref in node.get("refs",[])):
            raise SpecError("Backbone abstraction references an unknown module")
    from llm_architecture_diagrams.core.semantic_graph import canonical_graph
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
            from llm_architecture_diagrams.rendering.primitives import validate_illustration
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
            if state.get("group_rounding","floor") not in {"floor","ceil"}:
                raise SpecError(f"{m['id']}: invalid group rounding")
            if "access" in state and (set(state["access"])!={"train","prefill","decode"}
                    or any(mode not in {"off","write","read","read_update","unknown"} for mode in state["access"].values())):
                raise SpecError(f"{m['id']}: invalid execution-stage state access")
    return spec
