"""Canonical hierarchical computation graphs and provenance-preserving views.

An overview is a quotient of an operator graph. Every original node belongs to
exactly one displayed node, and every original edge is retained as an internal
edge or a boundary edge. Display hints cannot create computation dependencies.
"""
from __future__ import annotations

from copy import deepcopy
from collections import defaultdict

from llm_architecture_diagrams.core.schema import SpecError, validate_graph


def tensor(name, *shape):
    return {"name": name, "shape": list(shape)}


def edge_type(edge):
    if edge.get("feedback"):
        return "feedback"
    if edge.get("residual"):
        return "residual"
    return edge.get("kind","data")


def validate_tensors(tensors):
    if not isinstance(tensors,list) or any(
        not isinstance(t,dict) or not isinstance(t.get("name"),str)
        or not isinstance(t.get("shape"),list)
        or any(not ((type(d) is int and d>=0) or (isinstance(d,str) and d))
               for d in t["shape"])
        for t in tensors
    ):
        raise SpecError("Tensor annotations require a name and nonnegative or symbolic dimensions")


def ranks_for(ids, edges):
    parents = {id:[] for id in ids}
    for edge in edges:
        if edge_type(edge) != "feedback":
            parents[edge["to"]].append(edge["from"])
    pending = list(ids)
    ranks = {}
    while pending:
        ready = [id for id in pending if all(parent in ranks for parent in parents[id])]
        if not ready:
            raise SpecError("Unmarked cycle or non-convex contraction in computation graph")
        for id in ready:
            ranks[id] = max((ranks[p]+1 for p in parents[id]),default=0)
            pending.remove(id)
    return ranks


def canonical_graph(graph):
    validate_graph(graph,"canonical graph")
    result = deepcopy(graph)
    result.setdefault("edges",[])
    ids = [node["id"] for node in result["nodes"]]
    used, occurrences = set(), defaultdict(int)
    for edge in result["edges"]:
        base = edge["from"]+"->"+edge["to"]
        occurrences[base] += 1
        id = edge.get("id",base if occurrences[base]==1 else base+"#"+str(occurrences[base]))
        if not isinstance(id,str) or not id or id in used:
            raise SpecError("Canonical edge IDs must be unique")
        used.add(id)
        edge["id"] = id
        edge["kind"] = edge_type(edge)
        if edge["kind"] not in {"data","residual","feedback","state_read","state_write","control"}:
            raise SpecError(f"Unknown canonical edge type {edge['kind']}")
        validate_tensors(edge.get("tensors",[]))
    ranks_for(ids,result["edges"])
    forward = [e for e in result["edges"] if edge_type(e)!="feedback"]
    inputs = result.get("inputs",[id for id in ids if all(e["to"]!=id for e in forward)])
    outputs = result.get("outputs",[id for id in ids if all(e["from"]!=id for e in forward)])
    if not inputs or not outputs or not set(inputs+outputs)<=set(ids):
        raise SpecError("Canonical graph must have valid input and output boundaries")
    forward_reach=set().union(*(reachable(id,forward) for id in inputs))
    if forward_reach!=set(ids) or any(not set(outputs)&reachable(id,forward) for id in ids):
        raise SpecError("Every canonical node must participate in an input-to-output path")
    result.update(inputs=inputs,outputs=outputs)
    for node in result["nodes"]:
        validate_tensors(node.get("inputs",[]))
        validate_tensors(node.get("outputs",[]))
        for contract in node.get("runtime",[]):
            if not isinstance(contract.get("path"),str):
                raise SpecError("Runtime contract needs a module path")
            validate_tensors([{"name":"runtime output","shape":contract["output"]}])
        incoming=[e for e in forward if e["to"]==node["id"]]
        residual=[e for e in incoming if edge_type(e)=="residual" and e.get("tensors")]
        data=[e for e in incoming if edge_type(e)=="data" and e.get("tensors")]
        if residual and data:
            shapes={tuple(t["shape"]) for e in residual+data for t in e["tensors"]}
            if len(shapes)!=1:
                raise SpecError(f"Residual shape mismatch at {node['id']}")
    return result


def reachable(start, edges):
    reached = {start}
    changed = True
    while changed:
        size = len(reached)
        reached.update(e["to"] for e in edges if e["from"] in reached and edge_type(e)!="feedback")
        changed = len(reached)!=size
    return reached


def union_evidence(items):
    seen = []
    for item in items:
        for ref in item.get("evidence",[]):
            if ref not in seen:
                seen.append(ref)
    return seen


def project_graph(graph, abstraction):
    """Contract explicit connected groups, deriving edges and ranks from the graph.

    Forward ports must remain all-to-all reachable within a visual contraction;
    otherwise the summary box could falsely imply a data dependency.
    """
    canonical = canonical_graph(graph)
    original = {n["id"]:n for n in canonical["nodes"]}
    edges = {e["id"]:e for e in canonical["edges"]}
    groups = abstraction.get("groups",[])
    layouts = abstraction.get("node_layout",{})
    edge_layout = abstraction.get("edge_layout",{})
    mapping = {id:id for id in original}
    nodes, assigned, group_ids = {}, set(), set()
    for group in groups:
        members = group["members"]
        id = group["id"]
        if (not members or len(set(members))!=len(members) or not set(members)<=set(original)
                or set(members)&assigned or id in group_ids or (id in original and id not in members)):
            raise SpecError("Abstraction groups must be disjoint, valid canonical nodes")
        if not isinstance(group.get("label"),str) or not group["label"]:
            raise SpecError("Each contraction requires a descriptive label")
        group_ids.add(id)
        assigned.update(members)
        if len(members)>1:
            # Do not hide input/output boundaries inside a local operator group.
            if set(members)&set(canonical["inputs"]+canonical["outputs"]):
                raise SpecError("Cannot contract a graph interface into an operator")
            for region in canonical.get("groups",[]):
                region_nodes=set(region["nodes"])
                if region_nodes.intersection(members) and not set(members)<=region_nodes:
                    raise SpecError("Cannot contract across a repeated layer boundary")
            internal = [e for e in edges.values() if e["from"] in members and e["to"] in members]
            connected = {members[0]}
            for _ in members:
                for edge in internal:
                    if edge["from"] in connected or edge["to"] in connected:
                        connected.update((edge["from"],edge["to"]))
            if len(connected)!=len(members):
                raise SpecError("Cannot contract disconnected operations")
            incoming = [e["to"] for e in edges.values() if e["to"] in members and e["from"] not in members
                        and edge_type(e)!="feedback"]
            outgoing = [e["from"] for e in edges.values() if e["from"] in members and e["to"] not in members
                        and edge_type(e)!="feedback"]
            if any(not set(outgoing)<=reachable(port,internal) for port in incoming):
                raise SpecError("Contraction would invent a boundary data dependency")
            if any(edge_type(e)!="data" for e in internal) and not group.get("sub"):
                raise SpecError("Summarize internal residual, feedback or state operations explicitly")
        for member in members:
            mapping[member] = id
        wrapper=group.get("wrapper")
        refs=list(dict.fromkeys(ref for member in members for ref in original[member].get("refs",[])))
        if wrapper is not None:
            if (not isinstance(wrapper,dict) or set(wrapper)!={"ref","body","contract"}
                    or wrapper["body"] not in members or wrapper["ref"] not in refs
                    or not isinstance(wrapper["contract"],str) or not wrapper["contract"].strip()
                    or group.get("shape",original[wrapper["body"]].get("shape","box"))!="box"
                    or len(members)<2):
                raise SpecError("A wrapper must identify its canonical body, linked mechanism and boundary contract")
        base = deepcopy(original[wrapper["body"] if wrapper else members[0]])
        if len(members)>1:
            for key in ("runtime","inputs","outputs"):
                base.pop(key,None)
        base.update({k:v for k,v in group.items() if k in {"id","label","sub","lane","width","role","shape","kind"}})
        if refs:
            base["refs"]=refs
        if wrapper:
            base["wrapper"]=deepcopy(wrapper)
        base["evidence"] = union_evidence(original[member] for member in members)
        nodes[id] = base
    for id,node in original.items():
        if id not in assigned:
            nodes[id] = deepcopy(node)
    if not set(layouts)<=set(nodes) or not set(edge_layout)<=set(edges):
        raise SpecError("Abstraction layout references an unknown node or edge")
    for id,layout in layouts.items():
        if set(layout)-{"lane","width","role","shape"}:
            raise SpecError("Node layout may change only display properties")
        nodes[id].update(layout)
    for id,node in nodes.items():
        members = [member for member,rep in mapping.items() if rep==id]
        node["canonical_nodes"] = members
        node["internal_edges"] = [eid for eid,e in edges.items()
                                  if mapping[e["from"]]==id==mapping[e["to"]] and len(members)>1]
        node["boundary_inputs"] = [eid for eid,e in edges.items() if mapping[e["to"]]==id!=mapping[e["from"]]]
        node["boundary_outputs"] = [eid for eid,e in edges.items() if mapping[e["from"]]==id!=mapping[e["to"]]]
        node["input_tensors"] = [t for eid in node["boundary_inputs"] for t in edges[eid].get("tensors",[])]
        node["output_tensors"] = [t for eid in node["boundary_outputs"] for t in edges[eid].get("tensors",[])]
    bundled = {}
    for ids in abstraction.get("bundles",[]):
        if len(ids)<2 or len(set(ids))!=len(ids) or not set(ids)<=set(edges) or set(ids)&set(bundled):
            raise SpecError("Invalid boundary edge bundle")
        pairs = {(mapping[edges[i]["from"]],mapping[edges[i]["to"]],edge_type(edges[i])) for i in ids}
        if len(pairs)!=1 or next(iter(pairs))[0]==next(iter(pairs))[1] or next(iter(pairs))[2]!="data":
            raise SpecError("Bundle only data edges crossing the same boundary")
        for id in ids:
            bundled[id] = ids
    projected, consumed = [], set()
    for id,edge in edges.items():
        same_group=mapping[edge["from"]]==mapping[edge["to"]]
        if id in consumed or (same_group and id in nodes[mapping[edge["from"]]]["internal_edges"]):
            continue
        member_ids = bundled.get(id,[id])
        consumed.update(member_ids)
        result = deepcopy(edge)
        result.update({"from":mapping[edge["from"]],"to":mapping[edge["to"]],
                       "canonical_edges":member_ids,
                       "tensors":[t for i in member_ids for t in edges[i].get("tensors",[])],
                       "evidence":union_evidence(edges[i] for i in member_ids)})
        hint = edge_layout.get(id,{})
        if set(hint)-{"from_frac","to_frac","from_port","to_port","route","label"}:
            raise SpecError("Edge layout may change only display properties")
        result.update(hint)
        projected.append(result)
    ranks = ranks_for(list(nodes),projected)
    if groups:
        # Late external inputs (for example shifted training labels) enter near
        # their consumer rather than at the token-input rank after contraction.
        forward=[e for e in projected if edge_type(e)!="feedback"]
        targets={e["to"] for e in forward}
        for id in canonical["inputs"]:
            rep=mapping[id]
            successors=[ranks[e["to"]] for e in forward if e["from"]==rep]
            if original[id]["rank"]>0 and rep not in targets and successors:
                ranks[rep]=min(successors)-1
        for id,node in nodes.items():
            node["rank"] = ranks[id]
    accounted = [eid for node in nodes.values() for eid in node["internal_edges"]]
    accounted += [eid for edge in projected for eid in edge["canonical_edges"]]
    if len(accounted)!=len(edges) or set(accounted)!=set(edges):
        raise SpecError("Abstraction did not preserve every canonical edge")
    result = {
        "nodes":list(nodes.values()),"edges":projected,
        "inputs":[mapping[i] for i in canonical["inputs"]],
        "outputs":[mapping[i] for i in canonical["outputs"]],
        "canonical_partition":mapping,
    }
    if canonical.get("groups"):
        result["groups"] = [
            {**group,"nodes":list(dict.fromkeys(mapping[i] for i in group["nodes"]))}
            for group in canonical["groups"]
        ]
    if canonical.get("spine"):
        result["spine"]=list(dict.fromkeys(mapping[i] for i in canonical["spine"]))
        result["spine_lane"]=canonical.get("spine_lane",.5)
    validate_graph(result,"derived view")
    return result


def module_graph(module, level=2):
    def attach_states(view):
        partition=view.get("canonical_partition",{})
        view["state_ports"]=[
            {**deepcopy(state),"canonical_node":state["node"],"node":partition.get(state["node"],state["node"])}
            for state in module.get("states",[])
        ]
        return view
    if level==3:
        return attach_states(canonical_graph(module["graph"]))
    if level==2:
        return attach_states(project_graph(module["graph"],module.get("abstraction",{})))
    if level!=1:
        raise SpecError("Graph level must be 1, 2 or 3")
    graph = canonical_graph(module["graph"])
    internal = [n["id"] for n in graph["nodes"] if n["id"] not in graph["inputs"]+graph["outputs"]]
    if not internal:
        return attach_states(graph)
    # A module with disjoint ports may require retaining its L2 graph even at L1.
    if any(n["id"]=="__module__" for n in graph["nodes"]):
        raise SpecError("Reserved node ID __module__")
    try:
        return attach_states(project_graph(graph,{"groups":[{
            "id":"__module__","members":internal,"label":module["title"],
            "sub":module.get("count","") or "Internal dataflow","lane":.5,"width":.75,"role":"key",
        }]}))
    except SpecError:
        return module_graph(module,2)


def decoder_graph(main):
    """Materialize the standard pre-norm decoder shorthand as a graph."""
    hidden,vocab = main["hidden"],main["vocab"]
    labels = [
        ("tokens","Token IDs [B, T]"),("embed","Token embedding"),("norm1","RMSNorm"),
        ("attention",main["attention"]["label"]),("sum1","+"),("norm2","RMSNorm"),
        ("ffn",main["ffn"]["label"]),("sum2","+"),("final","Final RMSNorm"),
        ("head","LM head"),("logits",f"Logits  [B, T, {vocab:,}]"),
    ]
    nodes = []
    for rank,(id,label) in enumerate(labels):
        if main.get("token_symbol")=="1":
            label=label.replace("[B, T","[B, 1")
        node = {"id":id,"label":label,"rank":rank,"lane":.5,"width":.68,
                "evidence":main.get(id,{}).get("evidence",main.get("evidence",[]))}
        if id=="logits":
            node["shape"] = "text"
        if id=="head" and main.get("tied_embeddings"):
            node["sub"] = "Tied to token embedding"
        if id in {"sum1","sum2"}:
            node["shape"] = "op"
        if id in {"attention","ffn"}:
            node.update({k:v for k,v in main[id].items() if k in {"sub","kind","refs"}})
            node["role"] = "strong" if id=="attention" else "key"
        nodes.append(node)
    edges = []
    for a,b in zip(nodes,nodes[1:]):
        value = tensor("token_ids","B","T") if a["id"]=="tokens" else tensor(
            "logits" if a["id"]=="head" else "hidden","B","T",vocab if a["id"]=="head" else hidden)
        edges.append({"from":a["id"],"to":b["id"],"tensors":[value],"evidence":main.get("evidence",[])})
    for source,target in (("embed","sum1"),("sum1","sum2")):
        edges.append({"from":source,"to":target,"residual":True,
                      "tensors":[tensor("residual","B","T",hidden)],
                      "route":"right","from_port":"top","to_port":"right",
                      "evidence":main.get("evidence",[])})
    group={"nodes":["norm1","attention","sum1","norm2","ffn","sum2"],
           "label":f"{main['layers']} independent layers","repeat":main["layers"],
           "parameter_sharing":False}
    if main.get("layer_pattern"):
        pattern=main["layer_pattern"]
        group["label_right"]=f"{pattern['repeats']} × ("+" + ".join(
            f"{run['count']} {run['label']}" for run in pattern["runs"])+")"
    return canonical_graph({
        "nodes":nodes,"edges":edges,"inputs":["tokens"],"outputs":["logits"],
        "groups":[group],
    })


def main_graph(main, level=3):
    """Keep the complete backbone for execution and derive its display on demand."""
    graph=decoder_graph(main) if main["kind"]=="decoder" else canonical_graph(main["graph"])
    if level not in (2,3):
        raise SpecError("Main graph level must be 2 or 3")
    if level==2 and main.get("abstraction"):
        return project_graph(graph,main["abstraction"])
    return graph


def execution_schedule(main):
    if "execution" in main:
        return deepcopy(main["execution"])
    if main["kind"]=="decoder":
        return {"unit":"decoder layer","independent_parameter_layers":main["layers"],
                "executed_layers":main["layers"],"motif":main.get("layer_pattern"),
                "parameter_sharing":False,
                "embedding_head_shared":main.get("tied_embeddings")}
    return {"unit":"unspecified","independent_parameter_layers":None,"executed_layers":None}


def architecture_ir(spec):
    """Export a single source graph per scope and derived hierarchy with lineage."""
    result = {
        "ir_version":1,"title":spec["title"],"sources":deepcopy(spec["sources"]),
        "main":main_graph(spec["main"]),"execution":execution_schedule(spec["main"]),
        "training":deepcopy(spec["main"].get("training")),
        "modules":[{
            "id":m["id"],"title":m["title"],"kind":m.get("kind"),
            "graph":module_graph(m,m.get("available_level",3)),
            "available_level":m.get("available_level",3),
            "evidence_scope":m.get("evidence_scope"),"evidence":deepcopy(m.get("evidence",[])),
            "claims":deepcopy(m.get("claims",[])),
            "abstraction":deepcopy(m.get("abstraction",{})),
            "views":{"L1":module_graph(m,1),"L2":module_graph(m,2)},
            "states":deepcopy(m.get("states",[])),"cost":deepcopy(m.get("cost")),
            "execution":deepcopy(m.get("execution")),"runtime_path":m.get("runtime_path"),
            "operator_detail":deepcopy(m.get("detail")),
            "learning_detail":deepcopy(m.get("learning_detail")),
            "detail_anchor":m.get("detail_anchor"),
            "learning_illustration":deepcopy(m.get("learning_illustration")),
        } for m in spec["modules"]],
    }
    if spec.get("coverage"):
        result["coverage"]=spec["coverage"]
    if spec.get("evidence_contract"):
        result["evidence_contract"]=deepcopy(spec["evidence_contract"])
    if spec["main"].get("abstraction"):
        result["main_abstraction"]=deepcopy(spec["main"]["abstraction"])
        result["main_display"]=main_graph(spec["main"],2)
    if spec.get("learning_scopes"):
        result["learning_scopes"]=deepcopy(spec["learning_scopes"])
    return result
