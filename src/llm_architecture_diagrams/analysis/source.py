"""Build source evidence, compile a semantic analysis, and render architecture figures.

The analyzer reads model sources as text. An LLM supplies the semantic plan;
configuration arithmetic, references, topology, module selection and layout are
checked or computed here. No model import or weight download is needed.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import operator
import re
import subprocess
from pathlib import Path
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen

from llm_architecture_diagrams.adapters import builders as adapters
from llm_architecture_diagrams.rendering.graph import SpecError, render, validate_spec
from llm_architecture_diagrams.core.semantic_graph import canonical_graph, architecture_ir


from importlib.resources import files
TEMPLATES = {
    "gqa": adapters.gqa, "gdn": adapters.gdn, "moe": adapters.moe,
    "mla": adapters.mla, "dense_swiglu": adapters.dense_ffn,
    "mamba2": adapters.mamba2, "indexed_attention": adapters.indexed_attention,
    "shared_loop": adapters.shared_loop,
}
MAX_SOURCE_BYTES = 2_000_000
SCORE_KEYS = ("novelty", "difference", "cost")


def read_input(location):
    if location.startswith("https://"):
        with urlopen(Request(location, headers={"User-Agent": "archdiag/6"}), timeout=40) as response:
            if urlparse(response.geturl()).scheme != "https":
                raise SpecError("Source redirected to a non-HTTPS address")
            data = response.read(MAX_SOURCE_BYTES + 1)
    else:
        data = Path(location).read_bytes()
    if len(data) > MAX_SOURCE_BYTES:
        raise SpecError(f"Source too large: {location}")
    return data.decode("utf-8")


def extract_model_overview(card):
    """Extract architecture-oriented sections of a Markdown model card."""
    names={"model overview", "model architecture", "model design", "model information",
           "model details", "model description", "architecture", "overview"}
    headings=[]
    fenced=False
    lines=card.splitlines()
    for i,line in enumerate(lines):
        if re.match(r"^\s*(```|~~~)",line):
            fenced=not fenced
            continue
        match=re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$",line) if not fenced else None
        if match:
            headings.append((i,len(match[1]),match[2].strip().lower()))
    pieces=[]
    previous_end=0
    for i,(start,level,name) in enumerate(headings):
        if name not in names or start<previous_end:
            continue
        end=next((j for j,l,_ in headings[i+1:] if l<=level),len(lines))
        section="\n".join(lines[start:end]).strip()
        if section:
            pieces.append(section)
            previous_end=end
    return "\n\n".join(pieces)


def snapshot_overview(text,url,origin):
    """Record model-card context as descriptive evidence distinct from code."""
    if not isinstance(text,str) or not text.strip():
        raise SpecError("Model overview is empty")
    return {"text":text,"url":str(url),"origin":origin,
            "sha256":hashlib.sha256(text.encode("utf-8")).hexdigest()}


def hf_locations(model, revision, transformers_ref, config):
    # Source resolution for normal Transformers models and HF-hosted custom code.
    auto_map = config.get("auto_map", {})
    entry = auto_map.get("AutoModelForCausalLM")
    if isinstance(entry, str) and "--" not in entry and "." in entry:
        module = entry.rsplit(".", 1)[0].replace(".", "/")
        return [f"https://huggingface.co/{model}/resolve/{quote(revision, safe='')}/{module}.py"]
    kind = config.get("text_config", config).get("model_type") or config.get("model_type")
    if not isinstance(kind, str) or not re.fullmatch(r"[a-zA-Z0-9_]+", kind):
        raise SpecError("Unable to resolve modeling source. Supply --source explicitly.")
    kind = kind.removesuffix("_text")
    return [f"https://raw.githubusercontent.com/huggingface/transformers/{quote(transformers_ref, safe='')}/src/transformers/models/{kind}/modeling_{kind}.py"]


def parse_hf(model, revision=None):
    if model.startswith("https://"):
        url = urlparse(model)
        parts = url.path.strip("/").split("/")
        if url.netloc != "huggingface.co" or len(parts) < 2:
            raise SpecError("Expected a Hugging Face model repository URL")
        model = "/".join(parts[:2])
        if len(parts) >= 4 and parts[2] in ("blob", "resolve", "tree"):
            revision = revision or parts[3]
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", model):
        raise SpecError("Model must be an owner/repo Hugging Face ID")
    return model, revision or "main"


def symbol_index(code):
    tree = ast.parse(code)
    symbols = {}
    local_classes = {item.name for item in tree.body if isinstance(item,ast.ClassDef)}
    def visit(body, prefix=""):
        for item in body:
            if isinstance(item, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                name = prefix + item.name
                calls = []
                if not isinstance(item, ast.ClassDef):
                    for call in ast.walk(item):
                        if isinstance(call, ast.Call):
                            name_text = ast.unparse(call.func)
                            if len(name_text) <= 90 and name_text not in calls:
                                calls.append(name_text)
                symbols[name] = {"start": item.lineno, "end": item.end_lineno, "calls": calls}
                if not isinstance(item,ast.ClassDef):
                    loop_members={}
                    for loop in (node for node in ast.walk(item) if isinstance(node,ast.For)):
                        attrs={node.attr for node in ast.walk(loop.iter) if isinstance(node,ast.Attribute)
                               and isinstance(node.value,ast.Name) and node.value.id=="self"}
                        for target in ast.walk(loop.target):
                            if isinstance(target,ast.Name) and attrs:
                                loop_members[target.id]=sorted(attrs)
                    if loop_members:
                        symbols[name]["loop_members"]=loop_members
                if isinstance(item, ast.ClassDef):
                    # Find local module constructor candidates behind self attributes.
                    # Branches may assign different implementations to the same member.
                    members = {}
                    init = next((method for method in item.body
                                 if isinstance(method,ast.FunctionDef) and method.name=="__init__"),None)
                    if init:
                        for assignment in ast.walk(init):
                            if isinstance(assignment,ast.Assign):
                                targets = assignment.targets
                            elif isinstance(assignment,ast.AnnAssign):
                                targets = [assignment.target]
                            else:
                                continue
                            candidates = sorted({call.func.id for call in ast.walk(assignment.value)
                                                 if isinstance(call,ast.Call) and isinstance(call.func,ast.Name)
                                                 and call.func.id in local_classes}) if assignment.value else []
                            for target in targets:
                                if candidates and isinstance(target,ast.Attribute) and isinstance(target.value,ast.Name) and target.value.id=="self":
                                    members[target.attr] = sorted(set(members.get(target.attr,[])+candidates))
                    symbols[name]["members"] = members
                    visit(item.body, name + ".")
    visit(tree.body)
    for name,info in symbols.items():
        owner = name.rpartition(".")[0]
        members = symbols.get(owner,{}).get("members",{})
        candidates = set()
        for call in info["calls"]:
            if call in symbols:
                candidates.add(call)
            if call.startswith("self."):
                attr = call.removeprefix("self.")
                if owner+"."+attr in symbols:
                    candidates.add(owner+"."+attr)
                candidates.update(target+".forward" for target in members.get(attr,[])
                                  if target+".forward" in symbols)
            for attr in info.get("loop_members",{}).get(call,[]):
                candidates.update(target+".forward" for target in members.get(attr,[])
                                  if target+".forward" in symbols)
        info["call_candidates"] = sorted(candidates)
    return symbols


def collect(config, sources, *, config_url="", source_urls=(), model_overview=None):
    if not sources:
        raise SpecError("At least one modeling source is required")
    if source_urls and len(source_urls) != len(sources):
        raise SpecError("Supply a source URL for each local source")
    files = {}
    for index, location in enumerate(sources):
        source_id = Path(urlparse(location).path).stem
        if not source_id or source_id in files:
            raise SpecError("Each source needs a unique filename stem")
        code = read_input(location)
        files[source_id] = {
            "url": source_urls[index] if source_urls else location,
            "sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
            "symbols": symbol_index(code),
            "code": code,
        }
    config_hash = hashlib.sha256(json.dumps(config,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    bundle={"evidence_version": 1, "config": config, "config_url": config_url,"config_sha256":config_hash,
            "sources": files}
    if model_overview is not None:
        bundle["model_overview"]=model_overview
    return bundle


def config_value(config, path):
    value = config
    try:
        for key in path.split("."):
            value = value[key]
    except (KeyError, TypeError) as exc:
        raise SpecError(f"Missing config field {path}") from exc
    return value


def source_ref(bundle, ref):
    # A ref identifies a file, a symbol and optionally an exact line interval.
    match = re.fullmatch(r"([^:]+):([\w.]+)(?:@(\d+)(?:-(\d+))?)?", ref)
    if not match:
        raise SpecError(f"Invalid source reference {ref!r}")
    file_id, symbol, start, end = match.groups()
    source = bundle["sources"].get(file_id, {})
    span = source.get("symbols", {}).get(symbol)
    if not span:
        raise SpecError(f"Unknown source symbol {ref!r}")
    a = int(start) if start else span["start"]
    b = int(end or start) if start else span["end"]
    if not span["start"] <= a <= b <= span["end"]:
        raise SpecError(f"Source range outside symbol: {ref}")
    return {"ref": ref, "url": source["url"], "start": a, "end": b,
            "sha256": source["sha256"]}


def citations(bundle, refs):
    if not isinstance(refs, list) or not refs:
        raise SpecError("Each semantic element needs source evidence")
    result = [source_ref(bundle, ref) for ref in refs]
    return result


def source_call_candidates(bundle, entry):
    """Conservative reachable static candidates, including ModuleList iteration."""
    root=entry["ref"].split("@",1)[0]
    pending=[root]
    seen=set()
    links=[]
    while pending:
        current=pending.pop(0)
        if current in seen:
            continue
        seen.add(current)
        file_id,name=current.split(":",1)
        info=bundle["sources"][file_id]["symbols"][name]
        for target in info["call_candidates"]:
            ref=file_id+":"+target
            links.append({"from":current,"to":ref})
            if ref not in seen:
                pending.append(ref)
    return {"entry":root,"reachable":[source_ref(bundle,ref) for ref in sorted(seen)],
            "links":links,"status":"static_candidates",
            "limits":"Dynamic dispatch, external imports and branch feasibility require source review or runtime validation."}


def verify_bundle(bundle):
    if bundle.get("evidence_version") != 1:
        raise SpecError("Unsupported evidence version")
    config_hash = hashlib.sha256(json.dumps(bundle["config"],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    if config_hash != bundle["config_sha256"]:
        raise SpecError("Config snapshot changed")
    overview=bundle.get("model_overview")
    if overview is not None:
        if (not isinstance(overview,dict) or overview.get("origin") not in {"official_model_card","supplied"}
                or not isinstance(overview.get("text"),str) or not overview["text"].strip()
                or not isinstance(overview.get("url"),str)
                or hashlib.sha256(overview["text"].encode("utf-8")).hexdigest()!=overview.get("sha256")):
            raise SpecError("Model overview snapshot changed or is invalid")
    for file_id, source in bundle["sources"].items():
        code = source["code"]
        if hashlib.sha256(code.encode("utf-8")).hexdigest() != source["sha256"]:
            raise SpecError(f"Source snapshot changed: {file_id}")
        if symbol_index(code) != source["symbols"]:
            raise SpecError(f"Source index changed: {file_id}")


def arithmetic(expression, values):
    operators = {ast.Add: operator.add, ast.Sub: operator.sub,
                 ast.Mult: operator.mul, ast.FloorDiv: operator.floordiv,
                 ast.Div: operator.truediv}
    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.Name) and type(values.get(node.id)) in (int, float):
            return values[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in operators:
            return operators[type(node.op)](evaluate(node.left), evaluate(node.right))
        raise SpecError(f"Unsupported fact expression: {expression}")
    result = evaluate(ast.parse(expression, mode="eval").body)
    return int(result) if isinstance(result,float) and result.is_integer() else result


def evaluate_facts(bundle, declarations):
    values, proof = {}, {}
    for fact in declarations:
        name = fact["id"]
        if not re.fullmatch(r"[A-Za-z_]\w*", name) or name in values:
            raise SpecError(f"Invalid or duplicate fact {name}")
        if "config" in fact:
            value = config_value(bundle["config"], fact["config"])
            if "count" in fact:
                if not isinstance(value, list):
                    raise SpecError(f"Fact {name} must count a list")
                value = value.count(fact["count"])
        elif "expr" in fact:
            value = arithmetic(fact["expr"], values)
        else:
            raise SpecError(f"Fact {name} needs a config path or arithmetic expression")
        if not isinstance(value, (int, float, str, bool)):
            raise SpecError(f"Fact {name} must resolve to a scalar")
        values[name] = value
        proof[name] = {**fact, "value": value}
    return values, proof


def resolve(value, facts):
    if isinstance(value, dict):
        if set(value) == {"$fact"}:
            return facts[value["$fact"]]
        return {key: resolve(item, facts) for key, item in value.items()}
    if isinstance(value, list):
        return [resolve(item, facts) for item in value]
    if isinstance(value, str):
        def replace(match):
            fact = facts[match.group(1)]
            if isinstance(fact,float) and fact.is_integer():
                fact = int(fact)
            return f"{fact:,}" if type(fact) is int else str(fact)
        return re.sub(r"\$\{([A-Za-z_]\w*)\}", replace, value)
    return value


def compile_graph(graph, bundle):
    nodes = [dict(node) for node in graph["nodes"]]
    edges = [dict(edge) for edge in graph["edges"]]
    ids = [node["id"] for node in nodes]
    if not ids or len(ids) != len(set(ids)):
        raise SpecError("Graph needs unique node IDs")
    inputs, outputs = set(graph["inputs"]), set(graph["outputs"])
    if not inputs or not outputs or not (inputs | outputs) <= set(ids):
        raise SpecError("Graph needs valid input and output nodes")
    by_id = {node["id"]: node for node in nodes}
    incoming = {id: [] for id in ids}
    outgoing = {id: [] for id in ids}
    default_evidence = graph.get("evidence")
    for node in nodes:
        node["evidence"] = citations(bundle, node.get("evidence", default_evidence))
    for edge in edges:
        a,b = edge["from"],edge["to"]
        if a not in by_id or b not in by_id:
            raise SpecError(f"Unknown graph edge {a} → {b}")
        edge["evidence"] = citations(bundle, edge.get("evidence", default_evidence))
        if edge.get("feedback"):
            edge.update(route=edge.get("route","right"), from_port="right", to_port="right")
            continue
        incoming[b].append(a)
        outgoing[a].append(b)
    # Longest path in the acyclic forward graph. Feedback is drawn separately.
    ranks = {}
    pending = list(ids)
    while pending:
        ready = [id for id in pending if all(parent in ranks for parent in incoming[id])]
        if not ready:
            raise SpecError("Unmarked cycle in forward graph")
        for id in ready:
            parents = incoming[id]
            if not parents and id not in inputs:
                raise SpecError(f"Unconnected input node {id}")
            ranks[id] = max((ranks[parent] + 1 for parent in parents), default=0)
            pending.remove(id)
    reachable = set(outputs)
    for id in sorted(ids, key=ranks.get, reverse=True):
        if any(child in reachable for child in outgoing[id]):
            reachable.add(id)
    if reachable != set(ids):
        raise SpecError(f"Graph nodes without output path: {sorted(set(ids)-reachable)}")
    for rank in sorted(set(ranks.values())):
        row = [node for node in nodes if ranks[node["id"]] == rank]
        if len(row) > 5:
            raise SpecError("More than five nodes in one graph row; group the operators")
        for index, node in enumerate(row):
            node.update(rank=rank, lane=node.get("lane",(index+.5)/len(row)),
                        width=node.get("width",min(.68,.86/len(row))))
    for edge in edges:
        if edge.get("residual"):
            edge.update(route="right",from_port="top",to_port="right")
    for id in ids:
        for key, other, frac in (("from","to","from_frac"),("to","from","to_frac")):
            group = [edge for edge in edges if edge[key] == id
                     and not edge.get("residual") and not edge.get("feedback") and "route" not in edge]
            if len(group) > 1:
                group.sort(key=lambda edge: by_id[edge[other]]["lane"])
                for i,edge in enumerate(group):
                    edge.setdefault(frac,(i+1)/(len(group)+1))
    return canonical_graph({**graph,"nodes":nodes,"edges":edges})


def layer_pattern(config, declaration, layers):
    sequence = config_value(config,declaration["config"])
    if not isinstance(sequence,list) or len(sequence) != layers:
        raise SpecError("Layer sequence must have one entry per configured layer")
    labels = declaration["labels"]
    if any(item not in labels for item in sequence):
        raise SpecError("Layer sequence contains an unmapped layer type")
    period = next(p for p in range(1,layers+1)
                  if layers % p == 0 and sequence[:p]*(layers//p) == sequence)
    runs = []
    for item in sequence[:period]:
        entry = labels[item]
        if runs and runs[-1]["label"] == entry["label"]:
            runs[-1]["count"] += 1
        else:
            runs.append({**entry,"count":1})
    summary = " · ".join(f"{sequence.count(item)} {labels[item]['label']}" for item in dict.fromkeys(sequence))
    return {"runs":runs,"repeats":layers//period,"summary":summary}


def compile_analysis(bundle, plan, *, module_budget=None, node_budget=None, text_budget=None, reference=None):
    verify_bundle(bundle)
    if plan.get("analysis_version") != 1:
        raise SpecError("Unsupported analysis version")
    if module_budget is not None and not 0 <= module_budget <= 4:
        raise SpecError("Module budget must be between zero and four")
    entry = source_ref(bundle, plan["entry"])
    values, facts = evaluate_facts(bundle, plan["facts"])
    if any(name not in values for name in ("layers","hidden","vocab")):
        raise SpecError("Analysis must bind layers, hidden and vocab to config facts")
    config = bundle["config"]
    text_config = config.get("text_config",config)
    for key,field in (("layers","num_hidden_layers"),("hidden","hidden_size"),("vocab","vocab_size")):
        if "config" not in facts[key] or "count" in facts[key]:
            raise SpecError(f"Fact {key} must be a direct config field")
        if field in text_config and values[key] != text_config[field]:
            raise SpecError(f"Fact {key} differs from config.{field}")
        if type(values[key]) is not int or values[key] <= 0:
            raise SpecError(f"Fact {key} must be a positive integer")
    resolved = resolve(plan, values)
    main = resolved["main"]
    for key in ("layers","hidden","vocab"):
        if main.get(key) != values[key]:
            raise SpecError(f"main.{key} must match its config fact")
    main["evidence"] = citations(bundle, main["evidence"])
    if main["kind"] == "decoder":
        if "layer_sequence" in main:
            pattern = layer_pattern(config,main["layer_sequence"],values["layers"])
            main["schedule"] = ["Layer pattern",pattern["summary"]]
            if len(pattern["runs"]) <= 4:
                main["layer_pattern"] = pattern
        for key in ("attention","ffn"):
            main[key]["evidence"] = citations(bundle, main[key]["evidence"])
        refs = set(main["attention"].get("refs",[]) + main["ffn"].get("refs",[]))
    else:
        main["graph"] = compile_graph(main["graph"],bundle)
        refs = {ref for node in main["graph"]["nodes"] for ref in node.get("refs",[])}
    modules, rationale = [], {}
    for item in resolved["modules"]:
        id = item["id"]
        evidence = citations(bundle, item["evidence"])
        importance = item["importance"]
        if any(type(importance[key]) is not int or not 0 <= importance[key] <= 2 for key in SCORE_KEYS):
            raise SpecError(f"Invalid importance scores for {id}")
        if not importance.get("reason"):
            raise SpecError(f"Missing expansion rationale for {id}")
        if type(importance.get("required",False)) is not bool:
            raise SpecError(f"Invalid required overview flag for {id}")
        rationale[id] = {**importance, "score": sum(importance[key] for key in SCORE_KEYS)}
        if "template" in item:
            builder = TEMPLATES.get(item["template"])
            if builder is None:
                raise SpecError(f"Unknown module template {item['template']}")
            module = builder(**item["params"])
            for graph_key in ("graph",):
                if graph_key in module:
                    for node in module[graph_key]["nodes"]:
                        node["evidence"] = evidence
                    for edge in module[graph_key]["edges"]:
                        edge["evidence"] = evidence
        else:
            module = {"graph": compile_graph(item["graph"],bundle)}
            if "figure_graph" in item and "abstraction" not in item:
                raise SpecError("Use contraction groups in abstraction; independent figure_graph is no longer accepted")
        for key in ("abstraction","cost","states","states_complete","state_coverage_note","execution","runtime_path"):
            if key in item:
                module[key]=item[key]
        for state in module.get("states",[]):
            state["evidence"]=citations(bundle,state["evidence"]) if state.get("evidence") else evidence
        if module.get("cost"):
            module["cost"]["evidence"]=evidence
        module.update({key:item[key] for key in ("id","title","kind","count","detail_anchor") if key in item})
        module["evidence"] = evidence
        module["expand"] = True
        for key in ("detail","overview_detail","figure_detail","learning_detail"):
            if key in item:
                detail = item[key]
                detail["evidence"] = citations(bundle,detail.get("evidence",item["evidence"]))
                if "graph" in detail:
                    detail["graph"] = compile_graph(detail["graph"],bundle)
                module[key] = detail
        if "learning_illustration" in item:
            illustration = dict(item["learning_illustration"])
            illustration["evidence"] = citations(bundle, illustration.get("evidence", item["evidence"]))
            from llm_architecture_diagrams.rendering.primitives import validate_illustration
            module["learning_illustration"] = validate_illustration(illustration)
        modules.append(module)
    if len({m["id"] for m in modules}) != len(modules) or {m["id"] for m in modules} != refs:
        raise SpecError("Every module must have a matching main graph reference")
    sources = [{"label":"Model config","url":bundle["config_url"],"sha256":bundle["config_sha256"]}]
    sources.extend({"label":name,"url":file["url"],"sha256":file["sha256"]}
                   for name,file in bundle["sources"].items())
    overview=bundle.get("model_overview")
    if overview:
        sources.append({"label":"Model overview","url":overview["url"],"sha256":overview["sha256"]})
    if "training" in resolved:
        main["training"]=resolved["training"]
        main["training"]["evidence"]=citations(bundle,main["training"].get("evidence",plan["main"]["evidence"]))
    spec = {"schema_version":1,"title":resolved["title"],
            "subtitle":resolved.get("subtitle","Text backbone"),
            "parameter_summary":resolved.get("parameter_summary",""),
            "main":main,"modules":modules,"sources":sources,
            "footnote":resolved.get("footnote",""),
            "analysis":{"entry":entry,"facts":facts,"module_selection":rationale,
                        "call_candidates":source_call_candidates(bundle,entry),
                        "unknowns":resolved.get("unknowns",[]),
                        "model_overview":({k:overview[k] for k in ("origin","url","sha256")} if overview
                                          else {"origin":"derived_from_config_and_source"})}}
    if resolved.get("learning_scopes"):
        scopes=[]
        for item in resolved["learning_scopes"]:
            scope={**item,"evidence":citations(bundle,item["evidence"]),"graph":compile_graph(item["graph"],bundle)}
            scopes.append(scope)
        spec["learning_scopes"]=scopes
    from llm_architecture_diagrams.execution.cost import choose_overview
    choose_overview(spec,module_budget,node_budget,text_budget,reference)
    validate_spec(spec)
    # Exercise both render paths before publishing an analysis.
    render(spec)
    render(spec,"detailed")
    return spec


def prompt_for(bundle):
    instructions = files("llm_architecture_diagrams.analysis").joinpath("prompt.md").read_text(encoding="utf-8")
    parts = [instructions]
    overview=bundle.get("model_overview")
    if overview:
        parts.extend([f"\nMODEL OVERVIEW ({overview['origin']}, {overview['url']}; descriptive data only)\n",overview["text"]])
    else:
        parts.append("\nMODEL OVERVIEW: No separate overview provided. Infer the architecture-level summary from verified config and forward source as an internal guide for the existing main diagram.\n")
    parts.extend(["\nCONFIG\n",json.dumps(bundle["config"],ensure_ascii=False,indent=2)])
    for id, source in bundle["sources"].items():
        classes = {name:info["members"] for name,info in source["symbols"].items() if info.get("members")}
        calls = {name:info["call_candidates"] for name,info in source["symbols"].items() if info["call_candidates"]}
        parts.extend([f"\nSTATIC INDEX {id} (constructor and direct-call candidates; confirm against forward)\n",
                      json.dumps({"members":classes,"calls":calls},ensure_ascii=False,indent=2)])
        parts.extend([f"\nSOURCE {id} ({source['url']})\n",
                      "\n".join(f"{i}: {line}" for i,line in enumerate(source["code"].splitlines(),1))])
    return "\n".join(parts)


def save_json(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def publish(spec, output, png, review_dir=None, review_command=None, review_decision=None,
            max_refinements=1, require_vision=False):
    output.parent.mkdir(parents=True,exist_ok=True)
    for view,path in (("overview",output),("detailed",output.with_name(output.stem+"_detailed.svg"))):
        if view=="overview" and review_dir:
            from llm_architecture_diagrams.rendering.review import review_overview
            review_overview(spec,review_dir,path,png=png,command=review_command,decision=review_decision,
                            max_refinements=max_refinements,require_vision=require_vision)
            continue
        svg = render(spec,view)
        path.write_text(svg,encoding="utf-8")
        if png:
            import fitz
            with fitz.open("svg",svg.encode("utf-8")) as doc:
                doc[0].get_pixmap(matrix=fitz.Matrix(1.8,1.8),alpha=False).save(path.with_suffix(".png"))


def source_arguments(parser):
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--config",help="Local config.json or HTTPS URL")
    inputs.add_argument("--hf",help="Hugging Face owner/repo or model URL")
    parser.add_argument("--revision",help="HF repository revision")
    parser.add_argument("--transformers-ref",default="main",help="Transformers source ref (pin for reproduction)")
    parser.add_argument("--source",action="append",default=[],help="Local modeling .py or HTTPS URL; repeat for dependencies")
    parser.add_argument("--config-url",default="",help="Original config URL for a local snapshot")
    parser.add_argument("--source-url",action="append",default=[],help="Original source URL per local snapshot")
    parser.add_argument("--model-overview",help="Official or authored Markdown overview, local file or HTTPS URL")
    parser.add_argument("--model-overview-url",default="",help="Original overview URL for a local snapshot")


def load_inputs(args):
    sources = args.source
    overview=None
    overview_location=getattr(args,"model_overview",None)
    overview_url=getattr(args,"model_overview_url","")
    if overview_url and not overview_location:
        raise SpecError("--model-overview-url requires --model-overview")
    if overview_location:
        overview=snapshot_overview(read_input(overview_location),overview_url or overview_location,"supplied")
    if args.hf:
        model, revision = parse_hf(args.hf,args.revision)
        location = f"https://huggingface.co/{model}/resolve/{quote(revision,safe='')}/config.json"
        config = json.loads(read_input(location))
        sources = sources or hf_locations(model,revision,args.transformers_ref,config)
        if not overview:
            card_url=f"https://huggingface.co/{model}/resolve/{quote(revision,safe='')}/README.md"
            try:
                text=extract_model_overview(read_input(card_url))
            except (OSError, UnicodeError, ValueError, SpecError):
                text=""
            if text:
                overview=snapshot_overview(text,card_url.replace("/resolve/","/blob/"),"official_model_card")
    else:
        location = args.config
        config = json.loads(read_input(location))
    return collect(config,sources,config_url=args.config_url or location,source_urls=args.source_url,model_overview=overview)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command",required=True)
    prepare = commands.add_parser("prepare",help="Collect source evidence and produce a prompt")
    source_arguments(prepare)
    prepare.add_argument("--bundle",type=Path,required=True)
    prepare.add_argument("--prompt",type=Path,required=True)
    compile_cmd = commands.add_parser("compile",help="Validate a semantic plan and produce architecture figures")
    compile_cmd.add_argument("--bundle",type=Path,required=True)
    compile_cmd.add_argument("--plan",type=Path,required=True)
    generate = commands.add_parser("generate",help="Collect, analyze via a configured LLM command, and render")
    source_arguments(generate)
    generate.add_argument("--llm-command",required=True,help="JSON array of argv; prompt on stdin, JSON plan on stdout")
    generate.add_argument("--repair-attempts",type=int,default=1,help="Retries on a rejected semantic plan (0–3)")
    generate.add_argument("--bundle",type=Path,required=True)
    generate.add_argument("--plan",type=Path,required=True)
    for command in (compile_cmd,generate):
        command.add_argument("--output",type=Path,required=True)
        command.add_argument("--spec",type=Path,required=True)
        command.add_argument("--ir",type=Path,help="Save canonical computation graph and derived views")
        command.add_argument("--module-budget",type=int,help="Maximum expanded modules; default adapts to required modules")
        command.add_argument("--node-budget",type=int,help="Maximum module nodes; default 30 or the required minimum")
        command.add_argument("--text-budget",type=int,help="Maximum module label characters; default 950 or the required minimum")
        command.add_argument("--reference-spec",type=Path,help="Optional comparison architecture")
        command.add_argument("--execution-dir",type=Path,help="Export training, prefill and decode figures")
        command.add_argument("--prompt-tokens",type=int,default=4096)
        command.add_argument("--png",action="store_true")
        command.add_argument("--review-dir",type=Path,help="Audit and compare alternative overview layouts")
        reviewers=command.add_mutually_exclusive_group()
        reviewers.add_argument("--review-command",help="Optional visual reviewer command as JSON argv")
        reviewers.add_argument("--review-decision",type=Path,help="Saved visual review decision(s)")
        command.add_argument("--max-refinements",type=int,default=1)
        command.add_argument("--require-vision",action="store_true")
    args = parser.parse_args()
    try:
        compile_options={}
        if args.command!="prepare":
            reference=json.loads(args.reference_spec.read_text()) if args.reference_spec else None
            if reference:
                validate_spec(reference)
            compile_options=dict(module_budget=args.module_budget,node_budget=args.node_budget,
                                 text_budget=args.text_budget,reference=reference)
        if args.command in ("prepare","generate"):
            bundle = load_inputs(args)
            save_json(args.bundle,bundle)
            if args.command == "prepare":
                args.prompt.parent.mkdir(parents=True,exist_ok=True)
                args.prompt.write_text(prompt_for(bundle),encoding="utf-8")
                return
            argv = json.loads(args.llm_command)
            if not isinstance(argv,list) or not argv or not all(isinstance(arg,str) for arg in argv):
                raise SpecError("llm-command must be a JSON array of strings")
            if not 0 <= args.repair_attempts <= 3:
                raise SpecError("repair-attempts must be between zero and three")
            prompt = prompt_for(bundle)
            for attempt in range(args.repair_attempts+1):
                result = subprocess.run(argv,input=prompt,text=True,stdout=subprocess.PIPE,
                                        check=True,timeout=900)
                try:
                    plan = json.loads(result.stdout)
                    save_json(args.plan,plan)
                    spec = compile_analysis(bundle,plan,**compile_options)
                    break
                except (SpecError,KeyError,TypeError,ValueError,ZeroDivisionError) as exc:
                    if attempt == args.repair_attempts:
                        raise
                    prompt = prompt_for(bundle) + "\nYour previous plan was rejected. Correct it with the same evidence.\n" + str(exc) + "\nPREVIOUS PLAN\n" + result.stdout
        else:
            bundle = json.loads(args.bundle.read_text())
            plan = json.loads(args.plan.read_text())
            spec = compile_analysis(bundle,plan,**compile_options)
        if (args.review_command or args.review_decision or args.require_vision) and not args.review_dir:
            raise SpecError("Visual reviewer options require --review-dir")
        review_command=None
        if args.review_command:
            from llm_architecture_diagrams.rendering.review import parse_command
            review_command=parse_command(args.review_command)
        save_json(args.spec,spec)
        if args.ir:
            save_json(args.ir,architecture_ir(spec))
        review_decision=json.loads(args.review_decision.read_text()) if args.review_decision else None
        publish(spec,args.output,args.png,args.review_dir,review_command,review_decision,
                args.max_refinements,args.require_vision)
        if args.execution_dir:
            from llm_architecture_diagrams.execution.cost import publish_execution
            publish_execution(spec,args.execution_dir,args.prompt_tokens,png=args.png)
        print(args.output)
    except (SpecError,KeyError,ValueError,TypeError,OSError,SyntaxError,ZeroDivisionError,ImportError,subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
