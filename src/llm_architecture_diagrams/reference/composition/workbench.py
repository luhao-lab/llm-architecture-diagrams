"""Render the interactive atlas entirely from the composed execution catalog."""

import json
from html import escape

MODEL_NAMES = {"llama_3_1_8b": "Llama 3.1 8B", "qwen3_8b": "Qwen3 8B"}
TEMPLATE_LEVELS = {"rmsnorm", "rope", "rope_factors", "core", "swiglu"}


# Bind reviewed atlas nodes to the corresponding operations in the FX workbench.
LAYER = ("stack", "stack_layers_0")
ATTENTION = (*LAYER, "attention")
OVERVIEW_ROUTES = {
    "tokens": ("input_ids",), "embed": ("embedding",),
    "final": ("final_norm",), "head": ("lm_head",),
    "norm1": (*LAYER, "attention_norm"), "norm2": (*LAYER, "ffn_norm"),
    "sum1": (*LAYER, "add"), "sum2": (*LAYER, "add_1"),
    "Attention": ATTENTION, "SwiGLU FFN": (*LAYER, "ffn"),
    "qproj": (*ATTENTION, "q_proj"), "kproj": (*ATTENTION, "k_proj"),
    "vproj": (*ATTENTION, "v_proj"), "qk": (*ATTENTION, "apply_rotary_pair"),
    "attn": (*ATTENTION, "core"), "out": (*ATTENTION, "o_proj"),
}


def _overview(metadata, root, model, programs):
    from llm_architecture_diagrams.registry.catalog import load_model_spec
    from llm_architecture_diagrams.rendering.figure import render_figure
    from .dense_review import verify_dense_overview

    audit = {}
    spec = load_model_spec(metadata, root)
    svg = render_figure(spec, audit=audit)
    verify_dense_overview(spec, model, programs, audit)
    boxes = {}
    labels = {}
    for item in audit["nodes"]:
        key = item["id"] or item["label"]
        if key in OVERVIEW_ROUTES:
            boxes[key] = item["box"]
            labels[key] = item["label"]
    if boxes.keys() != OVERVIEW_ROUTES.keys():
        raise ValueError(f"{metadata['id']}: missing reviewed overview targets")
    for phase in model["phases"].values():
        for route in OVERVIEW_ROUTES.values():
            program = programs[phase]
            if route == ("input_ids",) and '["input_ids"]' in program["inputs"]:
                continue
            for id in route[:-1]:
                program = programs[next(op["child"] for op in program["operations"] if op["id"] == id)]
            op = next(op for op in program["operations"] if op["id"] == route[-1])
            if not (op.get("child") or op.get("source")):
                raise ValueError(f"{metadata['id']}: overview target has no binding: {route}")
    return {"svg": svg, "boxes": boxes, "labels": labels, "routes": OVERVIEW_ROUTES}


def reader_data(catalog, root):
    """Resolve the reviewed diagrams, calls, and immutable source excerpts."""
    from .publication import LABELS, digest, render_asset
    from .study import GROUPS, render_study

    definitions = catalog["definitions"]
    files = {}
    graphs = {}
    programs = {}
    for program_id, program in catalog["programs"].items():
        definition = definitions[program["definition"]]
        source = definition["source"]
        path = source["path"]
        if path not in files:
            files[path] = (root / path).read_text(encoding="utf-8").splitlines()
        operations = {}
        for op in program["operations"]:
            if op.get("source") and op["source"]["path"] not in files:
                path = op["source"]["path"]
                files[path] = (root / path).read_text(encoding="utf-8").splitlines()
            operations[op["id"]] = op
        asset_id = program["asset"]
        image_id = None
        if asset_id:
            asset = catalog["assets"][asset_id]
            use_template = program["level"] in TEMPLATE_LEVELS
            image_id = asset["template"] if use_template else asset_id
            if image_id not in graphs:
                if asset["level"] in GROUPS:
                    svg, boxes = render_study(asset["graph"], asset["level"],
                                              LABELS[asset["level"]][0], source["symbol"])
                else:
                    svg, audit = render_asset(image_id, asset, source, template=use_template)
                    boxes = {node["id"]: node["box"] for node in audit["nodes"]}
                graphs[image_id] = {"svg": svg, "boxes": boxes}
            missing = {op["id"] for op in operations.values() if "child" in op} - graphs[image_id]["boxes"].keys()
            if missing:
                raise ValueError(f"{program_id}: child calls without rendered nodes: {sorted(missing)}")
        programs[program_id] = {
            "definition": program["definition"], "image": image_id, "operations": operations,
            "inputs": program["inputs"], "returns": program["output_ports"],
            "settings": program["invocation"]["module"].get("controls", [])[:1],
            "aliases": program["invocation"]["parameter_aliases"],
        }
    snapshots = {}
    overviews = {}
    for model in catalog["models"]:
        metadata = json.loads((root / "data/models" / model / "model.json").read_text())
        path = metadata["source_file"]
        if digest(root / path) != metadata["source_sha256"]:
            raise ValueError(f"{model}: upstream source snapshot changed")
        overviews[model] = _overview(
            metadata, root, catalog["models"][model], catalog["programs"])
        snapshots[model] = {"path": path, "sha256": metadata["source_sha256"]}
        files[path] = (root / path).read_text(encoding="utf-8").splitlines()

    return {
        "models": catalog["models"], "definitions": definitions,
        "programs": programs, "graphs": graphs, "files": files,
        "snapshots": snapshots, "overviews": overviews,
    }


def render(catalog, root):
    """Build a standalone, offline-capable HTML page."""
    from .publication import load_acceptance

    payload = reader_data(catalog, root)
    files = payload["files"]
    acceptance = load_acceptance(root)
    for cases in acceptance["sparse_fixtures"].values():
        for case in cases.values():
            path = case["source"]["path"]
            if path not in files:
                files[path] = (root / path).read_text(encoding="utf-8").splitlines()
    model_picker = "".join(
        f'<option value="{escape(model)}">{escape(MODEL_NAMES.get(model, model))}</option>'
        for model in catalog["models"]
    )
    payload["acceptance"] = acceptance
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return (PAGE.replace("<!--MODEL_OPTIONS-->", model_picker)
            .replace("<!--INITIAL_OVERVIEW-->", next(iter(payload["overviews"].values()))["svg"])
            .replace("/*CATALOG*/", data))


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dense Attention · Architecture and code</title>
<style>
*{box-sizing:border-box}
:root{color-scheme:light;--ink:#142733;--muted:#495f6d;--line:#dce5e9;--accent:#126d72;--paper:#fff}
body{margin:0;background:#f6f8fa;color:var(--ink);font:16px/1.5 system-ui,sans-serif}
main{max-width:91rem;margin:auto;padding:clamp(.85rem,3vw,2.5rem)}
header{margin-bottom:1.2rem}h1,h2,p,figure{margin:0}h1{font-size:clamp(1.55rem,3vw,2.25rem);letter-spacing:-.035em}
h2{font-size:1.1rem;overflow-wrap:anywhere}
.muted,figcaption{color:var(--muted)}details{margin:.5rem 0}
.layout{display:grid;grid-template-columns:minmax(0,1.8fr) minmax(19rem,1fr);gap:1rem;align-items:start}
.diagram,aside,.supplement{min-width:0;background:var(--paper);border:1px solid var(--line);border-radius:.75rem}
.diagram,aside{padding:clamp(.7rem,1.55vw,1.25rem)}
aside{position:sticky;top:.75rem;max-height:calc(100vh - 1.5rem);overflow:auto}
.toolbar,nav,.language,.phases{display:flex;align-items:center;flex-wrap:wrap;gap:.35rem}
.toolbar{justify-content:space-between;margin-bottom:.75rem}
.toolbar label{font-weight:650}
nav{border-block:1px solid var(--line);padding:.5rem 0;margin-bottom:.7rem;font-size:.86rem;color:var(--muted)}
nav button{border:0;padding:.25rem .4rem;background:none}
nav strong{padding:.25rem .4rem;color:var(--ink)}
.crumb-divider{color:#6e828d}
button,select{font:inherit;color:var(--accent);background:var(--paper);padding:.35rem .55rem;border:1px solid var(--line);border-radius:.35rem}
button:hover{background:#eef7f6}
button[aria-pressed=true]{background:#e5f3f2;border-color:#9bc6c4;color:#104e53}
button,select,summary{cursor:pointer}
button:focus-visible,select:focus-visible,.target:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
figure{overflow:auto}
#view-switch{display:flex;flex-wrap:wrap;gap:.35rem;margin-bottom:.6rem}
.layout:has(.overview-figure) .diagram{grid-column:1/-1}
.layout:has(.overview-figure) aside{grid-column:1/-1;position:static;max-height:none}
.overview-figure svg{min-width:665px;max-width:74rem;margin:auto}
[hidden]{display:none!important}
svg{display:block;width:100%;height:auto}
figcaption{font-size:.85rem;padding:.35rem .1rem}
.target{fill:transparent;stroke:transparent;stroke-width:2.5;cursor:pointer;rx:4}
.target:hover,.target:focus-visible,.target[aria-pressed=true]{fill:#137b7b22;stroke:#137b7b}
.corner{fill:none;stroke:#12676e;stroke-width:1.6;pointer-events:none}
#source-name{font-size:.85rem;margin:.15rem 0 .7rem}
pre{overflow:auto;background:#edf3f5;border-radius:.4rem;font-size:.84rem;padding:.65rem 0}
pre span{display:inline-block;min-width:100%;padding-right:.6rem}
pre span::before{content:attr(data-line);display:inline-block;text-align:right;width:4ch;margin:0 1ch;color:#527077}
.focus{background:#cfe8e7}
code{overflow-wrap:anywhere}
.calls,.port-list{padding-left:1.2rem;margin:.45rem 0}
.calls li,.port-list li{margin:.25rem 0}
.call-row{display:flex;align-items:center;gap:.5rem;flex-wrap:wrap}
.supplement{margin-top:1rem;padding:.6rem .85rem;overflow:auto}
.supplement table{border-collapse:collapse;width:100%;font-size:.9rem}
.supplement th,.supplement td{padding:.35rem .4rem;border-bottom:1px solid var(--line);text-align:left}
.supplement pre{max-height:65vh}
@media(max-width:880px){.layout{display:block}aside{position:static;max-height:none;margin-top:.7rem}}
@media(max-width:480px){figure svg{min-width:360px}.toolbar{row-gap:.65rem}}
</style>
</head>
<body><main>
<header><h1 data-text="title">Dense Attention · Architecture and code</h1></header>
<div class="layout">
<section class="diagram">
<div class="toolbar">
<label><span data-text="model"></span><select id="model"><!--MODEL_OPTIONS--></select></label>
<div id="phases" class="phases" role="group" hidden aria-label="Prefill / Decode">
<button type="button" data-phase="prefill" aria-pressed="true">Prefill</button>
<button type="button" data-phase="decode" aria-pressed="false">Decode</button>
</div>
<div class="language" role="group" aria-label="Language / 语言">
<button type="button" data-language="en" aria-pressed="true">EN</button>
<button type="button" data-language="zh" aria-pressed="false">中文</button>
</div>
</div>
<nav id="breadcrumbs" aria-label="Navigation"></nav>
<div id="view-switch" role="group" aria-label="Diagram view / 图视图" hidden>
<button type="button" data-view="overview" data-text="overview"></button>
<button type="button" data-view="forward" data-text="forward"></button>
</div>
<figure id="diagram" class="overview-figure"><!--INITIAL_OVERVIEW--></figure>
<div id="calls"></div>
</section>
<aside id="inspector" aria-live="polite">
<h2 id="component"></h2>
<p id="source-name" class="muted"></p>
<pre><code id="source-code"></code></pre>
<details open><summary data-text="ports" data-zh="张量端口与构造参数"></summary><div id="ports"></div></details>
<details id="binding-details" hidden><summary data-text="bindings" data-zh="父节点调用绑定"></summary><div id="bindings"></div></details>
</aside>
</div>
<details class="supplement"><summary data-text="fullSource" data-zh="完整源码"></summary><div id="source-library"></div></details>
<details class="supplement"><summary data-text="acceptance" data-zh="十模型与稀疏验收"></summary><div id="acceptance-report"></div></details>
</main>
<script>
const catalog = /*CATALOG*/;
const strings = {
 title:['Dense Attention · Architecture and code','Dense Attention · 架构与代码'],
 overview:['Architecture overview','整机总览'], forward:['Forward graph','Forward 执行图'],
 browseLayers:['Browse decoder layers','查看 Decoder 层'],
 model:['Model ','模型 '], layer:['Layer (0-based)','层索引'], openLayer:['Open layer','查看该层'],
 chooseLayer:['Decoder layers','Decoder 层序列'], calls:['Module calls','模块调用'],
 parameters:['Parameters','构造参数'], aliases:['Shared parameters','共享参数'],
 ports:['Tensor ports and configuration','张量端口与构造参数'],
 bindings:['Parent call bindings','父节点调用绑定'], inputs:['Inputs','输入'],
 returns:['Returns','返回值'], repeated:['calls','次调用'],
 fullSource:['Complete source','完整源码'],
 acceptance:['Ten-model and sparse acceptance','十模型与稀疏验收'],
 upstream:['Pinned upstream file','上游固定版本'],
 denseGate:['Workbench','图码工作台'], fixtureGate:['Fixture gate','测试件验收'],
 snapshotNote:['Recorded CPU / Meta acceptance. A fixture gate does not imply a complete workbench.',
 '已归档的 CPU / Meta 验收。测试件通过的模型保留其独立覆盖范围。'],
 selected:['Selected operation','当前算子'], template:['Shared layout. The inspector shows this call’s actual shapes.',
 '此图复用共享布局，右侧显示当前调用的实际形状。'],
};
const get = id => document.getElementById(id);
const params = new URLSearchParams(location.search);
let language = params.get('lang') === 'zh' ? 1 : 0;
const wording = key => strings[key][language];
const modelPicker = get('model');
if (Object.hasOwn(catalog.models, params.get('model'))) modelPicker.value = params.get('model');
let phase = params.get('phase') === 'decode' ? 'decode' : 'prefill';
let stack = [];
let rootView = "overview";
function localize() {
 for (const leaf of document.querySelectorAll('[data-text]')) leaf.textContent = wording(leaf.dataset.text);
 document.documentElement.lang = language ? 'zh-CN' : 'en';
 for (const button of document.querySelectorAll('[data-language]'))
  button.setAttribute('aria-pressed',String(button.dataset.language === (language ? 'zh' : 'en')));
 for (const button of document.querySelectorAll('[data-phase]'))
  button.setAttribute('aria-pressed',String(button.dataset.phase === phase));
}
function node(type, content) {
 const el = document.createElement(type);
 if (content !== undefined) el.textContent = content;
 return el;
}
function button(label, action) {
 const b = node('button', label);
 b.type = 'button';
 b.addEventListener('click', action);
 return b;
}
function ports(heading, items) {
 const block = node('div');
 block.append(node('strong', heading));
 const list = node('ul');
 list.className = 'port-list';
 for (const [name,value] of Object.entries(items)) {
  const li = node('li');
  const text = value && Array.isArray(value.shape)
      ? '[' + value.shape.join(', ') + '] ' + value.dtype : typeof value === 'string' ? value : JSON.stringify(value);
  li.append(node('code', name + ' · ' + text));
  list.append(li);
 }
 block.append(list);
 return block;
}
function inspect(program, operation) {
 const def = catalog.definitions[program.definition];
 const selected = operation && operation.source;
 const source = selected && (selected.path !== def.source.path ||
     selected.line < def.source.start || selected.line > def.source.end)
     ? {...selected, start:Math.max(1,selected.line-2), end:selected.line+2} : def.source;
 const code = get('source-code');
 code.replaceChildren();
 const lines = catalog.files[source.path];
 for (let line = source.start; line <= Math.min(source.end,lines.length); line++) {
  const span = node('span', lines[line-1]);
  span.dataset.line = line;
  if (selected && selected.line === line) span.className = 'focus';
  code.append(span, document.createTextNode('\n'));
 }
 get('component').textContent = operation ? wording('selected') + ' · ' + operation.id : def.name;
 get('source-name').textContent = source.path.split('/').at(-1) + ':' + source.start + '–' + source.end;
 get('ports').replaceChildren(ports(wording('inputs'),program.inputs),ports(wording('returns'),program.returns));
 if (program.settings.length && Object.keys(program.settings[0][2]).length)
  get('ports').append(ports(wording('parameters'),program.settings[0][2]));
 if (program.aliases.length) get('ports').append(ports(wording('aliases'),program.aliases));
 const caller = stack.at(-1).edge;
 get('binding-details').hidden = !caller;
 get('bindings').replaceChildren(...(caller ? [node('p',caller.target),ports(wording('inputs'),caller.inputs)] : []));
}
function enter(op) {
 stack.push({id:op.child,label:op.target,edge:op});
 render();
}
function openOp(program, op, rect) {
 if (op.child) { enter(op); return; }
 for (const other of get('diagram').querySelectorAll('.target')) other.setAttribute('aria-pressed',String(other === rect));
 inspect(program,op);
 if (matchMedia('(max-width:900px)').matches) get('inspector').scrollIntoView({block:'nearest'});
}
function openOverviewTarget(route, rect) {
 if (route.length === 1 && route[0] === 'input_ids') {
  inspect(catalog.programs[stack[0].id]);
  return;
 }
 for (const id of route.slice(0,-1)) {
  const current = catalog.programs[stack.at(-1).id];
  const op = current.operations[id];
  stack.push({id:op.child,label:op.target,edge:op});
 }
 const program = catalog.programs[stack.at(-1).id];
 const op = program.operations[route.at(-1)];
 if (op.child) enter(op);
 else {
  if (stack.length > 1) render();
  inspect(program,op);
  rect.setAttribute('aria-pressed','true');
  if (matchMedia('(max-width:900px)').matches) get('inspector').scrollIntoView({block:'nearest'});
 }
}
function draw(program, overview) {
 const figure = get('diagram');
 figure.replaceChildren();
 figure.classList.toggle('overview-figure',Boolean(overview));
 figure.hidden = !program.image;
 if (!program.image) return;
 const graph = overview || catalog.graphs[program.image];
 const parsed = new DOMParser().parseFromString(graph.svg,'image/svg+xml');
 const svg = document.importNode(parsed.documentElement,true);
 const svgNS = 'http://www.w3.org/2000/svg';
 for (const [id,box] of Object.entries(graph.boxes)) {
  const op = program.operations[id];
  const route = overview && overview.routes[id];
  if (!route && (!op || (!op.child && !op.source))) continue;
  const rect = document.createElementNS(svgNS,'rect');
  ['x','y','width','height'].forEach((attr,i) => rect.setAttribute(attr,box[i]));
  rect.setAttribute('class','target');
  rect.setAttribute('data-op',id);
  rect.setAttribute('role','button');
  rect.setAttribute('tabindex','0');
  rect.setAttribute('aria-label',route ? overview.labels[id] : op.target || id);
  const activate = () => route ? openOverviewTarget(route,rect) : openOp(program,op,rect);
  rect.addEventListener('click',activate);
  rect.addEventListener('keydown',e => {
   if (e.key === 'Enter' || e.key === ' ') {e.preventDefault();activate();}
  });
  svg.append(rect);
  if (route || op.child) {
   const corner = document.createElementNS(svgNS,'path');
   corner.setAttribute('class','corner');
   corner.setAttribute('d','M'+(box[0]+box[2]-16)+','+(box[1]+7)+'h8v8m-8,0 8,-8');
   svg.append(corner);
  }
 }
 figure.append(svg);
 if (overview) {
  const caption = node('figcaption');
  caption.append(button(wording('browseLayers'),() => enter(program.operations.stack)));
  figure.append(caption);
 } else if (['rmsnorm','rope','rope_factors','core','swiglu'].includes(catalog.definitions[program.definition].level)) {
  figure.append(node('figcaption',wording('template')));
 }
}
function supplements() {
 const lib = get('source-library');
 lib.replaceChildren();
 const reference = new Set(Object.values(catalog.definitions).map(def => def.source.path));
 function file(path,label) {
  const details = node('details');
  const pre = node('pre');
  pre.append(node('code',catalog.files[path].join('\n')));
  details.append(node('summary',label),pre);
  lib.append(details);
 }
 for (const path of reference) file(path,path.split('/').at(-1));
 const snapshot = catalog.snapshots[modelPicker.value];
 file(snapshot.path,wording('upstream')+' · '+snapshot.path.split('/').at(-1)+' · '+snapshot.sha256.slice(0,12));

 const report = catalog.acceptance;
 const dest = get('acceptance-report');
 const table = node('table');
 for (const row of report.models) {
  const tr = node('tr');
  tr.append(node('th',row.model),node('td',row.family),node('td',row.mode),
            node('td',wording(row.workbench ? 'denseGate' : 'fixtureGate')));
  table.append(tr);
 }
 const sparse = node('div');
 for (const [name,phases] of Object.entries(report.sparse_fixtures)) {
  const mechanism = node('details');
  mechanism.append(node('summary',name));
  for (const [phase,item] of Object.entries(phases)) {
   const trace = node('details');
   const src = item.source;
   const forward = node('pre');
   forward.append(node('code',catalog.files[src.path].slice(src.start-1,src.end).join('\n')));
   const graph = node('details');
   const lowered = node('pre');
   lowered.append(node('code',item.fx_code));
   graph.append(node('summary','ATen FX · '+item.operators+' ops'),lowered);
   trace.append(node('summary',phase+' · '+item.replays+' replays'),
                node('p',src.symbol+' · '+src.path.split('/').at(-1)+':'+src.start),
                forward,ports(wording('inputs'),item.inputs),ports(wording('returns'),item.outputs),graph);
   mechanism.append(trace);
  }
  sparse.append(mechanism);
 }
 dest.replaceChildren(node('p',wording('snapshotNote')),table,sparse);
}
function callLinks(program) {
 const root = get('calls');
 root.replaceChildren();
 const groups = new Map();
 for (const op of Object.values(program.operations)) {
  if (!op.child) continue;
  if (!groups.has(op.child)) groups.set(op.child,[]);
  groups.get(op.child).push(op);
 }
 root.hidden = groups.size === 0;
 if (!groups.size) return;
 if (!program.image && groups.size === 1) {
  const ops = [...groups.values()][0];
  const row = node('div');
  row.className = 'call-row';
  const label = node('label',wording('layer') + ' ');
  const select = node('select');
  ops.forEach((op,index) => {
   const option = node('option',String(index));
   option.value = String(index);
   select.append(option);
  });
  label.append(select);
  row.append(label,button(wording('openLayer'),() => enter(ops[Number(select.value)])));
  root.append(node('h2',wording('chooseLayer')+' × '+ops.length),row);
  return;
 }
 const items = node('ul');
 items.className = 'calls';
 for (const [child,ops] of groups) {
  const label = catalog.definitions[catalog.programs[child].definition].name;
  const li = node('li');
  if (ops.length === 1) li.append(button(label + ' · ' + ops[0].target,() => enter(ops[0])));
  else {
   const details = node('details');
   details.append(node('summary',label+' × '+ops.length));
   for (const op of ops) details.append(button(op.target,() => enter(op)));
   li.append(details);
  }
  items.append(li);
 }
 const details = node('details');
 details.append(node('summary',wording('calls')),items);
 root.append(details);
}
function render() {
 const program = catalog.programs[stack.at(-1).id];
 const crumbs = get('breadcrumbs');
 crumbs.replaceChildren();
 stack.forEach((frame,index) => {
  if (index) {
   const divider = node('span','›');
   divider.className = 'crumb-divider';
   divider.setAttribute('aria-hidden','true');
   crumbs.append(divider);
  }
  const current = index === stack.length-1;
  const crumb = current ? node('strong',frame.label)
      : button(frame.label,() => {stack = stack.slice(0,index+1);render();});
  if (current) crumb.setAttribute('aria-current','page');
  crumbs.append(crumb);
 });
 const overview = stack.length === 1 && rootView === 'overview';
 get('view-switch').hidden = stack.length !== 1;
 get('phases').hidden = overview;
 for (const button of get('view-switch').querySelectorAll('button'))
  button.setAttribute('aria-pressed',String(button.dataset.view === rootView));
 draw(program,overview ? catalog.overviews[modelPicker.value] : null);
 callLinks(program);
 inspect(program);
}
function reset(path = []) {
 stack = [{id:catalog.models[modelPicker.value].phases[phase],label:modelPicker.selectedOptions[0].text}];
 for (const target of path) {
  const program = catalog.programs[stack.at(-1).id];
  const op = Object.values(program.operations).find(op => op.child && op.target === target);
  if (!op) break;
  stack.push({id:op.child,label:op.target,edge:op});
 }
 localize();
 render();
}
modelPicker.addEventListener('change',() => {supplements();reset();});
for (const button of get('view-switch').querySelectorAll('button'))
 button.addEventListener('click',() => {rootView = button.dataset.view;render();});
for (const button of document.querySelectorAll('[data-phase]'))
 button.addEventListener('click',() => {
  phase = button.dataset.phase;
  reset(stack.slice(1).map(frame => frame.edge.target));
 });
for (const button of document.querySelectorAll('[data-language]'))
 button.addEventListener('click',() => {language=Number(button.dataset.language === 'zh');localize();supplements();render();});
localize();supplements();reset();
</script>
</body></html>
"""
