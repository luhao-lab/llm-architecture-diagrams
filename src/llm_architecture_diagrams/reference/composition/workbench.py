"""Render the interactive atlas entirely from the composed execution catalog."""

import json
from html import escape

MODEL_NAMES = {"llama_3_1_8b": "Llama 3.1 8B", "qwen3_8b": "Qwen3 8B"}
TEMPLATE_LEVELS = {"rmsnorm", "rope", "rope_factors", "core", "swiglu"}


def render(catalog, root):
    """Build a standalone, offline-capable HTML page. No PyTorch on the reader."""
    from .publication import LABELS, digest, load_acceptance, render_asset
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
    for model in catalog["models"]:
        metadata = json.loads((root / "data/models" / model / "model.json").read_text())
        path = metadata["source_file"]
        if digest(root / path) != metadata["source_sha256"]:
            raise ValueError(f"{model}: upstream source snapshot changed")
        snapshots[model] = {"path": path, "sha256": metadata["source_sha256"]}
        files[path] = (root / path).read_text(encoding="utf-8").splitlines()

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
    data = json.dumps({
        "models": catalog["models"], "definitions": definitions,
        "programs": programs, "graphs": graphs, "files": files, "snapshots": snapshots,
        "acceptance": acceptance,
    }, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return PAGE.replace("<!--MODEL_OPTIONS-->", model_picker).replace("/*CATALOG*/", data)


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dense Attention · Architecture and code</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eef4f4;color:#1d343d;font:16px/1.52 system-ui,sans-serif}
main{max-width:108rem;margin:auto;padding:clamp(.8rem,2.4vw,2rem);padding-bottom:5rem}
header{margin-bottom:1rem}h1,h2,p,figure{margin:0}h1{font-size:clamp(1.6rem,3.5vw,2.55rem)}
.muted,figcaption{color:#45626b}details{margin:.5rem 0}
.supplement{margin-top:1rem;background:#fff;border:1px solid #ccdcdf;border-radius:.6rem;padding:.65rem .8rem}
.supplement table{border-collapse:collapse;width:100%;font-size:.9rem}
.supplement th,.supplement td{padding:.35rem .4rem;border-bottom:1px solid #e2eaea;text-align:left}
.supplement pre{max-height:65vh}
.layout{display:grid;grid-template-columns:minmax(0,1.45fr) minmax(0,1fr);gap:.8rem;align-items:start}
.diagram,aside{min-width:0;background:#fff;border:1px solid #ccdcdf;border-radius:.75rem;padding:.8rem}
aside{position:sticky;top:.5rem;max-height:calc(100vh - 1rem);overflow:auto}
.toolbar,nav{display:flex;align-items:center;flex-wrap:wrap;gap:.4rem;margin:0 0 .65rem}
.toolbar{justify-content:space-between}
button,select{font:inherit;color:#15494c;background:#eef6f5;padding:.35rem .58rem;border:1px solid #c9dcdc;border-radius:.35rem}
button:hover{background:#d7eeee}button,select,summary{cursor:pointer}
button:focus-visible,select:focus-visible,.target:focus-visible{outline:2px solid #227980;outline-offset:2px}
figure{overflow:auto}svg{display:block;width:100%;height:auto}
.target{fill:transparent;stroke:transparent;stroke-width:2.5;cursor:pointer;rx:4}
.target:hover,.target:focus-visible,.target[aria-pressed=true]{fill:#137b7b22;stroke:#137b7b}
.corner{fill:none;stroke:#12676e;stroke-width:1.6;pointer-events:none}
pre{overflow:auto;background:#f1f7f7;border-radius:.4rem;font-size:.87rem;padding:.65rem 0}
pre span{display:inline-block;min-width:100%;padding-right:.6rem}
pre span::before{content:attr(data-line);display:inline-block;text-align:right;width:4ch;margin:0 1ch;color:#527077}
.focus{background:#d9eeee}
code{overflow-wrap:anywhere}
.calls{padding-left:1.2rem}.calls li{margin:.22rem 0}
.port-list{padding-left:1.2rem}.port-list li{margin:.18rem 0}
@media(max-width:900px){.layout{display:block}aside{position:static;max-height:none;margin-top:.65rem}}
@media(max-width:520px){figure svg{min-width:400px}}
</style>
</head>
<body><main>
<header><h1 data-text="title" data-zh="Dense Attention · 架构与代码"></h1><p class="muted" data-text="intro" data-zh="点击图中的模块，查看实际调用的 forward 和张量绑定。"></p></header>
<div class="layout">
<section class="diagram">
<div class="toolbar">
<label><span data-text="model" data-zh="模型"></span><select id="model"><!--MODEL_OPTIONS--></select></label>
<div aria-label="Language / 语言">
<button type="button" data-language="en" aria-pressed="true">EN</button>
<button type="button" data-language="zh" aria-pressed="false">中文</button>
</div>
</div>
<nav id="breadcrumbs" aria-label="Navigation"></nav>
<figure id="diagram"></figure>
<div id="calls"></div>
<details id="scenarios"><summary data-text="trace" data-zh="追踪设置"></summary>
<label><span data-text="scenario" data-zh="执行场景"></span><select id="phase"><option value="prefill">Prefill</option><option value="decode">Decode</option></select></label>
</details>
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
 intro:['Open a module in the graph to see its forward and the tensors bound by this call.',
        '点击图中的模块，查看实际调用的 forward 和张量绑定。'],
 model:['Model ','模型 '], trace:['Trace settings','追踪设置'], scenario:['Scenario ','执行场景 '],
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
const phasePicker = get('phase');
let stack = [];
function localize() {
 for (const leaf of document.querySelectorAll('[data-text]')) leaf.textContent = wording(leaf.dataset.text);
 document.documentElement.lang = language ? 'zh-CN' : 'en';
 for (const button of document.querySelectorAll('[data-language]'))
  button.setAttribute('aria-pressed',String(button.dataset.language === (language ? 'zh' : 'en')));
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
  get('ports').append(ports('Parameters',program.settings[0][2]));
 if (program.aliases.length) get('ports').append(ports('Shared parameters',program.aliases));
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
function draw(program) {
 const figure = get('diagram');
 figure.replaceChildren();
 if (!program.image) return;
 const graph = catalog.graphs[program.image];
 const parsed = new DOMParser().parseFromString(graph.svg,'image/svg+xml');
 const svg = document.importNode(parsed.documentElement,true);
 const svgNS = 'http://www.w3.org/2000/svg';
 for (const [id,box] of Object.entries(graph.boxes)) {
  const op = program.operations[id];
  if (!op || (!op.child && !op.source)) continue;
  const rect = document.createElementNS(svgNS,'rect');
  ['x','y','width','height'].forEach((attr,i) => rect.setAttribute(attr,box[i]));
  rect.setAttribute('class','target');
  rect.setAttribute('data-op',id);
  rect.setAttribute('role','button');
  rect.setAttribute('tabindex','0');
  rect.setAttribute('aria-label',op.target || id);
  const activate = () => openOp(program,op,rect);
  rect.addEventListener('click',activate);
  rect.addEventListener('keydown',e => {
   if (e.key === 'Enter' || e.key === ' ') {e.preventDefault();activate();}
  });
  svg.append(rect);
  if (op.child) {
   const corner = document.createElementNS(svgNS,'path');
   corner.setAttribute('class','corner');
   corner.setAttribute('d','M'+(box[0]+box[2]-16)+','+(box[1]+7)+'h8v8m-8,0 8,-8');
   svg.append(corner);
  }
 }
 figure.append(svg);
 if (['rmsnorm','rope','rope_factors','core','swiglu'].includes(catalog.definitions[program.definition].level))
  figure.append(node('figcaption',wording('template')));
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
 root.append(items);
}
function render() {
 const program = catalog.programs[stack.at(-1).id];
 const crumbs = get('breadcrumbs');
 crumbs.replaceChildren();
 stack.forEach((frame,index) => crumbs.append(index === stack.length-1
  ? node('strong',frame.label)
  : button(frame.label,() => {stack = stack.slice(0,index+1);render();})));
 draw(program);
 callLinks(program);
 inspect(program);
}
function reset() {
 supplements();
 stack = [{id:catalog.models[modelPicker.value].phases[phasePicker.value],label:modelPicker.selectedOptions[0].text}];
 render();
}
modelPicker.addEventListener('change',reset);
phasePicker.addEventListener('change',reset);
for (const button of document.querySelectorAll('[data-language]'))
 button.addEventListener('click',() => {language=Number(button.dataset.language === 'zh');localize();supplements();render();});
localize();reset();
</script>
</body></html>
"""
