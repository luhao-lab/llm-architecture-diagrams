{
const host = document.getElementById('architecture-reader');
const catalog = JSON.parse(host.querySelector('#reader-data').textContent);
const model = catalog.model;
const strings = {
 title:['Dense Attention','Dense Attention'],
 browseLayers:['Explore decoder layer','展开 Decoder 层'],
 chooseLayerIndex:['Layer index (0-based)','层索引（从 0 开始）'],
 attentionStep:['RMSNorm feeds GQA. Add its output back to the incoming x.',
                '先做 RMSNorm，再把 GQA 的输出加回输入 x。'],
 ffnStep:['RMSNorm feeds SwiGLU. Add its output back to the updated x.',
          '再次做 RMSNorm，把 SwiGLU 的输出加回更新后的 x。'],
 layerInput:['Input residual','输入残差流'], layerOutput:['Output residual','输出残差流'],
 readKv:['Read this layer’s KV','读取本层 KV'], writeKv:['Return updated K / V','返回更新后的 K / V'],
 tensorExample:['Example tensor shapes','示例张量形状'],
 sharedCode:['Shared implementation & verification','共享实现与验证'],
 downloadCode:['Source file','源码文件'],
 selectNode:['Highlight corresponding diagram nodes','高亮对应图节点'],

 modelsLabel:['Models','模型'], sourceLabel:['PyTorch source','PyTorch 源码'],
 flowLabel:['Model dataflow','整机主干'], fullDiagram:['Full figure','完整图'],


 model:['Model ','模型 '], layer:['Layer (0-based)','层索引'], openLayer:['Open layer','查看该层'],
 chooseLayer:['Decoder layers','Decoder 层序列'], calls:['Module calls','模块调用'],
 parameters:['Parameters','构造参数'], aliases:['Shared parameters','共享参数'],
 ports:['Tensor ports and configuration','张量端口与构造参数'],
 bindings:['Parent call bindings','父节点调用绑定'], inputs:['Inputs','输入'],
 returns:['Returns','返回值'], repeated:['calls','次调用'],
 fullSource:['Complete source','完整源码'],
 upstream:['Pinned upstream file','上游固定版本'],
 selected:['Selected operation','当前算子'], template:['Shared layout. The inspector shows this call’s actual shapes.',
 '此图复用共享布局，右侧显示当前调用的实际形状。'],
};
const get = id => host.querySelector('#' + id);
const params = new URLSearchParams(location.search);
const currentLanguage = () => document.documentElement.lang.startsWith('zh') ? 1 : 0;
let language = currentLanguage();
const wording = key => strings[key][language];
let stack = [];
let showSource = false;
let mobileRegion = 'backbone';
const phone = matchMedia('(max-width:760px)');
function localize() {
 for (const leaf of host.querySelectorAll('[data-text]')) leaf.textContent = wording(leaf.dataset.text);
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
function revealSource() {
 showSource = true;
 get('inspector').hidden = false;
 if (stack.length === 1 || phone.matches) get('inspector').scrollIntoView({block:'nearest'});
}
function callPath() {
 return stack.slice(1).map(frame => frame.edge.target).join('/');
}
function restoreCall(path) {
 const targets = path.split('/');
 if (targets.length > 6 || path.length > 256) return false;
 const frames = [stack[0]];
 for (const target of targets) {
  const caller = catalog.programs[frames.at(-1).id];
  const matches = Object.values(caller.operations).filter(op => op.child && op.target === target);
  if (matches.length !== 1) return false;
  const op = matches[0];
  frames.push({id:op.child,label:op.target,edge:op});
 }
 stack = frames;
 return true;
}
function syncCallLocation() {
 const url = new URL(location.href);
 const call = callPath();
 url.searchParams.delete('node');
 if (call) url.searchParams.set('call',call);
 else url.searchParams.delete('call');
 if (url.href !== location.href) history.replaceState(null,'',url);
}
function inspect(program, operation) {
 const def = catalog.definitions[program.definition];
 const selected = operation && operation.source;
 const source = selected && (selected.path !== def.source.path ||
     selected.line < def.source.start || selected.line > def.source.end)
     ? {...selected, start:Math.max(1,selected.line-2), end:selected.line+2} : def.source;
 const code = get('source-code');
 code.replaceChildren();
 const links = get('reader-links');
 const shared = node('a',wording('sharedCode'));
 const anchor = catalog.library[def.level];
 const library = new URL('../../mechanisms.html',location.href);
 library.searchParams.set('model',model);
 library.searchParams.set('lang',language ? 'zh' : 'en');
 if (callPath()) library.searchParams.set('call',callPath());
 library.hash = anchor;
 shared.href = library;
 const download = node('a',source.path.split('/').at(-1));
 download.href = '../../reference/' + source.path.split('/').at(-1);
 download.setAttribute('aria-label',wording('downloadCode') + ' · ' + download.textContent);
 links.replaceChildren(shared,download);
 const nodesByLine = new Map();
 const targets = [...get('diagram').querySelectorAll('.target')];
 for (const rect of targets) {
  const op = program.operations[rect.dataset.sourceOp ?? rect.dataset.op];
  if (!op?.source || op.source.path !== source.path) continue;
  const matches = nodesByLine.get(op.source.line) ?? [];
  matches.push(rect);
  nodesByLine.set(op.source.line,matches);
 }
 const lines = catalog.files[source.path];
 for (let line = source.start; line <= Math.min(source.end,lines.length); line++) {
  const span = node('span', lines[line-1]);
  span.dataset.line = line;
  if (selected && selected.line === line) span.className = 'focus';
  const matches = nodesByLine.get(line);
  if (matches) {
   const marker = button(String(line),() => {
    for (const rect of targets) rect.setAttribute('aria-pressed',String(matches.includes(rect)));
    for (const row of code.querySelectorAll('.focus')) row.classList.remove('focus');
    span.classList.add('focus');
   });
   marker.className = 'line-link';
   marker.setAttribute('aria-label',wording('selectNode') + ' · ' + line);
   span.prepend(marker);
   span.classList.add('has-line-link');
  }
  code.append(span, document.createTextNode('\n'));
 }
 get('component').textContent = operation ? wording('selected') + ' · ' + operation.id : def.name;
 get('source-name').textContent = source.path.split('/').at(-1) + ':' + source.start + '–' + source.end;
 const inputs = operation?.inputs ?? program.inputs;
 const returns = operation?.outputs ?? program.returns;
 get('ports').replaceChildren(ports(wording('inputs'),inputs),ports(wording('returns'),returns));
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
 if (phone.matches) get('breadcrumbs').scrollIntoView({block:'start'});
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
  revealSource();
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
  revealSource();
 }
}
function frameOverview(svg) {
 const full = svg.dataset.fullViewBox.split(/\s+/).map(Number);
 let view = [full[0],full[1]+89,full[2],full[3]-89];
 if (phone.matches && mobileRegion === 'backbone') view = [0,92,655,691];
 if (phone.matches && mobileRegion === 'attention') view = [647,239,524,481];
 svg.setAttribute('viewBox',view.join(' '));
 get('diagram').dataset.region = phone.matches ? mobileRegion : 'full';
 for (const button of host.querySelectorAll('[data-region]'))
  button.setAttribute('aria-pressed',String(button.dataset.region === mobileRegion));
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
  if (route?.length === 1) rect.dataset.sourceOp = route[0];
  rect.setAttribute('role','button');
  rect.setAttribute('tabindex','0');
  rect.setAttribute('aria-label',route ? overview.labels[id] : op.target || id);
  const activate = () => route ? openOverviewTarget(route,rect) : openOp(program,op,rect);
  rect.addEventListener('click',activate);
  rect.addEventListener('keydown',e => {
   if (e.key === 'Enter' || e.key === ' ') {e.preventDefault();activate();}
  });
  svg.append(rect);
  if ((route && box[2] > 40) || (!route && op.child)) {
   const corner = document.createElementNS(svgNS,'path');
   corner.setAttribute('class','corner');
   corner.setAttribute('d','M'+(box[0]+box[2]-16)+','+(box[1]+7)+'h8v8m-8,0 8,-8');
   svg.append(corner);
  }
 }
 figure.append(svg);
 if (overview) {
  svg.dataset.fullViewBox = svg.getAttribute('viewBox');
  frameOverview(svg);
 } else if (['rmsnorm','rope','rope_factors','core','swiglu'].includes(catalog.definitions[program.definition].level)) {
  figure.append(node('figcaption',wording('template')));
 }
}
function blockContext(program) {
 const summary = get('layer-summary');
 const isBlock = catalog.definitions[program.definition].level === 'block';
 summary.hidden = !isBlock;
 summary.replaceChildren();
 if (!isBlock) return;
 const steps = node('ol');
 steps.append(node('li',wording('attentionStep')),node('li',wording('ffnStep')));
 const shape = item => '[' + item.shape.join(', ') + ']';
 const bindings = stack[2].edge.inputs;
 const x = program.inputs['["x"]'];
 const out = program.returns['[0]'];
 const kv = program.returns['[1]'];
 const previous = program.inputs['["past_key"]'];
 const cachePath = name => bindings['["past_' + name + '"]'].replace(
  /^\["caches",(\d+),(\d+)\]$/, 'caches[$1][$2]'
 );
 const list = node('dl');
 function add(label, value) {
  const fact = node('div');
  const description = node('dd');
  description.append(node('code',value));
  fact.append(node('dt',wording(label)),description);
  list.append(fact);
 }
 const input = bindings['["x"]'].replace(/^\["x"\]$/,'x').replace(/^stack_layers_(\d+)/,'layers[$1]');
 add('layerInput',input + ' · ' + shape(x));
 add('layerOutput','x · ' + shape(out));
 add('readKv',cachePath('key') + ' / ' + cachePath('value') + ' · ' + shape(previous));
 add('writeKv','K / V · ' + shape(kv));
 summary.append(steps,node('p',wording('tensorExample')),list);
}
function layerOptions() {
 const control = get('layer-control');
 const select = get('layer-index');
 control.hidden = stack.length < 3;
 select.replaceChildren();
 if (control.hidden) return;
 const layers = Object.values(catalog.programs[stack[1].id].operations).filter(op => op.child);
 for (const [index, op] of layers.entries()) {
  const item = node('option',String(index));
  item.value = op.id;
  select.append(item);
 }
 select.value = stack[2].edge.id;
 select.onchange = () => {
  const layer = layers.find(op => op.id === select.value);
  stack = stack.slice(0,2);
  enter(layer);
 };
}
function exploreLayer() {
 const op = catalog.programs[stack[0].id].operations.stack;
 stack.push({id:op.child,label:op.target,edge:op});
 enter(Object.values(catalog.programs[op.child].operations).find(layer => layer.child));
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
 syncCallLocation();
 const program = catalog.programs[stack.at(-1).id];
 const crumbs = get('breadcrumbs');
 crumbs.replaceChildren();
 stack.forEach((frame,index) => {
  if (index === 1 && stack.length > 2) return;
  if (index) {
   const divider = node('span','›');
   divider.className = 'crumb-divider';
   divider.setAttribute('aria-hidden','true');
   crumbs.append(divider);
  }
  const current = index === stack.length-1;
  const label = index === 2 ? 'Decoder Layer ' + frame.label.split('.').at(-1) : frame.label;
  const crumb = current ? node('strong',label)
      : button(label,() => {stack = stack.slice(0,index+1); showSource = false; render();});
  if (current) crumb.setAttribute('aria-current','page');
  crumbs.append(crumb);
 });
 const root = stack.length === 1;
 const overview = root;
 get('detail-nav').hidden = root;
 layerOptions();
 get('diagram-parts').hidden = !overview;
 get('browse-layers').hidden = !root;
 get('inspector').hidden = overview && !showSource;
 draw(program,overview ? catalog.overviews[model] : null);
 blockContext(program);
 callLinks(program);
 if (overview) get('calls').hidden = true;
 inspect(program);
}
get('browse-layers').addEventListener('click',exploreLayer);
for (const button of host.querySelectorAll('[data-region]'))
 button.addEventListener('click',() => {
  mobileRegion = button.dataset.region;
  frameOverview(get('diagram').querySelector('svg'));
 });
phone.addEventListener('change',() => {
 const svg = get('diagram').querySelector('svg[data-full-view-box]');
 if (svg) frameOverview(svg);
});
new MutationObserver(() => {
 const next = currentLanguage();
 if (language === next) return;
 language = next;
 localize();
 render();
}).observe(document.documentElement,{attributes:true,attributeFilter:['lang']});

stack = [{id:catalog.root,label:document.querySelector('main h1').textContent}];
get('browse-layers').hidden = false;
localize();
const requestedCall = params.get('call');
const restored = requestedCall && restoreCall(requestedCall);
render();
const target = params.get('node');
if (!restored && Object.hasOwn(catalog.overviews[model].routes,target)) {
 const button = [...get('diagram').querySelectorAll('[data-op]')].find(item => item.dataset.op === target);
 button?.dispatchEvent(new Event('click'));
}
}
