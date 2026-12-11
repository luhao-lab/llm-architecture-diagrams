"""Compose the public atlas's static HTML pages."""
from __future__ import annotations

import html
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit
from xml.etree import ElementTree

from llm_architecture_diagrams.site.i18n import zh, source_zh
from llm_architecture_diagrams.site.preview import metrics, components

from llm_architecture_diagrams.paths import STATIC
REPO='https://github.com/luhao-lab/llm-architecture-diagrams'
PAGE_URL='https://luhao-lab.github.io/llm-architecture-diagrams/'
ASSET_VERSIONS={name:hashlib.sha256((STATIC/name).read_bytes()).hexdigest()[:12] for name in ('style.css','app.js')}


def h(value):return html.escape(str(value),quote=True)

def translated(text, chinese=None):
    """Wrap a leaf label in language metadata; English is the static default."""
    chinese=zh(text) if chinese is None else chinese
    return f'<span data-zh="{h(chinese)}">{h(text)}</span>'


def translation_attr(attribute, text, chinese=None):
    chinese=zh(text) if chinese is None else chinese
    return f'{attribute}="{h(text)}" data-zh-{attribute}="{h(chinese)}"'


def page(title,body,relative=''):
    project='LLM Architecture Diagrams'
    description='Source-backed LLM architecture diagrams, mechanism breakdowns, and execution costs.'
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title data-zh="{h(zh(title)+' | '+zh(project))}">{h(title)} | {project}</title>
<meta name="description" {translation_attr('content',description)}>
<link rel="stylesheet" href="{relative}style.css?v={ASSET_VERSIONS['style.css']}"><script defer src="{relative}app.js?v={ASSET_VERSIONS['app.js']}"></script></head>
<body><header><nav><a class="brand" data-page-link href="{relative}index.html">{translated(project)}</a>
<div class="navlinks"><a data-page-link href="{relative}index.html">{translated('Models')}</a><a data-page-link href="{relative}mechanisms.html">{translated('Mechanisms')}</a>
<a data-page-link href="{relative}compare.html">{translated('Compare')}</a><a href="{REPO}">GitHub</a>
<div class="language-switch" role="group" aria-label="Language / 语言"><button type="button" data-language="en" aria-pressed="true" lang="en" aria-label="English">EN</button><button type="button" data-language="zh" aria-pressed="false" lang="zh-CN" aria-label="简体中文">中文</button></div></div></nav></header>
<main>{body}</main><footer class="footer">{translated('Source-backed learning atlas · open source')}<a href="{REPO}/blob/main/README.md" data-readme-link>{translated('Methodology & reproducibility')}</a></footer></body></html>'''


def runtime_label(item, runtime):
    if item.get('coverage') == 'overview':
        return 'Technical report overview' if item.get('status') == 'report-reviewed' else 'Architecture overview'
    own=runtime.get('models',{}).get(item['id'])
    if own and own['status']=='passed':return 'Miniature runtime checked'
    if own and own['status']=='unavailable':return 'Source reviewed; runtime unavailable'
    family=item.get('runtime_fixture')
    other=runtime.get('models',{}).get(family)
    if other and other['status']=='passed' and other.get('binding',{}).get('source_sha256')==item.get('source_sha256'):return 'Related family miniature checked'
    if item['id']=='qwen4_35b_a3b':return '5 mechanisms historically blind-tested'
    return 'Source reviewed'


def source_evidence(module):
    """Keep each source link available in compact, initially collapsed groups."""
    groups={};seen=set()
    for evidence in module.get('evidence',[]):
        ref=evidence.get('ref','Source implementation')
        url=evidence.get('url','')
        if not url.startswith('https://'):
            continue
        start,end=evidence.get('start'),evidence.get('end')
        if start and '#L' not in url:
            url+=f'#L{start}-L{end or start}'
        if (ref,url) in seen:
            continue
        seen.add((ref,url))
        symbol=ref.split(':',1)[-1]
        owner,separator,method=symbol.rpartition('.')
        filename=Path(urlsplit(url).path).name
        group=(filename,owner if separator else filename)
        if start:
            lines=f'L{start}' + (f'–{end}' if end and end!=start else '')
        else:
            lines=urlsplit(url).fragment.replace('-L','–')
        line_label=f'<small>{h(lines)}</small>' if lines else ''
        groups.setdefault(group,[]).append(f'<a class="source-method" href="{h(url)}" title="{h(ref)}" target="_blank" rel="noopener"><code>{h(method if separator else symbol)}</code>{line_label}</a>')
    if not seen:
        return ''
    rendered=[]
    for (filename,owner),links in groups.items():
        rendered.append(f'<div class="source-group"><div class="source-owner" title="{h(filename)}">{h(owner)}</div><div class="source-methods">{"".join(links)}</div></div>')
    label='Context references' if module.get('evidence_scope')=='context' else 'Source references'
    return f'''<details class="source-references"><summary><span class="source-summary-label">{translated(label)}<span class="source-count">{len(seen)}</span></span></summary><div class="source-groups">{''.join(rendered)}</div></details>'''


def claim_evidence(module):
    claims=module.get('claims',[])
    if not claims:
        return ''
    items=[]
    for claim in claims:
        evidence=claim['evidence'];start,end=evidence['start'],evidence['end']
        url=evidence['url']+f'#L{start}-L{end}'
        items.append(f'<li>{h(claim["statement"])} <a href="{h(url)}" target="_blank" rel="noopener">L{start}–{end}</a></li>')
    return f'<details class="claim-evidence"><summary>{translated("Node-level source evidence")} · {len(claims)}</summary><ul>{"".join(items)}</ul></details>'


def model_preview(item,spec,manifest,figure_count):
    """Shared model overview component at the top of every model atlas."""
    scope=item['scope'].rstrip('.')
    scope_zh=item['scope_zh'].rstrip('。')
    facts=[]
    for label,value,value_zh,detail,detail_zh in metrics(item,spec['main']):
        detail_html=f'<small>{translated(detail,detail_zh)}</small>' if detail else ''
        facts.append(f'<div><dt>{translated(label)}</dt><dd>{translated(value,value_zh)}</dd>{detail_html}</div>')
    targets={Path(view['file']).stem:view_anchor(view) for view in manifest['views'].get('mechanisms',[])}
    cards=[]
    for category,label,entries in components(spec):
        rendered=[]
        for title,detail,module_id in entries:
            name=translated(title)
            if module_id in targets:
                name=f'<a href="#{h(targets[module_id])}">{name}</a>'
            description=f'<p class="preview-module-detail">{translated(detail)}</p>' if detail else ''
            rendered.append(f'<div class="preview-module-entry"><h4>{name}</h4>{description}</div>')
        cards.append(f'<article class="preview-module preview-module-{h(category)}"><h3 class="preview-module-label"><span aria-hidden="true"></span>{translated(label)}</h3>{"".join(rendered)}</article>')
    architecture=f'<h3 class="preview-components-heading">{translated("Architecture components")}</h3><div class="preview-components">{"".join(cards)}</div>'
    overview=item.get('coverage')=='overview'
    download_label='Download overview PDF' if overview else 'Download atlas PDF'
    analytical='' if overview else translated('Analytical estimates use logical tensor contracts; no measured latency or checkpoint-weight inference.')
    notes=f'<p class="preview-scope">{translated(item["notes"],item.get("notes_zh",item["notes"]))}</p>' if item.get('notes') else ''
    provenance=[]
    if item.get('repository_created'):
        provenance.append(f'<a href="{h(item["repository_date_source"])}">{translated("Repository created")} {h(item["repository_created"])}</a>')
    if item.get('architecture_review'):
        label,localized=('Adapter replay verified','适配器重建校验通过') if item['architecture_review']=='adapter-replay' else ('Version-bound source specification','已固定版本的源码架构规范')
        provenance.append(translated(label,localized))
        provenance.append(translated(f'{item["config_fact_count"]} config facts matched',f'{item["config_fact_count"]} 项配置事实吻合'))
    if item.get('claim_count'):
        provenance.append(translated(f'{item["claim_count"]} node-level claims',f'{item["claim_count"]} 项节点级证据'))
    if item.get('source_parity'):
        provenance.append(f'<a href="{REPO}/blob/main/benchmarks/expanded/report.json">{translated("Reduced source-parity check passed","精简源码数值对照通过")}</a>')
    if item.get('blind_cases'):
        if item.get('frozen_blind_image'):
            report=item.get('blind_report','benchmarks/diagram_to_code/expanded/results_round1.json')
            if item.get('related_blind_image'):
                scope=' related-variant frozen-image cases';scope_zh=' 个相关变体冻结图重建案例'
            else:
                scope=' version-bound frozen-image cases' if item.get('bound_blind_image') else ' historical frozen-image cases'
                scope_zh=' 个版本绑定的冻结图重建案例' if item.get('bound_blind_image') else ' 个历史冻结图重建案例'
            provenance.append(f'<a href="{REPO}/blob/main/{h(report)}">{translated(item["blind_cases"]+scope,item["blind_cases"]+scope_zh)}</a>')
        else:
            provenance.append(translated(f'{item["blind_cases"]} historical image-to-code cases',f'{item["blind_cases"]} 个历史图到代码案例'))
    if item.get('backbone_checks'):
        provenance.append(translated(f'{item["backbone_checks"]} historical backbone control-flow checks',f'{item["backbone_checks"]} 个历史主干控制流检查'))
    provenance_html=f'<p class="preview-scope">{" · ".join(provenance)}</p>' if provenance else ''
    return f'''<section class="model-preview" id="model-preview" aria-labelledby="model-preview-heading"><div class="preview-topline"><h2 id="model-preview-heading">{translated('Model Preview')}</h2><span class="preview-family">{translated(item['family'],item['family_zh'])}</span></div>
<div class="model-title"><div><h1>{h(item['name'])}</h1><p class="lede">{translated(item['architecture'],item['architecture_zh'])}</p></div>
<div class="actions"><a class="action primary" href="learning_atlas.pdf">{translated(download_label)}</a><a class="action" data-page-link href="../../compare.html?a={h(item['id'])}">{translated('Compare')}</a><a class="action" href="spec.json">{translated('JSON spec')}</a></div></div>
<dl class="preview-metrics" {translation_attr('aria-label','Model configuration')}>{''.join(facts)}</dl>{architecture}<details class="preview-verification"><summary>{translated(item['runtime_label'],item['runtime_label_zh'])} · {translated(f'{figure_count} learning diagrams',f'{figure_count} 张学习图')}</summary><div class="preview-evidence"><p class="preview-scope">{translated(scope+'.',scope_zh+'。')} {analytical}</p>{provenance_html}{notes}</div></details></section>'''


def view_anchor(view):
    return Path(view['file']).with_suffix('.svg').as_posix().removesuffix('.svg').replace('/','-')


def chapter_navigation(manifest):
    """Group the actual published atlas views and keep navigation labels concise."""
    views=manifest['views']
    short_labels={
        'Model dataflow':'Model dataflow',
        'Training · Prefill · Decode':'Execution overview',
        'Training dataflow':'Training',
        'Prefill dataflow':'Prefill',
        'Decode dataflow':'Decode',
        'Logical state and cost comparison':'Cost comparison',
        'N-gram Embedding (PLE)':'N-gram Embedding (PLE)',
        'Qwen Sparse Attention (QSA)':'Sparse Attention (QSA)',
        'Vision encoder and multimodal input':'Vision & multimodal',
        'Sparse Mixture of Experts':'Sparse MoE',
        'Multi-head Latent Attention':'MLA',
        'MLA with DeepSeek Sparse Attention':'MLA + DSA',
        'Local and global grouped-query attention':'Local / global GQA',
        'Grouped-query attention · NoPE':'GQA · NoPE',
        'Grouped-query attention':'GQA',
        'Window / full GQA with attention sinks':'Window / full GQA + sinks',
    }
    def entries(key):
        return [(view_anchor(view),short_labels.get(view['label'],view['label'])) for view in views.get(key,[])]
    sections=[
        ('Overview',[('model-preview','Model Preview')]+entries('architecture')),
        ('Key mechanisms',entries('mechanisms')),
        ('Additional scopes',entries('additional scopes')),
        ('Execution',entries('execution')),
        ('Analysis',entries('comparison')+[('sources','Sources & scope')]),
    ]
    known={'architecture','mechanisms','additional scopes','execution','comparison'}
    for key in views:
        if key not in known:
            sections.insert(-1,(key.title(),entries(key)))
    groups=[]
    for title,items in sections:
        if not items:
            continue
        links=''.join(f'<a class="chapter-link" href="#{h(anchor)}" data-chapter="{h(anchor)}"'+(' aria-current="location"' if anchor=='model-preview' else '')+f'>{translated(label)}</a>' for anchor,label in items)
        groups.append(f'<div class="contents-group"><div class="contents-group-label">{translated(title)}</div>{links}</div>')
    return f'''<aside class="contents" {translation_attr('aria-label','Atlas contents')}>
<div class="contents-heading">{translated('Contents')}</div><button class="contents-toggle" type="button" aria-expanded="false" aria-controls="chapter-contents"><span class="contents-toggle-text"><span class="contents-toggle-label">{translated('Contents')}</span><span class="current-chapter">Model Preview</span></span><span class="contents-chevron" aria-hidden="true"></span></button>
<div class="contents-body" id="chapter-contents">{''.join(groups)}</div></aside>'''


def state_scenario(spec):
    """Serialize exactly the same decode contracts used by the Python cost model."""
    from llm_architecture_diagrams.execution.cost import phase_report
    context=spec["main"].get("context")
    if not context or context<2:
        return None
    prompt=min(context-1,4096)
    report=phase_report(spec,"decode",prompt)
    modules={module["id"]:module for module in report["modules"]}
    states=[]
    for module in spec["modules"]:
        for state in module.get("states",[]):
            declaration=next(item for item in modules[module["id"]]["states"] if item["id"]==state["id"])
            states.append({**state,"module":module["title"],"module_zh":zh(module["title"]),
                           "label":declaration["label"],"layers":declaration["layers"],"mode":declaration["mode"]})
    if not states:
        return None
    coverage=report["coverage"]["persistent_state"]
    return {"max_prompt":context-1,"prompt":prompt,"states":states,"coverage":coverage["status"],
            "unknown_modules":[item["module"] for item in coverage["unknown_modules"]]}


def state_scenario_panel(spec):
    scenario=state_scenario(spec)
    if scenario is None:
        return ""
    data=json.dumps(scenario,ensure_ascii=False).replace("<","\\u003c")
    return f'''<section class="state-scenario" aria-labelledby="state-scenario-heading">
<div class="state-scenario-heading"><h3 id="state-scenario-heading">{translated("Explore cache and state capacity","探索缓存与状态容量")}</h3><p>{translated("Change the prompt and batch to see declared logical buffers after one decode token.","调整 Prompt 长度和 Batch，观察生成一个 Token 后的逻辑缓存与状态。")}</p></div>
<div class="state-controls"><label>{translated("Prompt tokens","Prompt Token 数")}<input id="state-prompt" type="number" inputmode="numeric" min="1" max="{scenario['max_prompt']}" value="{scenario['prompt']}"></label>
<label>{translated("Batch","Batch")}<input id="state-batch" type="number" inputmode="numeric" min="1" max="32" value="1"></label>
<label>{translated("Activation precision","激活精度")}<select id="state-dtype"><option value="2">BF16 / FP16</option><option value="4">FP32</option><option value="1">8-bit</option></select></label></div>
<div class="state-total"><span>{translated("Modeled state after decode","已建模 Decode 后状态")}</span><output id="state-total" aria-live="polite">—</output><small id="state-coverage-label"></small></div>
<div class="state-table-wrap"><table class="state-table"><thead><tr><th>{translated("Module / state","模块 / 状态")}</th><th>{translated("Logical shape × layers","逻辑 Shape × 层数")}</th><th>{translated("Capacity","容量")}</th></tr></thead><tbody id="state-rows"></tbody></table></div>
<p class="state-caption">{translated("Declared logical state only. Fixed state uses its declared precision, and windowed or grouped buffers follow their capacity rules.","仅统计声明的逻辑状态。固定状态遵循声明精度，滑窗与分组缓存按照各自容量规则计算。")}</p>
<script type="application/json" id="state-scenario-data">{data}</script></section>'''

def standard_model_reference(view):
    if not view:
        return ""
    labels={
        "parameter_layers":("Independent parameter layers","独立参数层"),
        "execution_layers":("Executed layer calls","实际执行层数"),
        "hidden_size":("Hidden size","隐藏维度"),
        "unique_parameters":("Unique parameters","独立参数量"),
        "num_attention_heads":("Query heads","Query 头数"),
        "attention_heads":("Query heads","Query 头数"),
        "num_key_value_heads":("KV heads","KV 头数"),
        "kv_heads":("KV heads","KV 头数"),
        "head_dim":("Head dimension","Head 维度"),
        "kv_rank":("Compressed KV rank","压缩 KV rank"),
        "logical_kv_bytes_per_token_bf16":("Logical BF16 KV bytes per token","每 Token 逻辑 BF16 KV 字节"),
        "logical_bf16_state_bytes_per_token":("Logical BF16 state bytes per token","每 Token 逻辑 BF16 状态字节"),
        "logical_bf16_compressed_state_bytes_per_token":("Logical compressed BF16 bytes per token","每 Token 逻辑压缩 BF16 字节"),
    }
    selected=[]
    for key,value in view.get("parameters",{}).items():
        if key in labels or isinstance(value,(int,float)) and ("bytes" in key or "layers" in key):
            label, label_zh=labels.get(key,(key.replace("_"," "),key.replace("_"," ")))
            rendered=f"{value:,}" if isinstance(value,(int,float)) else h(value)
            selected.append(f'<div><b>{h(rendered)}</b><span>{translated(label,label_zh)}</span></div>')
    facts=f'<div class="standard-model-facts">{"".join(selected)}</div>' if selected else ""
    composition = ""
    if "composition_href" in view:
        composition = f'<a class="action" data-page-link href="{h(view["composition_href"])}">{translated("Open architecture and code","打开架构与代码")}</a><a class="action" data-page-link href="{h(view["composition_decode_href"])}">{translated("Open decode diagram","打开 Decode 图")}</a>'
    svg = view.get("composition_svg", view["svg"])
    return f'''<section class="standard-full-model" id="standard-model-reference"><p class="standard-model-kicker">{translated("Executable reference · primary learning view","可执行标准实现 · 主学习视图")}</p><h2>{translated("Token → Logits: standard PyTorch composition","Token → Logits：标准 PyTorch 组合")}</h2><p>{translated(view["trace_scope"],view["trace_scope_zh"])}</p>
{facts}<a class="standard-model-image" href="{h(view.get("composition_href", svg))}" target="_blank" rel="noopener"><img loading="lazy" src="{h(svg)}" {translation_attr("alt", "Generated token-to-logits graph", "自动生成的 Token 到 Logits 计算图")}></a>
<p class="reference-note">{h(view["scope"])} · {h(view["limitations"])}</p><div class="actions">{composition}<a class="action primary" data-page-link href="{h(view["href"])}">{translated("Learn source / compare variants","学习共享源码 / 对比变体")}</a><a class="action" href="{h(view["ir_href"])}">{translated("Graph IR","计算图 IR")}</a><a class="action" href="#architecture">{translated("Source-reviewed atlas","原始源码图册")}</a></div><p class="reference-note">{translated("The legacy source-reviewed diagram and atlas remain below for detailed evidence and cost analysis.","下方保留原始源码图册、详细证据与成本分析；本节提供可执行定义的学习入口。")}</p></section>'''


def focused_model_page(item, spec, architecture, sections, sources, evidence_links, standard_links, viewer):
    """Place the interactive architecture first and preserve the atlas anchors below it."""
    gh_model = h(item["id"])
    metrics = (
        translated(f'{spec["main"]["layers"]} layers', f'{spec["main"]["layers"]} 层'),
        translated(f'Hidden {spec["main"]["hidden"]:,}', f'隐藏维度 {spec["main"]["hidden"]:,}'),
    )
    def disclosure(title, chinese, body):
        return (f'<details class="focused-disclosure"><summary>{translated(title, chinese)}</summary>'
                f'<div class="focused-disclosure-body">{body}</div></details>')

    diagrams = "".join(sections["mechanisms"])
    execution = "".join(sections["execution"])
    resources = f'<p class="focused-downloads"><a href="learning_atlas.pdf">{translated("Download atlas PDF", "下载图册 PDF")}</a>'
    resources += f'<a href="architecture.svg">{translated("Full-size SVG", "查看原始 SVG")}</a>'
    resources += f'<a href="spec.json">{translated("JSON architecture specification", "JSON 架构规范")}</a>'
    resources += f'<a data-page-link href="../../compare.html?a={gh_model}">{translated("Compare models", "模型对比")}</a></p>'
    resources += standard_links
    resources += f'<p>{translated("The full-model layout is source-reviewed. The build checks the backbone ports, per-layer KV, residual bindings, and the GQA inset across two reference traces.", "整机版式经人工审阅。构建检查两组参考执行中的主干端口、逐层 KV、残差绑定及 GQA 插图连线。")}</p>'
    resources += f'<section id="sources"><h3>{translated("Sources & scope", "来源与范围")}</h3>'
    resources += f'<ul>{"".join(sources)}</ul><p>{evidence_links}</p><p>{translated(item["scope"],item["scope_zh"])}</p></section>'
    return page(item["name"], f'''<article class="focused-model">
<div id="model-preview" class="focused-model-intro">
<h1>{h(item["name"])}</h1>
<button type="button" id="browse-layers" hidden>{translated("Explore decoder layer", "展开 Decoder 层")}</button>
<p>{translated(item["architecture"], item["architecture_zh"])} <span aria-hidden="true">·</span> {" · ".join(metrics)}</p>
</div>
{architecture}
<div class="focused-extras">
{disclosure("Mechanism diagrams", "机制详图", diagrams)}
{disclosure("Execution and costs", "执行与成本", execution)}
{disclosure("Sources and downloads", "来源与下载", resources)}
</div></article>{viewer}''', "../../")


def model_page(item,spec,manifest,destination,reference_models=(),sparse_refs=None,extended_refs=(),standard_view=None,architecture_reader=""):
    cards = []
    architecture = ""
    focused_sections = {"mechanisms": [], "execution": []}
    lookup={m['id']:m for m in spec['modules']+spec.get('learning_scopes',[])}
    for section,views in manifest['views'].items():
        for v in views:
            file=Path(v['file']).with_suffix('.svg').as_posix();anchor=view_anchor(v);label=v['label'];module=lookup.get(Path(file).stem)
            links=source_evidence(module) if module and section in {'mechanisms','additional scopes'} else ''
            caption=links+(claim_evidence(module) if module and section=='mechanisms' else '')
            if standard_view and section=="architecture" and not architecture_reader:
                caption+=f'<p class="reference-note">{translated("Source-reviewed legacy atlas; compare the generated executable reference above.","此为已有源码核对图册；上方为可执行标准定义生成的计算图。")}</p>'
            if item["id"] in reference_models and not (architecture_reader and section == "architecture"):
                reference = None
                if section == "architecture":
                    reference = ("standard-token-to-logits", "Executable PyTorch decoder", "可执行标准 PyTorch Decoder")
                elif section == "mechanisms" and module:
                    reference = {
                        "gqa": ("standard-full-gqa", "Study the shared PyTorch GQA reference", "学习共享 PyTorch GQA 标准实现"),
                        "dense": ("standard-swiglu", "Study the shared PyTorch SwiGLU reference", "学习共享 PyTorch SwiGLU 标准实现"),
                    }.get(module["id"])
                if reference:
                    target, title, chinese = reference
                    caption += f'<p class="reference-note"><a data-page-link href="../../mechanisms.html#{target}">{translated(title, chinese)}</a></p>'
            if section == "mechanisms" and module and item["id"] in (sparse_refs or {}).get(module["id"], ()):
                target, title, chinese = {
                    "moe": ("standard-moe", "Study standard PyTorch MoE", "学习标准 PyTorch MoE"),
                    "mla": ("standard-mla", "Study standard PyTorch MLA", "学习标准 PyTorch MLA"),
                }[module["id"]]
                caption += f'<p class="reference-note"><a data-page-link href="../../mechanisms.html#{target}">{translated(title, chinese)}</a></p>'
            alt=translation_attr('alt',spec['title']+' — '+label,spec['title']+' — '+zh(label))
            svg=ElementTree.parse(destination/file).getroot()
            dimensions=f'width="{h(svg.attrib["width"])}" height="{h(svg.attrib["height"])}"'
            if section == "architecture" and architecture_reader:
                architecture = (f'<section class="diagram-card focused-architecture" id="{h(anchor)}" '
                                f'{translation_attr("aria-label", label, "模型主干数据流")}>'
                                f'<div id="standard-model-reference">{architecture_reader}</div></section>')
                continue
            card = (f'<section class="diagram-card" id="{h(anchor)}"><div class="diagram-head">'
                    f'<h3>{translated(label)}</h3><a class="action" href="{h(file)}" target="_blank" rel="noopener">'
                    f'{translated("Full-size SVG")}</a></div><a class="diagram-image" href="{h(file)}" target="_blank" '
                    f'rel="noopener"><img loading="{"eager" if section=="architecture" else "lazy"}" src="{h(file)}" '
                    f'{dimensions} {alt}></a>{caption}</section>')
            cards.append(card)
            if architecture_reader:
                group = "execution" if section in {"execution", "comparison"} else "mechanisms"
                focused_sections[group].append(card)
    if item.get('coverage')!='overview':
        panel=state_scenario_panel(spec)
        if panel and architecture_reader:
            focused_sections["execution"].insert(1, panel)
        elif panel:
            execution_index = next((i for i, card in enumerate(cards) if 'id="execution"' in card), None)
            if execution_index is not None:
                cards.insert(execution_index + 1, panel)
    sources=[]
    for s in spec['sources']:
        label=translated(s['label'],source_zh(s['label']));url=s.get('url','');link=f'<a href="{h(url)}">{label}</a>' if url.startswith('https://') else label
        digest=f'<small> · sha256 {h(s["sha256"][:16])}…</small>' if s.get('sha256') else ''
        sources.append('<li>'+link+digest+'</li>')
    snapshot=item.get('source_file')
    if snapshot:sources.append(f'<li><a href="{REPO}/blob/main/{h(snapshot)}">{translated("Included reference source snapshot")}</a></li>')
    configuration=spec.get('evidence_contract',{}).get('configuration',{})
    if configuration.get('path'):
        sources.append(f'<li><a href="{REPO}/blob/main/{h(configuration["path"])}">{translated("Included configuration snapshot")}</a> · {translated(configuration["status"], "原始配置" if configuration["status"]=="exact" else "整理后的配置")}</li>')
    standard_links=""
    if extended_refs:
        rows="".join(
            f'<li><a data-page-link href="{h(link["href"])}">{h(link["title"])}</a> · {translated("Full text backbone","完整文本主干") if link["coverage"] == "full_reference" else translated("Executable fixture","可执行样本") if link["execution"] else translated("Registered scope","登记范围")}</li>'
            for link in extended_refs
        )
        standard_links=f'''<details class="model-standard-links" open><summary>{translated("Shared PyTorch references","共享 PyTorch 标准实现")}</summary><p class="reference-note">{translated("These bindings cover the indicated mechanisms; they do not by themselves imply full-model or checkpoint validation.", "这些绑定只覆盖对应机制，不自动意味着整模型或 Checkpoint 已验证。")}</p><ul>{rows}</ul></details>'''
    evidence_links=f'<a href="canonical_ir.json">{translated("Canonical architecture IR")}</a>'
    if item.get('coverage')!='overview':
        evidence_links+=f' · <a href="execution.json">{translated("Execution contracts")}</a> · <a href="comparison.json">{translated("Analytical comparison data")}</a>'
    viewer=f'''<dialog id="diagram-viewer" aria-label="Diagram viewer"><div class="viewer-toolbar"><button type="button" data-zoom="fit">{translated('Fit width')}</button><button type="button" data-zoom="out" aria-label="Zoom out">−</button><button type="button" data-zoom="in" aria-label="Zoom in">+</button><output id="zoom-value">100%</output><button type="button" data-viewer-close>{translated('Close')}</button></div><div class="viewer-scroll"><img id="viewer-image" alt=""></div></dialog>'''
    if architecture:
        return focused_model_page(item, spec, architecture, focused_sections, sources,
                                  evidence_links, standard_links.replace(' open>', '>', 1), viewer)
    preview = model_preview(item, spec, manifest, len(cards))
    return page(item['name'],f'''<div class="model-nav"><a data-page-link href="../../index.html">{translated('← All models')}</a></div>
{preview}{standard_model_reference(standard_view)}{standard_links}<div class="model-layout">{chapter_navigation(manifest)}
<div>{''.join(cards)}<section class="sources" id="sources"><h3>{translated('Sources & scope')}</h3><ul>{''.join(sources)}</ul><p>{evidence_links}</p><p>{translated(item['scope'],item['scope_zh'])}</p></section></div></div>{viewer}''','../../')


def mechanisms_page(models, reference_panel="", reader_models=()):
    if reader_models:
        groups = {
            "standard-gqa": "attn", "standard-full-gqa": "Attention",
            "standard-swiglu": "SwiGLU FFN", "standard-primitives": "norm1",
            "standard-decoder-layer": "",
            "standard-token-to-logits": "",
        }
        from urllib.parse import quote
        for anchor, node in groups.items():
            links = "".join(
                f'<a data-page-link data-reader-model="{h(model["id"])}" href="models/{h(model["id"])}/'
                f'{("?node=" + quote(node)) if node else ""}#architecture">{h(model["name"])}</a>'
                for model in models if model["id"] in reader_models
            )
            marker = f'id="{anchor}"'
            if marker not in reference_panel:
                raise ValueError(f"Missing shared PyTorch section: {anchor}")
            start = reference_panel.index(marker)
            header = "</summary>" if anchor == "standard-primitives" else "</h3>"
            end = reference_panel.index(header, start) + len(header)
            examples = f'<p class="actions">{translated("View model calls", "查看模型中的调用")} {links}</p>'
            reference_panel = reference_panel[:end] + examples + reference_panel[end:]

    names=sorted({tag for model in models for tag in model['mechanisms']},key=str.casefold)
    groups=[]
    for name in names:
        matches=[model for model in models if name in model['mechanisms']]
        links=''.join(f'<li><a data-page-link href="models/{h(model["id"])}/">{h(model["name"])}</a><small>{translated(model["family"],model["family_zh"])}</small></li>' for model in matches)
        groups.append(f'<section class="mechanism-group"><h2>{translated(name)} <small>{len(matches)}</small></h2><ul>{links}</ul></section>')
    return page('Mechanism index',f'''<h1>{translated('Mechanism index')}</h1><p class="lede">{translated('Explore models sharing the same architecture mechanism.')}</p>{reference_panel}<div class="mechanism-grid">{''.join(groups)}</div>''')


def home(models):
    families=sorted({m['family'] for m in models});mechanisms=sorted({k for m in models for k in m['mechanisms']})
    def options(values):
        return ''.join(f'<option value="{h(value)}" data-zh="{h(zh(value))}">{h(value)}</option>' for value in values)
    cards=[]
    for m in models:
        search=' '.join(m[key] for key in ('name','family','family_zh','architecture','architecture_zh','mechanism_text','mechanism_text_zh')).lower()
        url=f'models/{m["id"]}/'
        alt=translation_attr('alt',m['name']+' architecture',m['name']+' 架构图')
        cards.append(f'''<a class="card" data-page-link href="{h(url)}" data-family="{h(m['family'])}" data-date="{h(m.get('repository_created',''))}" data-name="{h(m['name'])}" data-coverage="{'overview' if m.get('coverage')=='overview' else 'full'}" data-mechanisms="{h('|'.join(m['mechanisms']))}" data-search="{h(search)}"><div class="thumb"><img loading="lazy" src="{h(url)}architecture.svg" {alt}></div><div class="card-body"><span class="family">{translated(m['family'],m['family_zh'])}</span><h3>{h(m['name'])}</h3><p>{translated(m['architecture'],m['architecture_zh'])}</p><div class="facts-mini">{translated(f"{m['layers']} layers/blocks",f"{m['layers']} 层/Block")}{translated(f"hidden {m['hidden']}",f"隐藏维度 {m['hidden']}")}<span class="status">{translated(m['runtime_label'],m['runtime_label_zh'])}</span>{f'<span class="repository-date">{h(m["repository_created"])}</span>' if m.get("repository_created") else ""}</div></div></a>''')
    views=sum(m['views'] for m in models)
    full=sum(m.get('coverage')!='overview' for m in models)
    watch=f'<section class="sources release-watch" id="release-watch"><h2>{translated("Release watch")}</h2><p>{translated("Waiting for model-specific architecture sources.")}</p><ul><li><a href="https://z.ai/blog/glm-5.4">GLM-5.4</a> · {translated("Loop Transformer; public implementation pending")}</li><li><a href="https://qwen.ai/blog/qwen4-max">Qwen4-Max</a> · {translated("Flagship model; public implementation pending")}</li></ul><a href="{REPO}/blob/main/ROADMAP.md">{translated("Coverage roadmap")}</a></section>'
    return page('Model gallery',f'''<section class="hero"><div><h1>{translated('Explore LLM architectures.')}</h1><p class="lede">{translated('Follow the model from tokens to logits. Expand the important mechanisms, inspect state and cache contracts, and compare how modern language models work.')}</p><p class="actions"><a class="action primary" data-page-link href="mechanisms.html#standard-library-index">{translated("Explore executable PyTorch library","学习可执行 PyTorch 机制库")}</a></p></div><div class="stats"><div><strong>{len(models)}</strong><small>{translated('Models')}</small></div><div><strong>{len(families)}</strong><small>{translated('Families')}</small></div><div><strong>{views}</strong><small>{translated('Diagrams')}</small></div></div></section>
<p class="coverage-summary">{translated(f'{full} full atlases · {len(models)-full} architecture overviews',f'{full} 个完整图册 · {len(models)-full} 个架构概览')} · <a href="#release-watch">{translated('2 release watches','2 个待公开模型')}</a></p><div class="toolbar"><input type="search" id="search" {translation_attr('placeholder','Search models, mechanisms…')} {translation_attr('aria-label','Search models')}><select id="family" {translation_attr('aria-label','Filter by model family')}><option value="" data-zh="{h(zh('All families'))}">All families</option>{options(families)}</select><select id="mechanism" {translation_attr('aria-label','Filter by mechanism')}><option value="" data-zh="{h(zh('All mechanisms'))}">All mechanisms</option>{options(mechanisms)}</select><select id="coverage" {translation_attr('aria-label','Filter by diagram coverage')}><option value="" data-zh="全部图册">All coverage</option><option value="full" data-zh="完整图册">Full atlases</option><option value="overview" data-zh="架构概览">Architecture overviews</option></select><select id="sort" {translation_attr('aria-label','Sort models')}><option value="featured" data-zh="推荐顺序">Featured</option><option value="newest" data-zh="配置仓库创建日期（从新到旧）">Newest repository</option><option value="family" data-zh="模型家族">Family</option></select><a class="action" data-page-link href="compare.html">{translated('Compare two models')}</a></div><div id="count" class="results-count">{len(models)} models</div><div class="grid">{''.join(cards)}</div><p class="empty" id="empty">{translated('No models match these filters.')}</p>{watch}''')


def compare_page(models):
    options=lambda default: ''.join(f'<option value="{h(m["id"])}"{" selected" if m["id"]==default else ""}>{h(m["name"])}</option>' for m in models)
    data=json.dumps(models,ensure_ascii=False).replace('<','\\u003c')
    return page('Compare models',f'''<h1>{translated('Compare models')}</h1><p class="lede">{translated('Compare architecture, state and modeled decode arithmetic with consistent assumptions.')}</p>
<div class="compare-controls"><label>{translated('Model A')}<select id="model-a">{options('qwen4_35b_a3b')}</select></label><label>{translated('Model B')}<select id="model-b">{options('qwen3_8_flash_next')}</select></label></div>
<div class="note">{translated('Same scenario: batch 1, 4,096 prompt tokens, one decode token, two bytes per activation. Only declared state and modeled arithmetic are counted; unavailable or partial coverage is indicated. These are analytical estimates.')}</div><div id="compare-thumbs" class="compare-thumbs"></div><div class="table-wrap"><table class="compare-table"><thead><tr><th>{translated('Property')}</th><th id="head-a">Model A</th><th id="head-b">Model B</th></tr></thead><tbody id="compare-body"></tbody></table></div><script type="application/json" id="compare-data">{data}</script>''')
