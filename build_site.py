"""Build the public static architecture atlas from curated source-backed specs."""
from __future__ import annotations

import argparse
import html
import hashlib
import json
import shutil
import tempfile
import re
import platform
import sys
from pathlib import Path
from urllib.parse import urlsplit
from xml.etree import ElementTree

from learning_views import publish_learning
from overview_atlas import overview_spec, publish_overview
from execution import phase_report
from archdiag import validate_spec
from evidence import annotate_evidence
from semantic_graph import execution_schedule
from site_i18n import zh, source_zh, parameter_zh, localize_model
from verify_site import artifact_digests, build_fingerprint, verify, verify_manifest

ROOT=Path(__file__).resolve().parent
REPO='https://github.com/luhao-lab/llm-architecture-diagrams'
PAGE_URL='https://luhao-lab.github.io/llm-architecture-diagrams/'
ASSET_VERSIONS={name:hashlib.sha256((ROOT/'website'/name).read_bytes()).hexdigest()[:12] for name in ('style.css','app.js')}


def h(value):return html.escape(str(value),quote=True)
def read(p):return json.loads(p.read_text())
def write(p,value):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(value,encoding='utf-8')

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
    if other and other['status']=='passed':return 'Related family miniature checked'
    if item['id']=='qwen4_35b_a3b':return '5 mechanisms blind-tested'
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


def model_preview(item,figure_count):
    """Shared model overview component at the top of every model atlas."""
    scope=item['scope'].rstrip('.')
    scope_zh=item['scope_zh'].rstrip('。')
    parameters=(item['parameters'] or '—').split(' · ')
    parameters_zh=(item['parameters_zh'] or '—').split(' · ')
    parameter_details=f'<span class="fact-detail">{translated(" · ".join(parameters[1:])," · ".join(parameters_zh[1:]))}</span>' if len(parameters)>1 else ''
    facts=''.join(f'<div class="fact"><span class="fact-label">{translated(label)}</span><b>{h(value)}</b></div>' for label,value in [('Layers / blocks',item['layers']),('Hidden size',f"{item['hidden']:,}" if isinstance(item['hidden'],int) else item['hidden']),('Reported context' if item.get('context_display') and 'report' in item['context_display'] else 'Configured context',item['context'])])
    facts+=f'<div class="fact parameter-fact"><span class="fact-label">{translated("Parameters")}</span><b>{translated(parameters[0],parameters_zh[0])}</b>{parameter_details}</div>'
    overview=item.get('coverage')=='overview'
    download_label='Download overview PDF' if overview else 'Download atlas PDF'
    analytical='' if overview else translated('Analytical estimates use logical tensor contracts; no measured latency or checkpoint-weight inference.')
    notes=f'<p class="preview-scope">{translated(item["notes"],item.get("notes_zh",item["notes"]))}</p>' if item.get('notes') else ''
    provenance=[]
    if item.get('repository_created'):
        provenance.append(f'<a href="{h(item["repository_date_source"])}">{translated("Repository created")} {h(item["repository_created"])}</a>')
    if item.get('claim_count'):
        provenance.append(translated(f'{item["claim_count"]} node-level claims',f'{item["claim_count"]} 项节点级证据'))
    if item.get('blind_cases'):
        provenance.append(translated(f'{item["blind_cases"]} reduced image-to-code cases',f'{item["blind_cases"]} 个图到代码精简案例'))
    if item.get('backbone_checks'):
        provenance.append(translated(f'{item["backbone_checks"]} backbone control-flow checks',f'{item["backbone_checks"]} 个主干控制流检查'))
    provenance_html=f'<p class="preview-scope">{" · ".join(provenance)}</p>' if provenance else ''
    return f'''<section class="model-preview" id="model-preview" aria-labelledby="model-preview-heading"><div class="preview-topline"><h2 id="model-preview-heading">{translated('Model Preview')}</h2><span class="preview-family">{translated(item['family'],item['family_zh'])}</span></div>
<div class="model-title"><div><h1>{h(item['name'])}</h1><p class="lede">{translated(item['architecture'],item['architecture_zh'])}</p></div>
<div class="actions"><a class="action primary" href="learning_atlas.pdf">{translated(download_label)}</a><a class="action" data-page-link href="../../compare.html?a={h(item['id'])}">{translated('Compare')}</a><a class="action" href="spec.json">{translated('JSON spec')}</a></div></div>
<div class="facts">{facts}</div><div class="preview-evidence"><p class="badge">{translated(item['runtime_label'],item['runtime_label_zh'])} · {translated(f'{figure_count} learning diagrams',f'{figure_count} 张学习图')}</p><p class="preview-scope">{translated(scope+'.',scope_zh+'。')} {analytical}</p>{provenance_html}{notes}</div></section>'''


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


def model_page(item,spec,manifest,destination):
    cards=[];lookup={m['id']:m for m in spec['modules']+spec.get('learning_scopes',[])}
    for section,views in manifest['views'].items():
        for v in views:
            file=Path(v['file']).with_suffix('.svg').as_posix();anchor=view_anchor(v);label=v['label'];module=lookup.get(Path(file).stem)
            links=source_evidence(module) if module and section in {'mechanisms','additional scopes'} else ''
            caption=links+(claim_evidence(module) if module and section=='mechanisms' else '')
            alt=translation_attr('alt',spec['title']+' — '+label,spec['title']+' — '+zh(label))
            svg=ElementTree.parse(destination/file).getroot()
            dimensions=f'width="{h(svg.attrib["width"])}" height="{h(svg.attrib["height"])}"'
            cards.append(f'<section class="diagram-card" id="{h(anchor)}"><div class="diagram-head"><h3>{translated(label)}</h3><a class="action" href="{h(file)}" target="_blank" rel="noopener">{translated("Full-size SVG")}</a></div><a class="diagram-image" href="{h(file)}" target="_blank" rel="noopener"><img loading="{"eager" if section=="architecture" else "lazy"}" src="{h(file)}" {dimensions} {alt}></a>{caption}</section>')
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
    preview=model_preview(item,len(cards))
    evidence_links=f'<a href="canonical_ir.json">{translated("Canonical architecture IR")}</a>'
    if item.get('coverage')!='overview':
        evidence_links+=f' · <a href="execution.json">{translated("Execution contracts")}</a> · <a href="comparison.json">{translated("Analytical comparison data")}</a>'
    viewer=f'''<dialog id="diagram-viewer" aria-label="Diagram viewer"><div class="viewer-toolbar"><button type="button" data-zoom="fit">{translated('Fit width')}</button><button type="button" data-zoom="out" aria-label="Zoom out">−</button><button type="button" data-zoom="in" aria-label="Zoom in">+</button><output id="zoom-value">100%</output><button type="button" data-viewer-close>{translated('Close')}</button></div><div class="viewer-scroll"><img id="viewer-image" alt=""></div></dialog>'''
    return page(item['name'],f'''<div class="model-nav"><a data-page-link href="../../index.html">{translated('← All models')}</a></div>
{preview}<div class="model-layout">{chapter_navigation(manifest)}
<div>{''.join(cards)}<section class="sources" id="sources"><h3>{translated('Sources & scope')}</h3><ul>{''.join(sources)}</ul><p>{evidence_links}</p><p>{translated(item['scope'],item['scope_zh'])}</p></section></div></div>{viewer}''','../../')


def mechanisms_page(models):
    names=sorted({tag for model in models for tag in model['mechanisms']},key=str.casefold)
    groups=[]
    for name in names:
        matches=[model for model in models if name in model['mechanisms']]
        links=''.join(f'<li><a data-page-link href="models/{h(model["id"])}/">{h(model["name"])}</a><small>{translated(model["family"],model["family_zh"])}</small></li>' for model in matches)
        groups.append(f'<section class="mechanism-group"><h2>{translated(name)} <small>{len(matches)}</small></h2><ul>{links}</ul></section>')
    return page('Mechanism index',f'''<h1>{translated('Mechanism index')}</h1><p class="lede">{translated('Explore models sharing the same architecture mechanism.')}</p><div class="mechanism-grid">{''.join(groups)}</div>''')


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
    return page('Model gallery',f'''<section class="hero"><div><h1>{translated('Explore LLM architectures.')}</h1><p class="lede">{translated('Follow the model from tokens to logits. Expand the important mechanisms, inspect state and cache contracts, and compare how modern language models work.')}</p></div><div class="stats"><div><strong>{len(models)}</strong><small>{translated('Models')}</small></div><div><strong>{len(families)}</strong><small>{translated('Families')}</small></div><div><strong>{views}</strong><small>{translated('Diagrams')}</small></div></div></section>
<p class="coverage-summary">{translated(f'{full} full atlases · {len(models)-full} architecture overviews',f'{full} 个完整图册 · {len(models)-full} 个架构概览')} · <a href="#release-watch">{translated('2 release watches','2 个待公开模型')}</a></p><div class="toolbar"><input type="search" id="search" {translation_attr('placeholder','Search models, mechanisms…')} {translation_attr('aria-label','Search models')}><select id="family" {translation_attr('aria-label','Filter by model family')}><option value="" data-zh="{h(zh('All families'))}">All families</option>{options(families)}</select><select id="mechanism" {translation_attr('aria-label','Filter by mechanism')}><option value="" data-zh="{h(zh('All mechanisms'))}">All mechanisms</option>{options(mechanisms)}</select><select id="coverage" {translation_attr('aria-label','Filter by diagram coverage')}><option value="" data-zh="全部图册">All coverage</option><option value="full" data-zh="完整图册">Full atlases</option><option value="overview" data-zh="架构概览">Architecture overviews</option></select><select id="sort" {translation_attr('aria-label','Sort models')}><option value="featured" data-zh="推荐顺序">Featured</option><option value="newest" data-zh="配置仓库创建日期（从新到旧）">Newest repository</option><option value="family" data-zh="模型家族">Family</option></select><a class="action" data-page-link href="compare.html">{translated('Compare two models')}</a></div><div id="count" class="results-count">{len(models)} models</div><div class="grid">{''.join(cards)}</div><p class="empty" id="empty">{translated('No models match these filters.')}</p>{watch}''')


def compare_page(models):
    options=lambda default: ''.join(f'<option value="{h(m["id"])}"{" selected" if m["id"]==default else ""}>{h(m["name"])}</option>' for m in models)
    data=json.dumps(models,ensure_ascii=False).replace('<','\\u003c')
    return page('Compare models',f'''<h1>{translated('Compare models')}</h1><p class="lede">{translated('Compare architecture, state and modeled decode arithmetic with consistent assumptions.')}</p>
<div class="compare-controls"><label>{translated('Model A')}<select id="model-a">{options('qwen4_35b_a3b')}</select></label><label>{translated('Model B')}<select id="model-b">{options('qwen3_8_flash_next')}</select></label></div>
<div class="note">{translated('Same scenario: batch 1, 4,096 prompt tokens, one decode token, two bytes per activation. Only declared state and modeled arithmetic are counted; unavailable or partial coverage is indicated. These are analytical estimates.')}</div><div id="compare-thumbs" class="compare-thumbs"></div><div class="table-wrap"><table class="compare-table"><thead><tr><th>{translated('Property')}</th><th id="head-a">Model A</th><th id="head-b">Model B</th></tr></thead><tbody id="compare-body"></tbody></table></div><script type="application/json" id="compare-data">{data}</script>''')


RENDER_INPUTS = ('archdiag.py', 'semantic_graph.py', 'figure.py', 'learning_views.py',
                 'execution.py', 'visual_review.py', 'visual_primitives.py',
                 'overview_atlas.py', 'schedule_views.py', 'adapters.py', 'catalog_adapters.py', 'evidence.py')


def render_environment():
    import fitz
    return {'format': 2, 'python': platform.python_version(), 'platform': sys.platform,
            'pymupdf': fitz.VersionBind,
            'renderer': {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                         for name in RENDER_INPUTS}}


def build(output, only=None, web_only=False, incremental=False):
    """Build and verify a complete site in staging before replacing the published tree."""
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.atlas-build-', dir=output.parent) as directory:
        staging = Path(directory)/'site'
        build_staged(staging, output, only, web_only, incremental)
        backup = Path(directory)/'previous'
        if output.exists():
            output.rename(backup)
        try:
            staging.rename(output)
        except BaseException:
            if backup.exists():
                backup.rename(output)
            raise


def load_catalog_specs():
    full_catalog=read(ROOT/'examples/catalog.json')
    overview_catalog=read(ROOT/'examples/overview_catalog.json') if (ROOT/'examples/overview_catalog.json').exists() else []
    full_ids={item['id'] for item in full_catalog}
    overview_catalog=[{**item,'coverage':'overview'} for item in overview_catalog if item['id'] not in full_ids]
    catalog=overview_catalog+full_catalog
    if len({item['id'] for item in catalog})!=len(catalog):
        raise ValueError('Duplicate model IDs in catalog')
    featured=['qwen4_35b_a3b','minimax_m4','amazon_ergo','olmicro_2_7b','inkling_2_mini']
    catalog.sort(key=lambda item:featured.index(item['id']) if item['id'] in featured else len(featured))
    specs={item['id']:validate_spec(read(ROOT/'examples/specs'/f'{item["spec"]}.json')) for item in full_catalog}
    specs.update({item['id']:overview_spec(item) for item in overview_catalog})
    specs={item['id']:annotate_evidence(specs[item['id']],item,ROOT) for item in catalog}
    return catalog,specs


def build_staged(output, previous, only, web_only, incremental):
    catalog,specs=load_catalog_specs()
    runtime=read(ROOT/'validation/runtime_report.json') if (ROOT/'validation/runtime_report.json').exists() else {}
    blind=read(ROOT/'validation/blind_multifamily_round2.json') if (ROOT/'validation/blind_multifamily_round2.json').exists() else {}
    blind_by_model={model:blind.get('mechanisms',{}).get(name) for model,name in
                    [('gpt_oss_20b','sink'),('deepseek_v3_2','indexer'),('glm_5','router'),('nemotron_3_nano','mamba')]}
    if (ROOT/'validation/blind_scores_round2.json').is_file():
        blind_by_model['qwen4_35b_a3b']=read(ROOT/'validation/blind_scores_round2.json')
    backbone=read(ROOT/'validation/blind_backbone.json').get('models',{}) if (ROOT/'validation/blind_backbone.json').is_file() else {}
    output.mkdir(parents=True,exist_ok=True)
    for asset in ['style.css','app.js']:shutil.copy2(ROOT/'website'/asset,output/asset)
    write(output/'.nojekyll','')
    selected=set(only or specs)
    if not selected <= specs.keys():
        raise ValueError(f'Unknown model IDs: {sorted(selected-specs.keys())}')
    environment=render_environment()
    models=[];checks=[]
    for item in catalog:
        slug=item['id'];spec=specs[slug];main=spec['main'];context=main.get('context');tokens=min(4096,context-1) if context else 4096
        destination=output/'models'/slug;destination.mkdir(parents=True,exist_ok=True)
        overview=item.get('coverage')=='overview'
        reference=specs.get(item.get('reference',''))
        fingerprint=build_fingerprint(spec,reference,tokens,environment)
        old=previous/'models'/slug
        must_reuse=web_only or slug not in selected
        manifest=None
        if must_reuse or incremental:
            try:
                candidate=read(old/'manifest.json')
                if candidate.get('build_fingerprint')!=fingerprint or read(old/'spec.json')!=spec:
                    raise ValueError('build inputs changed')
                verify_manifest(old,candidate)
                manifest=candidate
            except (OSError,ValueError,KeyError,AssertionError) as exc:
                if must_reuse:
                    raise ValueError(f'{slug}: cannot reuse atlas ({exc}); run a full or incremental build') from exc
        if manifest is not None:
            for name in manifest['artifact_sha256']:
                target=destination/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(old/name,target)
            shutil.copy2(old/'manifest.json',destination/'manifest.json')
        else:
            with tempfile.TemporaryDirectory(prefix='atlas-') as directory:
                temp=Path(directory)
                manifest=publish_overview(spec,temp) if overview else publish_learning(spec,temp,prompt_tokens=tokens,reference=reference,pdf=True)
                defects={k:v for k,v in manifest['reviews'].items() if v['quality']!='passed'}
                if defects:raise RuntimeError(f'{slug}: diagram review failed: {list(defects)}')
                for name in ['canonical_ir.json','learning_atlas.pdf']+([] if overview else ['execution.json','comparison.json']):
                    shutil.copy2(temp/name,destination/name)
                for file in manifest['reviews']:
                    target=destination/file;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(temp/file,target)
            for views in manifest['views'].values():
                for view in views:view['file']=Path(view['file']).with_suffix('.svg').as_posix()
            for review in manifest['reviews'].values():review.pop('png',None)
            write(destination/'spec.json',json.dumps(spec,ensure_ascii=False,indent=2)+'\n')
            manifest['build_fingerprint']=fingerprint
            manifest['build_environment']=environment
            manifest['artifact_sha256']=artifact_digests(destination,manifest)
            write(destination/'manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
        report=None if overview else phase_report(spec,'decode',prompt_tokens=tokens)
        if overview:
            # Keep only display metadata in the public catalog; specs carry the graph.
            item={key:value for key,value in item.items() if key not in {'modules','module_evidence','sources','blocks','execution','attention','ffn','attention_refs','ffn_refs','schedule','block_label','pattern','block_types','main_side_paths'}}
        schedule=execution_schedule(main)
        row={**item,'name':spec['title'],'layers':main.get('layers','—'),'hidden':main.get('hidden','—'),'context':item.get('context_display') or (f'{context:,}' if context else '—'),
             'parameters':item.get('parameters') or spec.get('parameter_summary') or '', 'runtime_label':runtime_label(item,runtime),
             'views':len(manifest['reviews']),'mechanism_text':' · '.join(item['mechanisms']),
             'state_mib':round(report['known_persistent_state_bytes_after']/2**20,2) if report else None,'decode_gflops':round(report['known_forward_flops']/1e9,3) if report else None,
             'state_coverage':report['coverage']['persistent_state']['status'] if report else 'unavailable',
             'compute_coverage':report['coverage']['forward_cost']['status'] if report else 'unavailable',
             'comparison_prompt_tokens':tokens if report else None,
             'parameter_layers':schedule.get('independent_parameter_layers'),
             'executed_layers':schedule.get('executed_layers'),
             'config_snapshot_status':spec['evidence_contract']['configuration']['status'],
             'claim_count':sum(len(m.get('claims',[])) for m in spec['modules'])}
        if not overview:
            row['source_url']=spec['sources'][1].get('url')
            row['config_url']=spec['sources'][0].get('url')
        if blind_result:=blind_by_model.get(slug):
            row['blind_cases']=f"{blind_result['passed']}/{blind_result['total']}"
        if backbone_result:=backbone.get(slug):
            passed=int(backbone_result['schedule'])+sum(c['passed'] for c in backbone_result['cases'])
            row['backbone_checks']=f"{passed}/{1+len(backbone_result['cases'])}"
        row=localize_model(row)
        write(destination/'index.html',model_page(row,spec,manifest,destination));models.append(row)
        checks.append({'id':slug,'views':len(manifest['reviews']),'reviews':{k:v['quality'] for k,v in manifest['reviews'].items()}})
        print(f'{slug}: {row["views"]} reviewed views',flush=True)
    if not models:raise ValueError('No catalog models selected')
    write(output/'index.html',home(models));write(output/'compare.html',compare_page(models));write(output/'mechanisms.html',mechanisms_page(models));write(output/'catalog.json',json.dumps(models,ensure_ascii=False,indent=2)+'\n')
    write(output/'quality.json',json.dumps({'models':checks,'total_views':sum(m['views'] for m in models),'scope':'Rendered geometry; runtime and blind-test evidence recorded separately'},indent=2)+'\n')
    verify(output,expected_ids=set(specs),expected_specs=specs,expected_renderer=environment['renderer'])
    print(f'{len(models)} models, {sum(m["views"] for m in models)} views',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'docs');p.add_argument('--only',nargs='+');p.add_argument('--web-only',action='store_true',help='Regenerate UI from existing verified atlas files');p.add_argument('--incremental',action='store_true',help='Reuse verified views for unchanged specifications');a=p.parse_args();build(a.output,a.only,a.web_only,a.incremental)
