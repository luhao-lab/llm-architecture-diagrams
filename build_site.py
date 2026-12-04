"""Build the public static architecture atlas from curated source-backed specs."""
from __future__ import annotations

import argparse
import html
import json
import shutil
import tempfile
import re
from pathlib import Path

from learning_views import publish_learning
from execution import phase_report
from archdiag import validate_spec

ROOT=Path(__file__).resolve().parent
REPO='https://github.com/luhao-lab/llm-architecture-diagrams'
PAGE_URL='https://luhao-lab.github.io/llm-architecture-diagrams/'


def h(value):return html.escape(str(value),quote=True)
def read(p):return json.loads(p.read_text())
def write(p,value):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(value,encoding='utf-8')

def page(title,body,relative=''):
    return '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'+f'<title>{h(title)} | LLM Architecture Diagrams</title><meta name="description" content="Source-backed LLM architecture diagrams, mechanism breakdowns, and execution costs."><link rel="stylesheet" href="{relative}style.css"><script defer src="{relative}app.js"></script></head><body><header><nav><a class="brand" href="{relative}index.html">LLM Architecture Diagrams</a><div class="navlinks"><a href="{relative}index.html">Models</a><a href="{relative}compare.html">Compare</a><a href="{REPO}">GitHub</a></div></nav></header><main>{body}</main><footer class="footer"><span>Source-backed learning atlas · open source</span><a href="{REPO}/blob/main/README.md">Methodology &amp; reproducibility</a></footer></body></html>'


def runtime_label(item, runtime):
    own=runtime.get('models',{}).get(item['id'])
    if own and own['status']=='passed':return 'Miniature runtime checked'
    if own and own['status']=='unavailable':return 'Source reviewed; runtime unavailable'
    family=item.get('runtime_fixture')
    other=runtime.get('models',{}).get(family)
    if other and other['status']=='passed':return 'Related family miniature checked'
    if item['id']=='qwen4_35b_a3b':return '5 mechanisms blind-tested'
    return 'Source reviewed'


def source_evidence(module):
    links=[];seen=set()
    for evidence in module.get('evidence',[]):
        ref=evidence.get('ref','Source implementation');url=evidence.get('url','')
        if not url.startswith('https://'):continue
        if evidence.get('start') and '#L' not in url:url+=f"#L{evidence['start']}-L{evidence.get('end',evidence['start'])}"
        if (ref,url) not in seen:seen.add((ref,url));links.append(f'<li><a href="{h(url)}">{h(ref)}</a></li>')
    return '<ul>'+''.join(links)+'</ul>' if links else ''


def model_page(item,spec,manifest):
    cards=[];nav=[];lookup={m['id']:m for m in spec['modules']+spec.get('learning_scopes',[])}
    for section,views in manifest['views'].items():
        for v in views:
            file=Path(v['file']).with_suffix('.svg').as_posix();anchor=file.removesuffix('.svg').replace('/','-');label=v['label'];module=lookup.get(Path(file).stem)
            # Only indexed mechanism/scope pages carry per-operator source links.
            links=source_evidence(module) if module and section in {'mechanisms','additional scopes'} else ''
            caption=f'<div class="diagram-caption"><strong>Source references</strong>{links}</div>' if links else ''
            nav.append(f'<a href="#{h(anchor)}">{h(label)}</a>')
            cards.append(f'<section class="diagram-card" id="{h(anchor)}"><div class="diagram-head"><h3>{h(label)}</h3><a class="action" href="{h(file)}" target="_blank" rel="noopener">Full-size SVG</a></div><a class="diagram-image" href="{h(file)}" target="_blank" rel="noopener"><img loading="{"eager" if section=="architecture" else "lazy"}" src="{h(file)}" alt="{h(spec["title"]+" — "+label)}"></a>{caption}</section>')
    sources=[]
    for s in spec['sources']:
        label=s['label'];url=s.get('url','');link=f'<a href="{h(url)}">{h(label)}</a>' if url.startswith('https://') else h(label)
        digest=f'<small> · sha256 {h(s["sha256"][:16])}…</small>' if s.get('sha256') else ''
        sources.append('<li>'+link+digest+'</li>')
    snapshot=item.get('source_file')
    if snapshot:sources.append(f'<li><a href="{REPO}/blob/main/{h(snapshot)}">Included reference source snapshot</a></li>')
    extras=f'<p class="badge">{h(item["runtime_label"])} · {len(cards)} learning diagrams</p><div class="note">{h(item["scope"])}. Analytical estimates use logical tensor contracts; no measured latency or checkpoint-weight inference.</div>'
    facts=''.join(f'<div class="fact"><span>{h(k)}</span><b>{h(v)}</b></div>' for k,v in [('Layers / blocks',item['layers']),('Hidden size',item['hidden']),('Configured context',item['context']),('Parameters',item['parameters'] or '—')])
    return page(item['name'],f'<div class="model-nav"><a href="../../index.html">← All models</a></div><div class="model-title"><div><p class="eyebrow">{h(item["family"])}</p><h1>{h(item["name"])}</h1><p class="lede">{h(item["architecture"])}</p></div><div class="actions"><a class="action primary" href="learning_atlas.pdf">Download atlas PDF</a><a class="action" href="../../compare.html?a={h(item["id"])}">Compare</a><a class="action" href="spec.json">JSON spec</a></div></div><div class="facts">{facts}</div>{extras}<div class="model-layout"><aside class="contents" aria-label="Atlas contents"><strong>Contents</strong>{"".join(nav)}<a href="#sources">Sources &amp; scope</a></aside><div>{"".join(cards)}<section class="sources" id="sources"><h3>Sources &amp; scope</h3><ul>{"".join(sources)}</ul><p><a href="canonical_ir.json">Canonical architecture IR</a> · <a href="execution.json">Execution contracts</a> · <a href="comparison.json">Analytical comparison data</a></p><p>{h(item["scope"])}</p></section></div></div>','../../')


def home(models):
    families=sorted({m['family'] for m in models});mechanisms=sorted({k for m in models for k in m['mechanisms']})
    foptions=''.join(f'<option>{h(f)}</option>' for f in families);moptions=''.join(f'<option>{h(m)}</option>' for m in mechanisms)
    cards=[]
    for m in models:
        search=' '.join([m['name'],m['family'],m['architecture'],m['mechanism_text']]).lower()
        url=f'models/{m["id"]}/'
        cards.append(f'<a class="card" href="{h(url)}" data-family="{h(m["family"])}" data-mechanisms="{h("|".join(m["mechanisms"]))}" data-search="{h(search)}"><div class="thumb"><img loading="lazy" src="{h(url)}architecture.svg" alt="{h(m["name"])} architecture"></div><div class="card-body"><span class="family">{h(m["family"])}</span><h3>{h(m["name"])}</h3><p>{h(m["architecture"])}</p><div class="facts-mini"><span>{h(m["layers"])} layers/blocks</span><span>hidden {h(m["hidden"])}</span><span class="status">{h(m["runtime_label"])}</span></div></div></a>')
    views=sum(m['views'] for m in models)
    return page('Model gallery',f'<section class="hero"><div><h1>Explore LLM architectures.</h1><p class="lede">Follow the model from tokens to logits. Expand the important mechanisms, inspect state and cache contracts, and compare how modern language models work.</p></div><div class="stats"><div><strong>{len(models)}</strong><small>Models</small></div><div><strong>{len(families)}</strong><small>Families</small></div><div><strong>{views}</strong><small>Diagrams</small></div></div></section><div class="toolbar"><input type="search" id="search" placeholder="Search models, mechanisms…" aria-label="Search models"><select id="family" aria-label="Filter by model family"><option value="">All families</option>{foptions}</select><select id="mechanism" aria-label="Filter by mechanism"><option value="">All mechanisms</option>{moptions}</select><a class="action" href="compare.html">Compare two models</a></div><div id="count" class="results-count">{len(models)} models</div><div class="grid">{"".join(cards)}</div><p class="empty" id="empty">No models match these filters.</p>')


def compare_page(models):
    options=lambda default: ''.join(f'<option value="{h(m["id"])}"{" selected" if m["id"]==default else ""}>{h(m["name"])}</option>' for m in models)
    data=json.dumps(models,ensure_ascii=False).replace('<','\\u003c')
    return page('Compare models',f'<h1>Compare models</h1><p class="lede">Compare architecture, state and modeled decode arithmetic with consistent assumptions.</p><div class="compare-controls"><label>Model A<select id="model-a">{options("qwen4_35b_a3b")}</select></label><label>Model B<select id="model-b">{options("qwen3_8_flash_next")}</select></label></div><div class="note">Same scenario: batch 1, 4,096 prompt tokens, one decode token, two bytes per activation. Only declared state and modeled arithmetic are counted; unavailable or partial coverage is indicated. These are analytical estimates.</div><div id="compare-thumbs" class="compare-thumbs"></div><div class="table-wrap"><table class="compare-table"><thead><tr><th>Property</th><th id="head-a">Model A</th><th id="head-b">Model B</th></tr></thead><tbody id="compare-body"></tbody></table></div><script type="application/json" id="compare-data">{data}</script>')


def build(output, only=None):
    catalog=read(ROOT/'examples/catalog.json');runtime=read(ROOT/'validation/runtime_report.json') if (ROOT/'validation/runtime_report.json').exists() else {}
    output.mkdir(parents=True,exist_ok=True)
    for asset in ['style.css','app.js']:shutil.copy2(ROOT/'website'/asset,output/asset)
    write(output/'.nojekyll','')
    specs={item['id']:validate_spec(read(ROOT/'examples/specs'/f'{item["spec"]}.json')) for item in catalog}
    models=[];checks=[]
    for item in catalog:
        slug=item['id'];spec=specs[slug];main=spec['main'];context=main.get('context');tokens=min(4096,context-1) if context else 4096
        if only and slug not in only:continue
        destination=output/'models'/slug;destination.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='atlas-') as directory:
            temp=Path(directory);ref=specs.get(item.get('reference',''))
            manifest=publish_learning(spec,temp,prompt_tokens=tokens,reference=ref,pdf=True)
            defects={k:v for k,v in manifest['reviews'].items() if v['quality']!='passed'}
            if defects:raise RuntimeError(f'{slug}: diagram review failed: {list(defects)}')
            for name in ('canonical_ir.json','execution.json','comparison.json','learning_atlas.pdf'):
                shutil.copy2(temp/name,destination/name)
            for file in manifest['reviews']:
                target=destination/file;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(temp/file,target)
        for views in manifest['views'].values():
            for view in views:view['file']=Path(view['file']).with_suffix('.svg').as_posix()
        for review in manifest['reviews'].values():review.pop('png',None)
        write(destination/'manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
        write(destination/'spec.json',json.dumps(spec,ensure_ascii=False,indent=2)+'\n')
        report=phase_report(spec,'decode',prompt_tokens=tokens)
        row={**item,'name':spec['title'],'layers':main.get('layers','—'),'hidden':main.get('hidden','—'),'context':f'{context:,}' if context else '—',
             'parameters':item.get('parameters') or spec.get('parameter_summary') or '', 'runtime_label':runtime_label(item,runtime),
             'views':len(manifest['reviews']),'mechanism_text':' · '.join(item['mechanisms']),
             'state_mib':round(report['known_persistent_state_bytes_after']/2**20,2),'decode_gflops':round(report['known_forward_flops']/1e9,3),
             'state_coverage':report['coverage']['persistent_state']['status']}
        write(destination/'index.html',model_page(row,spec,manifest));models.append(row)
        checks.append({'id':slug,'views':len(manifest['reviews']),'reviews':{k:v['quality'] for k,v in manifest['reviews'].items()}})
        print(f'{slug}: {row["views"]} reviewed views',flush=True)
    if not models:raise ValueError('No catalog models selected')
    write(output/'index.html',home(models));write(output/'compare.html',compare_page(models));write(output/'catalog.json',json.dumps(models,ensure_ascii=False,indent=2)+'\n')
    write(output/'quality.json',json.dumps({'models':checks,'total_views':sum(m['views'] for m in models),'scope':'Rendered geometry; runtime and blind-test evidence recorded separately'},indent=2)+'\n')
    print(f'{len(models)} models, {sum(m["views"] for m in models)} views',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'docs');p.add_argument('--only',nargs='+');a=p.parse_args();build(a.output,a.only)
