"""Check all local atlas links, referenced assets, manifests and vector PDF pages."""
import argparse
import hashlib
import json
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urlsplit,unquote
from llm_architecture_diagrams.paths import ROOT, DIST, STATIC, SITE_ASSETS


class PageLinks(HTMLParser):
    def __init__(self):super().__init__();self.links=[];self.ids=set()
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if 'id' in attrs:self.ids.add(attrs['id'])
        for key in ('href','src'):
            if key in attrs:self.links.append(attrs[key])


def expected_model_ids():
    return set(json.loads((ROOT/'data/catalog.json').read_text())['models'])


def artifact_digests(folder, manifest):
    names={'spec.json','canonical_ir.json','learning_atlas.pdf'} | set(manifest['reviews'])
    if manifest.get('coverage')!='overview':
        names.update(('execution.json','comparison.json'))
    return {name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in sorted(names)}


def build_fingerprint(spec, reference, tokens, environment):
    payload={'spec':spec,'reference':reference,'prompt_tokens':tokens,
             'batch':1,'activation_bytes':2,'environment':environment}
    return hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def verify_manifest(folder, manifest):
    views=[v['file'] for group in manifest['views'].values() for v in group]
    assert len(views)==len(set(views)), (folder,'duplicate views')
    assert set(views)==set(manifest['reviews']), (folder,'unreviewed or orphan views')
    assert all(x['quality']=='passed' for x in manifest['reviews'].values()), (folder,'failed geometry')
    assert len(manifest.get('build_fingerprint',''))==64, (folder,'missing build fingerprint')
    assert manifest.get('artifact_sha256')==artifact_digests(folder,manifest), (folder,'artifact digest mismatch')


def verify(root, expected_ids=None, expected_specs=None, expected_renderer=None):
    import fitz
    catalog=json.loads((root/'catalog.json').read_text());q=json.loads((root/'quality.json').read_text());total=0
    ids={model['id'] for model in catalog}
    assert len(ids)==len(catalog), 'Duplicate catalog models'
    assert ids==(expected_model_ids() if expected_ids is None else expected_ids), 'Missing or unexpected catalog models'
    assert ids=={path.name for path in (root/'models').iterdir() if path.is_dir()}, 'Catalog and model directories differ'
    quality={row['id']:row for row in q['models']}
    assert len(quality)==len(q['models']) and set(quality)==ids, 'Catalog and quality manifest differ'
    for asset in SITE_ASSETS:
        assert (root/asset).read_bytes()==(STATIC/asset).read_bytes(), (asset,'published asset differs from source')
    pages={}
    for path in root.rglob('*.html'):
        parser=PageLinks();parser.feed(path.read_text());pages[path.resolve()]=parser
    expected_pages={root/'index.html',root/'compare.html',root/'mechanisms.html'}|{root/'models'/slug/'index.html' for slug in ids}
    from llm_architecture_diagrams.reference.extended_publication import (
        load as load_extended, expected_pages as extended_pages, verify as verify_extended,
    )
    from llm_architecture_diagrams.reference.composition import publication as composition
    extended = load_extended()
    linked = composition.load()
    expected_pages |= extended_pages(root, extended) | composition.expected_pages(root, linked)
    assert set(pages)=={path.resolve() for path in expected_pages}, 'Missing or unexpected website pages'
    for p,parser in pages.items():
        for link in parser.links:
            url=urlsplit(link)
            if url.scheme or url.netloc:continue
            target=(p.parent/unquote(url.path)).resolve() if url.path else p
            if target.is_dir():target=target/'index.html'
            assert target.is_file(),(p,link)
            if url.fragment and target in pages:assert unquote(url.fragment) in pages[target].ids,(p,link)
    from llm_architecture_diagrams.reference.publication import load_decoder
    dense, _ = load_decoder()
    full_reference_ids = {row["model"] for row in dense["models"]}
    full_reference_ids.update(
        model for variant in extended["variants"] if variant.get("coverage") == "full_reference" for model in variant["models"]
    )
    for slug in ids:
        model_path = root/"models"/slug/"index.html"
        model_page = pages[model_path.resolve()]
        assert ("standard-model-reference" in model_page.ids) == (slug in full_reference_ids), (slug, "executable primary model view mismatch")
        if slug in full_reference_ids:
            markup = model_path.read_text()
            if slug in linked["models"]:
                assert "architecture-reader" in model_page.ids, (slug, "missing embedded reader")
                assert markup.index('id="architecture"') < markup.index('id="standard-model-reference"'), (slug, "reader must be inside the architecture section")
            else:
                assert markup.index('id="standard-model-reference"') < markup.index('id="architecture"'), (slug, "generated primary graph must precede the preserved legacy atlas")
    for model in catalog:
        folder=root/'models'/model['id'];m=json.loads((folder/'manifest.json').read_text())
        views=[v for group in m['views'].values() for v in group];assert len(views)==model['views']
        verify_manifest(folder,m)
        expected_files=set(m['artifact_sha256'])|{'manifest.json','index.html'}
        actual_files={p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file()}
        assert expected_files==actual_files, (folder,'missing or orphan model artifacts')
        if expected_specs is not None:
            spec=expected_specs[model['id']]
            assert json.loads((folder/'spec.json').read_text())==spec, (folder,'stale specification')
            context=spec['main'].get('context');tokens=min(4096,context-1) if context else 4096
            assert m['build_fingerprint']==build_fingerprint(spec,expected_specs.get(model.get('reference','')),tokens,m['build_environment']), (folder,'stale build inputs')
        if expected_renderer is not None:
            assert m.get('build_environment',{}).get('renderer')==expected_renderer, (folder,'stale renderer')
        assert quality[model['id']]['views']==len(views)
        assert quality[model['id']]['reviews']=={name:review['quality'] for name,review in m['reviews'].items()}
        with fitz.open(folder/'learning_atlas.pdf') as pdf:
            assert len(pdf)==len(views)
            assert {(p.rect.width,p.rect.height) for p in pdf}=={(1640,1320)}
            for p in pdf:assert p.get_xobjects()
        total+=len(views)
    from llm_architecture_diagrams.reference.publication import verify as verify_references
    verify_references(root)
    composition.verify(root, linked)
    verify_extended(root, extended)
    assert total==q['total_views']
    print(f'{len(catalog)} models, {total} views, {len(pages)} HTML pages, all local links and fixed vector PDF formats valid')


if __name__=='__main__':
    from llm_architecture_diagrams.site.build import load_catalog_specs, render_environment
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=DIST)
    _,specs=load_catalog_specs()
    verify(p.parse_args().root.resolve(),expected_ids=set(specs),expected_specs=specs,expected_renderer=render_environment()['renderer'])
