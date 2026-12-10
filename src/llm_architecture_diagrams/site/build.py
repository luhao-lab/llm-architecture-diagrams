"""Transactional generation of the complete static architecture atlas."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import sys
import tempfile
from pathlib import Path

from llm_architecture_diagrams.paths import ROOT, STATIC, DIST, BENCHMARKS
from llm_architecture_diagrams.registry.catalog import load_catalog_specs, read_json
from llm_architecture_diagrams.rendering.atlas import publish_learning, make_index
from llm_architecture_diagrams.rendering.overview import publish_overview
from llm_architecture_diagrams.execution.cost import phase_report
from llm_architecture_diagrams.core.semantic_graph import execution_schedule
from llm_architecture_diagrams.site.i18n import localize_model
from llm_architecture_diagrams.site.pages import home, compare_page, mechanisms_page, model_page, runtime_label
from llm_architecture_diagrams.site.verify import artifact_digests, build_fingerprint, verify, verify_manifest


def read(path):
    return read_json(path)


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(value,encoding="utf-8")


PACKAGE = Path(__file__).resolve().parents[1]
RENDER_INPUTS = tuple(sorted(path.relative_to(PACKAGE).as_posix()
                             for section in ('core','rendering','execution','adapters','evidence','registry')
                             for path in (PACKAGE/section).glob('*.py')))


def render_environment():
    import fitz
    return {'format': 2, 'python': platform.python_version(), 'platform': sys.platform,
            'pymupdf': fitz.VersionBind,
            'renderer': {name: hashlib.sha256((PACKAGE/name).read_bytes()).hexdigest()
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


def scenario_tokens(spec):
    context=spec['main'].get('context')
    return min(4096,context-1) if context else 4096


def publish_model(spec, item, reference, destination, environment):
    """The same registered model artifacts are used by CLI and website."""
    destination.mkdir(parents=True,exist_ok=True)
    overview=item['coverage']=='overview'
    tokens=scenario_tokens(spec)
    with tempfile.TemporaryDirectory(prefix='atlas-') as directory:
        temp=Path(directory)
        manifest=publish_overview(spec,temp) if overview else publish_learning(spec,temp,prompt_tokens=tokens,reference=reference,pdf=True)
        defects={k:v for k,v in manifest['reviews'].items() if v['quality']!='passed'}
        if defects:
            raise RuntimeError(f"{item['id']}: diagram review failed: {list(defects)}")
        for name in ['canonical_ir.json','learning_atlas.pdf']+([] if overview else ['execution.json','comparison.json']):
            shutil.copy2(temp/name,destination/name)
        for file in manifest['reviews']:
            target=destination/file
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(temp/file,target)
    for views in manifest['views'].values():
        for view in views:
            view['file']=Path(view['file']).with_suffix('.svg').as_posix()
    for review in manifest['reviews'].values():
        review.pop('png',None)
    write(destination/'spec.json',json.dumps(spec,ensure_ascii=False,indent=2)+'\n')
    manifest['build_fingerprint']=build_fingerprint(spec,reference,tokens,environment)
    manifest['build_environment']=environment
    manifest['artifact_sha256']=artifact_digests(destination,manifest)
    write(destination/'manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    verify_manifest(destination,manifest)
    return manifest


def render_registered(slug, output):
    catalog,specs=load_catalog_specs()
    item=next((row for row in catalog if row['id']==slug),None)
    if item is None:
        raise ValueError(f'Unknown model ID: {slug}')
    spec=specs[slug]
    reference=specs.get(item.get('reference',''))
    output=Path(output).resolve()
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.atlas-model-',dir=output.parent) as directory:
        staging=Path(directory)/'model'
        manifest=publish_model(spec,item,reference,staging,render_environment())
        write(staging/'index.html',make_index(spec,manifest))
        backup=Path(directory)/'previous'
        if output.exists():
            output.rename(backup)
        try:
            staging.rename(output)
        except BaseException:
            if backup.exists():
                backup.rename(output)
            raise
    return manifest


def bound_benchmark(path, specs, runner):
    """Publish checked status only for the reviewed inputs and actual runner."""
    if not path.is_file():
        return {}
    from llm_architecture_diagrams.evidence.architecture import benchmark_binding
    report=read(path)
    runner_path=ROOT/'src/llm_architecture_diagrams/benchmarks'/f'{runner}.py'
    if report.get('benchmark_sha256')!=hashlib.sha256(runner_path.read_bytes()).hexdigest():
        return {}
    models={}
    for slug,result in report.get('models',{}).items():
        if slug in specs and result.get('binding')==benchmark_binding(slug,ROOT):
            models[slug]=result
    return {**report,'models':models}


def bound_reconstructions(directory, specs, runner_name="heldout_contracts", report_name="results_round1.json"):
    """Verify the frozen image, candidate, oracle and current source contract."""
    from llm_architecture_diagrams.evidence.architecture import benchmark_binding
    if not (directory/report_name).is_file():
        return {}
    protocol=read(directory/'protocol.json')
    report=read(directory/report_name)
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    runner=ROOT/'src/llm_architecture_diagrams/benchmarks'/f'{runner_name}.py'
    if (report.get('protocol_sha256')!=sha(directory/'protocol.json')
            or report.get('oracle_sha256')!=sha(runner)
            or protocol['oracle_sha256']!=sha(runner)):
        return {}
    results={}
    for key,entry in protocol['cases'].items():
        slug=entry['model']
        if (slug not in specs or entry['binding']!=benchmark_binding(slug,ROOT)
                or report.get('bindings',{}).get(key)!=entry['binding']
                or sha(directory/'images'/entry['image'])!=entry['image_sha256']
                or sha(directory/'candidates'/f'{key}.py')!=report.get('candidate_sha256',{}).get(key)):
            continue
        cases=[case for case in report['cases'] if case['mechanism']==key]
        if sorted(case['case'] for case in cases)!=sorted(case['label'] for case in entry['tests']):
            continue
        targets={}
        fixtures={case['label']:case for case in entry['tests']}
        for result in cases:
            fixture=fixtures[result['case']]
            target=fixture.get('model',slug)
            if result.get('model',slug)!=target or target not in specs:
                continue
            if target!=slug and fixture.get('binding')!=benchmark_binding(target,ROOT):
                continue
            targets.setdefault(target,[]).append(result)
        for target,checks in targets.items():
            bound=results.setdefault(target,{'passed':0,'total':0,'frozen':True,
                'report':str((directory/report_name).relative_to(ROOT)),
                'bound':True,'related':True})
            bound['passed']+=sum(case['passed'] for case in checks)
            bound['total']+=len(checks)
            bound['related'] &= target!=slug
    return results


def build_staged(output, previous, only, web_only, incremental):
    catalog,specs=load_catalog_specs()
    from llm_architecture_diagrams.reference.publication import load_decoder as load_references, publish as publish_references
    from llm_architecture_diagrams.reference.composition import publication as composition
    linked = composition.load()
    dense_reference, reference_report = load_references()
    reference_models = {binding["model"] for binding in reference_report["bindings"]}
    pilot_model_views = {}
    for row in dense_reference["models"]:
        slug = row["model"]
        dims = row["dimensions"]
        layers = row["parameter_layers"]
        state_bytes = layers * 2 * dims["kv_heads"] * dims["head_dim"] * 2
        pilot_model_views[slug] = {
            "title": "Shared dense DecoderLM · Token-to-logits",
            "href": f"../../reference/mechanisms/full-attention-decoder/#pilot-{slug}-{slug}",
            "svg": f"../../reference/{slug}-model.svg",
            "parameters": {"parameter_layers":layers,"execution_layers":layers,
                           "hidden_size":dims["hidden"],"num_attention_heads":dims["heads"],
                           "num_key_value_heads":dims["kv_heads"],"head_dim":dims["head_dim"],
                           "vocab_size":dims["vocab"],"logical_kv_bytes_per_token_bf16":state_bytes,
                           "tied_embeddings":row["tied_embeddings"]},
            "scope":"Complete text token-to-logits, logical per-layer KV, reference eager arithmetic.",
            "limitations":"Reduced synthetic source-check weights; actual-config Meta shape graph. No checkpoint or serving-kernel validation.",
            "trace_scope":"Actual model configuration on Meta Tensor; decoder stack shown as a repeated semantic module.",
            "trace_scope_zh":"真实模型配置的 Meta Tensor 图；Decoder Stack 以重复语义模块显示。",
            "ir_href":"../../reference/decoder.json",
        }
    from llm_architecture_diagrams.reference.sparse_publication import load_sparse
    _, sparse_report = load_sparse()
    sparse_refs = {kind: {binding["model"] for binding in bindings}
                   for kind, bindings in sparse_report["bindings"].items()}
    from llm_architecture_diagrams.reference.extended_publication import (
        load as load_extended, model_links, publish as publish_extended,
    )
    extended = load_extended()
    extended_refs = model_links(extended)
    runtime_path=BENCHMARKS/'runtime/report.json'
    expanded_path=BENCHMARKS/'expanded/report.json'
    expanded=bound_benchmark(expanded_path,specs,'expanded').get('models',{})
    cross_family=BENCHMARKS/'diagram_to_code/cross_family'
    qwen4=BENCHMARKS/'diagram_to_code/qwen4/results_round2.json'
    runtime=bound_benchmark(runtime_path,specs,'runtime_evidence')
    blind=read(cross_family/'results_round2.json') if (cross_family/'results_round2.json').is_file() else {}
    blind_by_model={model:blind.get('mechanisms',{}).get(name) for model,name in
                    [('gpt_oss_20b','sink'),('deepseek_v3_2','indexer'),('glm_5','router'),('nemotron_3_nano','mamba')]}
    if qwen4.is_file():
        blind_by_model['qwen4_35b_a3b']=read(qwen4)
    heldout_dir=BENCHMARKS/'diagram_to_code/expanded'
    if (heldout_dir/'results_round1.json').is_file():
        protocol=read(heldout_dir/'protocol.json')['cases']
        heldout_report=read(heldout_dir/'results_round1.json')
        heldout=heldout_report['cases']
        for key,entry in protocol.items():
            cases=[case for case in heldout if case['mechanism']==key]
            raw=ROOT/'data/models'/entry['model']/'architecture.json'
            resolved=read(raw.parent/'evidence.json')['source_snapshot']['sha256']
            if cases and heldout_report.get('source_sha256',{}).get(entry['model'])==resolved:
                blind_by_model[entry['model']]={'passed':sum(case['passed'] for case in cases),'total':len(cases),'frozen':True}
    blind_by_model.update(bound_reconstructions(BENCHMARKS/'diagram_to_code/contracts',specs))
    blind_by_model.update(bound_reconstructions(BENCHMARKS/'diagram_to_code/advanced',specs,'heldout_advanced','results_round2.json'))
    blind_by_model.update(bound_reconstructions(BENCHMARKS/'diagram_to_code/sharing',specs,'heldout_sharing','results_round2.json'))
    blind_by_model.update(bound_reconstructions(BENCHMARKS/'diagram_to_code/recurrent',specs,'heldout_recurrent','results_round2.json'))
    blind_by_model.update(bound_reconstructions(BENCHMARKS/'diagram_to_code/variants',specs,'heldout_variants','results_round2.json'))
    blind_by_model.update(bound_reconstructions(BENCHMARKS/'diagram_to_code/frontier',specs,'heldout_frontier','results_round1.json'))
    blind_by_model.update(bound_reconstructions(BENCHMARKS/'diagram_to_code/v41',specs,'heldout_v41','results_round2.json'))
    backbone=read(cross_family/'backbone.json').get('models',{}) if (cross_family/'backbone.json').is_file() else {}
    output.mkdir(parents=True,exist_ok=True)
    for asset in ['style.css','app.js']:shutil.copy2(STATIC/asset,output/asset)
    write(output/'.nojekyll','')
    selected=set(only or specs)
    if not selected <= specs.keys():
        raise ValueError(f'Unknown model IDs: {sorted(selected-specs.keys())}')
    environment=render_environment()
    models=[];checks=[]
    for item in catalog:
        slug=item['id'];spec=specs[slug];main=spec['main'];context=main.get('context');tokens=scenario_tokens(spec)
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
            manifest=publish_model(spec,item,reference,destination,environment)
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
             'claim_count':sum(len(m.get('claims',[])) for m in spec['modules']),
             'architecture_review':spec['evidence_contract'].get('architecture_review',{}).get('mode'),
             'config_fact_count':sum(f['status']!='unresolved' for f in spec['evidence_contract']['configuration']['facts'])}
        if not overview:
            row['source_url']=spec['sources'][1].get('url')
            row['config_url']=spec['sources'][0].get('url')
        if blind_result:=blind_by_model.get(slug):
            row['blind_cases']=f"{blind_result['passed']}/{blind_result['total']}"
            if blind_result.get('frozen'):row['frozen_blind_image']=True
            if blind_result.get('bound'):row['bound_blind_image']=True
            if blind_result.get('related'):row['related_blind_image']=True
            if blind_result.get('report'):row['blind_report']=blind_result['report']
        if backbone_result:=backbone.get(slug):
            passed=int(backbone_result['schedule'])+sum(c['passed'] for c in backbone_result['cases'])
            row['backbone_checks']=f"{passed}/{1+len(backbone_result['cases'])}"
        parity=expanded.get(item['id'],{})
        if parity.get('passed') and parity.get('source_sha256')==item.get('source_sha256'):
            row['source_parity']=True
        row=localize_model(row)
        standard_view = next((link for link in extended_refs.get(slug,()) if link["coverage"]=="full_reference" and link.get("svg")),pilot_model_views.get(slug))
        if slug in linked["models"] and standard_view:
            program = linked["models"][slug]["phases"]["prefill"]
            from_root = "../../" + composition.DIRECTORY + "/"
            standard_view = {**standard_view,
                             "composition_href": from_root + "workbench.html?model=" + slug,
                             "composition_svg": from_root + composition.image(linked["programs"][program]["asset"]),
                             "composition_decode_href": from_root + composition.target(linked["models"][slug]["phases"]["decode"]),
                             "trace_scope": "Actual-config Meta Tensor trace. Open any supported component to inspect its forward and call bindings.",
                             "trace_scope_zh": "实际配置的 Meta Tensor 图。点击组件可查看 forward 和调用绑定。",
                             "ir_href": from_root + composition.CATALOG}
        write(destination/'index.html',model_page(row,spec,manifest,destination,reference_models=reference_models,sparse_refs=sparse_refs,extended_refs=extended_refs.get(slug,()),standard_view=standard_view));models.append(row)
        checks.append({'id':slug,'views':len(manifest['reviews']),'reviews':{k:v['quality'] for k,v in manifest['reviews'].items()}})
        print(f'{slug}: {row["views"]} reviewed views',flush=True)
    if not models:raise ValueError('No catalog models selected')
    composition.publish(output, models, linked)
    reference_panel = publish_extended(output, models, extended) + publish_references(output, models)
    write(output/'index.html',home(models));write(output/'compare.html',compare_page(models));write(output/'mechanisms.html',mechanisms_page(models, reference_panel));write(output/'catalog.json',json.dumps(models,ensure_ascii=False,indent=2)+'\n')
    write(output/'quality.json',json.dumps({'models':checks,'total_views':sum(m['views'] for m in models),'scope':'Rendered geometry; runtime and blind-test evidence recorded separately'},indent=2)+'\n')
    verify(output,expected_ids=set(specs),expected_specs=specs,expected_renderer=environment['renderer'])
    print(f'{len(models)} models, {sum(m["views"] for m in models)} views',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=DIST);p.add_argument('--only',nargs='+');p.add_argument('--web-only',action='store_true',help='Regenerate UI from existing verified atlas files');p.add_argument('--incremental',action='store_true',help='Reuse verified views for unchanged specifications');a=p.parse_args();build(a.output,a.only,a.web_only,a.incremental)
