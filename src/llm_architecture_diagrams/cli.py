"""Public command-line interface for the atlas and reproducible benchmarks."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(prog='llm-diagrams',description=__doc__)
    parser.add_argument('--repo',type=Path,help='Path to the model dataset checkout')
    commands=parser.add_subparsers(dest='command',required=True)
    listing=commands.add_parser('list',help='List registered models')
    listing.add_argument('--json',action='store_true')
    render=commands.add_parser('render',help='Render a registered model with the publication pipeline')
    render.add_argument('model')
    render.add_argument('--output',type=Path)
    site=commands.add_parser('build-site',help='Build and verify the static site')
    site.add_argument('--output',type=Path)
    site.add_argument('--only',nargs='+',metavar='MODEL')
    site.add_argument('--incremental',action='store_true')
    site.add_argument('--web-only',action='store_true')
    review=commands.add_parser('review',help='Review rendered architecture candidates for registered models')
    review.add_argument('--models',nargs='+',required=True)
    review.add_argument('--output',type=Path)
    review.add_argument('--review-command',help='Independent vision reviewer as JSON argv')
    review.add_argument('--require-vision',action='store_true')
    verify=commands.add_parser('verify',help='Validate generated artifacts and the current registry')
    verify.add_argument('--root',type=Path)
    registration=commands.add_parser('register',help='Register a compatible public checkpoint variant')
    for field in ('id','title','hf','revision','template'):
        registration.add_argument('--'+field,required=True)
    registration.add_argument('--parameters',default='')
    registration.add_argument('--dry-run',action='store_true')
    benchmark=commands.add_parser('benchmark',help='Run reduced reference checks')
    benchmark.add_argument('--suite',choices=('cross-family','backbone','qwen4','expanded','heldout','contracts','advanced','sharing','recurrent','variants','frontier','v41','runtime','all'),default='cross-family')
    benchmark.add_argument('--output',type=Path,help='Directory for newly generated reports')
    args=parser.parse_args()
    if args.repo:
        os.environ['LLM_DIAGRAMS_ROOT']=str(args.repo.resolve())
    from llm_architecture_diagrams.paths import ROOT,DIST,BENCHMARKS
    try:
        if args.command=='list':
            from llm_architecture_diagrams.registry.catalog import read_catalog
            rows=read_catalog()
            if args.json:
                print(json.dumps(rows,ensure_ascii=False,indent=2))
            else:
                for row in rows:
                    print(f'{row["id"]:30} {row["coverage"]:9} {row["name"]}')
        elif args.command=='render':
            from llm_architecture_diagrams.site.build import render_registered
            output=args.output or ROOT/'output'/args.model
            manifest=render_registered(args.model,output)
            print(f'{args.model}: {len(manifest["reviews"])} views in {output}')
        elif args.command=='build-site':
            from llm_architecture_diagrams.site.build import build
            build(args.output or DIST,args.only,args.web_only,args.incremental)
        elif args.command=='review':
            import tempfile
            from llm_architecture_diagrams.registry.catalog import load_catalog_specs,write_json
            from llm_architecture_diagrams.benchmarks.visual import benchmark as review_batch
            from llm_architecture_diagrams.rendering.review import parse_command
            _,specs=load_catalog_specs()
            output=args.output or ROOT/'output/visual-review'
            command=parse_command(args.review_command) if args.review_command else None
            with tempfile.TemporaryDirectory() as directory:
                spec_dir=Path(directory)
                for slug in args.models:
                    write_json(spec_dir/(slug+'.json'),specs[slug])
                report=review_batch(spec_dir,output,command,args.require_vision,output/'packets')
            print(f"{report['quality_passed']}/{len(report['models'])} visual reviews passed")
            if report['quality_failed']:
                raise ValueError('Visual review failed')
        elif args.command=='verify':
            from llm_architecture_diagrams.site.build import render_environment
            from llm_architecture_diagrams.registry.catalog import load_catalog_specs
            from llm_architecture_diagrams.site.verify import verify
            _,specs=load_catalog_specs()
            verify((args.root or DIST).resolve(),expected_ids=set(specs),expected_specs=specs,
                   expected_renderer=render_environment()['renderer'])
        elif args.command=='register':
            from llm_architecture_diagrams.registry.registration import register_variant
            register_variant(args)
        elif args.command=='benchmark':
            output=args.output or ROOT/'output/benchmarks'
            output.mkdir(parents=True,exist_ok=True)
            module='llm_architecture_diagrams.benchmarks.'
            tasks={
                'cross-family':['blind','--router-candidate',str(BENCHMARKS/'diagram_to_code/cross_family/round2/router.py'),'--output',str(output/'cross_family.json')],
                'backbone':['backbone','--output',str(output/'backbone.json')],
                'qwen4':['qwen4','--candidate-dir',str(BENCHMARKS/'diagram_to_code/qwen4/round2'),'--output',str(output/'qwen4.json')],
                'expanded':['expanded','--output',str(output/'expanded.json')],
                'heldout':['heldout_expanded','--output',str(output/'heldout.json')],
                'contracts':['heldout_contracts','--output',str(output/'contracts.json')],
                'advanced':['heldout_advanced','--output',str(output/'advanced.json')],
                'sharing':['heldout_sharing','--output',str(output/'sharing.json')],
                'recurrent':['heldout_recurrent','--output',str(output/'recurrent.json')],
                'variants':['heldout_variants','--output',str(output/'variants.json')],
                'frontier':['heldout_frontier','--output',str(output/'frontier.json')],
                'v41':['heldout_v41','--output',str(output/'v41.json')],
                'runtime':['runtime_evidence','--output',str(output/'runtime.json')],
            }
            suites=('cross-family','backbone','qwen4','expanded','heldout','contracts','advanced','sharing','recurrent','variants','frontier','v41') if args.suite=='all' else (args.suite,)
            for suite in suites:
                name,*options=tasks[suite]
                subprocess.run([sys.executable,'-m',module+name,*options],check=True)
                if suite!='runtime':
                    report=json.loads((output/('cross_family.json' if suite=='cross-family' else suite+'.json')).read_text())
                    if report['passed']!=report['total']:
                        raise ValueError(f'{suite}: reduced reference checks failed')
    except (OSError,KeyError,ValueError,AssertionError,RuntimeError,subprocess.CalledProcessError) as error:
        parser.exit(1,f'llm-diagrams: {error}\n')


if __name__=='__main__':
    main()
