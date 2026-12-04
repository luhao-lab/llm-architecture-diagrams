"""Render and audit learning bundles for a directory of model specifications."""
import argparse
import json
from pathlib import Path
from collections import Counter
from llm_architecture_diagrams.rendering.atlas import publish_learning


def benchmark(spec_dir,output,prompt_tokens=4096):
    output.mkdir(parents=True,exist_ok=True)
    models=[];types=Counter();views=Counter()
    for path in sorted(spec_dir.glob('*.json')):
        spec=json.loads(path.read_text())
        context=spec['main'].get('context')
        tokens=min(prompt_tokens,context-1) if context else prompt_tokens
        manifest=publish_learning(spec,output/path.stem,prompt_tokens=tokens,stage_views=False)
        failed={name:review.get('defects',review) for name,review in manifest['reviews'].items() if review['quality']=='failed'}
        for kind,items in manifest['views'].items():views[kind]+=len(items)
        for review in manifest['reviews'].values():
            if 'illustration' in review:types[review['illustration'] or 'canonical_graph_only']+=1
        models.append({'model':spec['title'],'spec':path.name,'views':len(manifest['reviews']),'failed':failed})
        print(f"{path.stem}: {len(manifest['reviews'])} views; {len(failed)} failed",flush=True)
    result={'models':models,'view_counts':dict(views),'illustration_counts':dict(types),
            'total_views':sum(views.values()),'failed_views':sum(len(m['failed']) for m in models)}
    (output/'benchmark.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--prompt-tokens',type=int,default=4096)
    a=p.parse_args();r=benchmark(a.spec_dir,a.output,a.prompt_tokens)
    print(f"{r['total_views']} total views; {r['failed_views']} failed")
    if r['failed_views']:raise SystemExit(1)
