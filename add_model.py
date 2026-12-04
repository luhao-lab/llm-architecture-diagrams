"""Register a new public checkpoint variant using an already-reviewed adapter.

A non-matching architecture requires a reviewed semantic spec; this command
never infers a new architecture from its model name.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
from pathlib import Path
from urllib.request import urlopen

from adapters import from_config
from archdiag import SpecError
from learning_views import publish_learning

ROOT = Path(__file__).resolve().parent


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def register_variant(args):
    if not re.fullmatch(r'[a-z0-9_]+', args.id):
        raise ValueError('Model id must contain lowercase letters, digits or underscores')
    if not re.fullmatch(r'[0-9a-f]{40}', args.revision):
        raise ValueError('Use the full immutable Hugging Face config revision')
    if not re.fullmatch(r'[\w.-]+/[\w.-]+', args.hf):
        raise ValueError('Hugging Face model id must be owner/name')
    catalog_path=ROOT/'examples/catalog.json'
    catalog=load_json(catalog_path)
    if any(item['id']==args.id for item in catalog):
        raise ValueError(f'Model already registered: {args.id}')
    template=next((item for item in catalog if item['id']==args.template),None)
    if not template:
        raise ValueError(f'Unknown reviewed template: {args.template}')
    reference=load_json(ROOT/'examples/specs'/f"{template['spec']}.json")
    template_config=load_json(ROOT/'examples/configs'/f"{template['id']}.json")
    source=ROOT/template['source_file']
    if hashlib.sha256(source.read_bytes()).hexdigest()!=template['source_sha256']:
        raise ValueError('Reviewed source snapshot identity mismatch')
    config_url=f'https://huggingface.co/{args.hf}/blob/{args.revision}/config.json'
    with urlopen(f'https://huggingface.co/{args.hf}/raw/{args.revision}/config.json', timeout=30) as response:
        config=json.load(response)
    model_type=lambda data:data.get('text_config',data).get('model_type')
    if model_type(config)!=model_type(template_config):
        raise SpecError('Model type differs from reviewed adapter')
    config.pop('quantization_config',None)
    config['_diagram']={
        'name':args.title,'subtitle':'Text backbone · '+template['architecture'],
        'parameters':args.parameters,'config_label':f'{args.hf} config ({args.revision[:8]})',
        'config_url':config_url,'source_label':reference['sources'][1]['label'],
        'source_url':reference['sources'][1]['url'],'source_sha256':template['source_sha256'],
    }
    spec=from_config(config)
    spec['sources'][1].update(reference['sources'][1])
    with tempfile.TemporaryDirectory(prefix='atlas-variant-') as temporary:
        manifest=publish_learning(spec,Path(temporary),prompt_tokens=min(4096,spec['main'].get('context',4097)-1),reference=reference)
        if any(review['quality']!='passed' for review in manifest['reviews'].values()):
            raise SpecError('Candidate failed diagram geometry checks')
    entry={
        'id':args.id,'spec':args.id,'family':template['family'],'architecture':template['architecture'],
        'mechanisms':template['mechanisms'],'parameters':args.parameters,'source_file':template['source_file'],
        'source_sha256':template['source_sha256'],'model_id':args.hf,'config_revision':args.revision,
        'config_url':config_url,'source_url':spec['sources'][1]['url'],'scope':'Reviewed compatible text-backbone variant; auxiliary training and serving paths excluded.',
        'reference':template['id'],'status':'source-reviewed','config_origin':'public checkpoint snapshot',
        'runtime_fixture':template.get('runtime_fixture'),
    }
    if not args.dry_run:
        source_path=ROOT/'examples/configs'/f'{args.id}.json'
        spec_path=ROOT/'examples/specs'/f'{args.id}.json'
        if source_path.exists() or spec_path.exists():
            raise ValueError('Destination files already exist')
        save_json(source_path,config);save_json(spec_path,spec);save_json(catalog_path,catalog+[entry])
    print(f'{args.title}: {len(manifest["reviews"])} reviewed views; '+('dry run passed' if args.dry_run else 'catalog entry saved'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id',required=True);parser.add_argument('--title',required=True)
    parser.add_argument('--hf',required=True);parser.add_argument('--revision',required=True)
    parser.add_argument('--template',required=True,help='An already-reviewed catalog model id using the same adapter')
    parser.add_argument('--parameters',default='');parser.add_argument('--dry-run',action='store_true')
    try:register_variant(parser.parse_args())
    except (ValueError,SpecError,OSError,KeyError) as error:parser.error(str(error))
