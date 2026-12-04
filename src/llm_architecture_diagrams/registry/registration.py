"""Register a compatible public checkpoint variant with an immutable raw config."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

from llm_architecture_diagrams.adapters.builders import from_config
from llm_architecture_diagrams.adapters.compatibility import validate_variant
from llm_architecture_diagrams.evidence.architecture import make_review, architecture_digest
from llm_architecture_diagrams.core.schema import SpecError
from llm_architecture_diagrams.paths import ROOT, model_directory
from llm_architecture_diagrams.registry.catalog import read_catalog, read_json, write_json, load_model_spec


def register_variant(args, root=ROOT):
    if not re.fullmatch(r'[a-z0-9_]+',args.id):
        raise ValueError('Model ID must contain lowercase letters, digits or underscores')
    if not re.fullmatch(r'[0-9a-f]{40}',args.revision):
        raise ValueError('Use the full immutable Hugging Face config revision')
    if not re.fullmatch(r'[\w.-]+/[\w.-]+',args.hf):
        raise ValueError('Hugging Face model ID must be owner/name')
    catalog_path=root/'data/catalog.json'
    original=catalog_path.read_bytes()
    catalog=read_catalog(root)
    if any(item['id']==args.id for item in catalog):
        raise ValueError(f'Model already registered: {args.id}')
    template=next((item for item in catalog if item['id']==args.template and item['coverage']=='full'),None)
    if not template:
        raise ValueError(f'Unknown reviewed full-atlas template: {args.template}')
    reference=load_model_spec(template,root)
    template_record=read_json(model_directory(template['id'],root)/'evidence.json')
    if template_record['architecture_review']['mode']!='adapter-replay':
        raise SpecError('This template requires a new source-derived specification')
    snapshot=template_record['source_snapshot']
    template_raw=read_json(root/template_record['configuration']['path'])
    url=f'https://huggingface.co/{args.hf}/blob/{args.revision}/config.json'
    with urlopen(url.replace('/blob/','/raw/'),timeout=30) as response:
        raw=response.read()
    config=json.loads(raw)
    changed=validate_variant(template_raw,config)
    if template_raw.get('model_type') in {'deepseek_v4','deepseek_v41'} and changed:
        raise SpecError('DeepSeek V4 structural variants require a matching pinned inference configuration')
    config.pop('quantization_config',None)
    config['_diagram']={
        'name':args.title,'subtitle':'Text backbone · '+template['architecture'],
        'parameters':args.parameters,'config_label':f'{args.hf} config ({args.revision[:8]})',
        'config_url':url,'source_label':reference['sources'][1]['label'],
        'source_url':reference['sources'][1]['url'],'source_sha256':snapshot['sha256'],
    }
    template_meta=read_json(model_directory(template['id'],root)/'config.json').get('_diagram',{})
    if template_meta.get('supplemental_sources'):
        config['_diagram']['supplemental_sources']=template_meta['supplemental_sources']
    spec=from_config(config)
    for field in changed:
        # A changed dimension must be consumed by the adapter. Test it in the
        # new configuration so a second changed field cannot hide an ignored one.
        probe=deepcopy(config)
        target=probe.get('text_config',probe.get('llm_config',probe))
        old=template_raw.get('text_config',template_raw.get('llm_config',template_raw))
        if field in old:
            target[field]=old[field]
        else:
            target.pop(field,None)
        try:
            reverted=from_config(probe)
        except (SpecError,KeyError,ValueError):
            continue
        if architecture_digest(spec)==architecture_digest(reverted):
            raise SpecError(f'Changed structural field {field} produced the same architecture; review the adapter')
    spec['sources'][1].update(reference['sources'][1])
    row={'id':args.id,'name':args.title,'family':template['family'],'architecture':template['architecture'],
         'mechanisms':template['mechanisms'],'parameters':args.parameters,'source_file':snapshot['path'],
         'source_sha256':snapshot['sha256'],'model_id':args.hf,'config_revision':args.revision,
         'config_url':url,'source_url':spec['sources'][1]['url'],
         'scope':'Reviewed compatible text-backbone variant; auxiliary training and serving paths excluded.',
         'reference':template['id'],'status':'source-reviewed','coverage':'full',
         'config_origin':'public checkpoint snapshot','runtime_fixture':template.get('runtime_fixture'),
         'model_repository':args.hf}
    relative=f'data/models/{args.id}/config.raw.json'
    record={'configuration':{'status':'exact','path':relative,'url':url,
                             'label':config['_diagram']['config_label'],
                             'sha256':hashlib.sha256(raw).hexdigest()},
            'source_snapshot':snapshot}
    if template_record.get('supplemental_snapshots'):
        record['supplemental_snapshots']=template_record['supplemental_snapshots']
    if template_record.get('bind_supplemental_sources'):
        record['bind_supplemental_sources']=True
    claims={module['id']:module.pop('claims') for module in spec['modules'] if module.get('claims')}
    if claims:
        record['claims']=claims
    record['architecture_review']=make_review(config,spec,record,'adapter-replay')
    from llm_architecture_diagrams.site.build import publish_model,render_environment
    with tempfile.TemporaryDirectory(prefix='.register-',dir=root/'data') as directory:
        staging=Path(directory)
        model=model_directory(args.id,staging);model.mkdir(parents=True)
        (staging/relative).write_bytes(raw)
        write_json(model/'config.json',config)
        write_json(model/'architecture.json',spec)
        write_json(model/'model.json',row)
        write_json(model/'evidence.json',record)
        for source_snapshot in [snapshot]+record.get('supplemental_snapshots',[]):
            target=staging/source_snapshot['path'];target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(root/source_snapshot['path'],target)
            if source_snapshot.get('license_path'):
                license_target=staging/source_snapshot['license_path']
                license_target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(root/source_snapshot['license_path'],license_target)
        enriched=load_model_spec(row,staging)
        manifest=publish_model(enriched,row,reference,staging/'rendered',render_environment())
        if not args.dry_run:
            if catalog_path.read_bytes()!=original or model_directory(args.id,root).exists():
                raise ValueError('Catalog changed during registration; retry')
            index=json.loads(original)
            index['models'].append(args.id)
            next_index=staging/'catalog.json'
            write_json(next_index,index)
            final=model_directory(args.id,root)
            model.rename(final)
            try:
                next_index.replace(catalog_path)
            except BaseException:
                final.rename(model)
                raise
    print(f'{args.title}: {len(manifest["reviews"])} reviewed views; '+('dry run passed' if args.dry_run else 'catalog entry saved'))
    return row


def add_arguments(parser):
    parser.add_argument('--id',required=True)
    parser.add_argument('--title',required=True)
    parser.add_argument('--hf',required=True)
    parser.add_argument('--revision',required=True)
    parser.add_argument('--template',required=True,help='Reviewed full-atlas model using a compatible adapter')
    parser.add_argument('--parameters',default='')
    parser.add_argument('--dry-run',action='store_true')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    try:
        register_variant(parser.parse_args())
    except (ValueError,SpecError,OSError,KeyError) as error:
        parser.error(str(error))
