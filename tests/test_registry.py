"""Regressions for immutable configuration evidence and unified publishing."""
from argparse import Namespace
from pathlib import Path
import hashlib
import io
import shutil
import tempfile
import unittest
from unittest.mock import patch

from llm_architecture_diagrams.paths import DIST, ROOT, model_directory
from llm_architecture_diagrams.registry.catalog import load_model_spec, read_catalog, read_json, write_json
from llm_architecture_diagrams.registry.registration import register_variant
from llm_architecture_diagrams.site.build import render_registered


class RegistryTests(unittest.TestCase):
    def test_variant_preserves_raw_configuration_and_immutable_reference(self):
        template='qwen3_4b'
        raw=(model_directory(template)/'config.raw.json').read_bytes()
        args=Namespace(id='test_variant',title='Test variant',hf='example/test-variant',
                       revision='a'*40,template=template,parameters='4B',dry_run=True)
        url=f'https://huggingface.co/{args.hf}/blob/{args.revision}/config.json'
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            destination=model_directory(template,root)
            destination.parent.mkdir(parents=True)
            shutil.copytree(model_directory(template),destination)
            snapshot=read_json(destination/'evidence.json')['source_snapshot']['path']
            (root/snapshot).parent.mkdir(parents=True)
            shutil.copy2(ROOT/snapshot,root/snapshot)
            index=root/'data/catalog.json'
            write_json(index,{'schema_version':1,'models':[template]})
            original=index.read_bytes()
            with patch('llm_architecture_diagrams.registry.registration.urlopen',side_effect=lambda *_a,**_kw:io.BytesIO(raw)) as fetch:
                register_variant(args,root)
                self.assertEqual(index.read_bytes(),original)
                self.assertFalse(model_directory(args.id,root).exists())
                args.dry_run=False
                row=register_variant(args,root)
                self.assertEqual(fetch.call_args.args[0],url.replace('/blob/','/raw/'))
            model=model_directory(args.id,root)
            self.assertEqual((model/'config.raw.json').read_bytes(),raw)
            self.assertEqual([r['id'] for r in read_catalog(root)],[template,args.id])
            spec=load_model_spec(row,root)
            config=spec['evidence_contract']['configuration']
            self.assertEqual(config['status'],'exact')
            self.assertEqual(config['source_url'],url)
            self.assertEqual(config['sha256'],hashlib.sha256(raw).hexdigest())

    def test_cli_and_site_publish_same_model_contract(self):
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)/'qwen4'
            render_registered('qwen4_35b_a3b',output)
            published=DIST/'models/qwen4_35b_a3b'
            for filename in ('spec.json','canonical_ir.json','architecture.svg','execution.json','comparison.json'):
                with self.subTest(filename=filename):
                    self.assertEqual((output/filename).read_bytes(),(published/filename).read_bytes())
            manifest=read_json(output/'manifest.json')
            self.assertEqual(manifest['build_fingerprint'],read_json(published/'manifest.json')['build_fingerprint'])
