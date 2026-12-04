"""Regression tests for the release and provenance contracts."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from llm_architecture_diagrams.site.build import build, build_fingerprint, load_catalog_specs
from llm_architecture_diagrams.site.verify import verify, verify_manifest


from llm_architecture_diagrams.paths import ROOT, DIST, FIXTURES, architecture_path, config_path, model_directory, source_snapshot


class SiteBuildTests(unittest.TestCase):
    def test_inputs_invalidate_fingerprint(self):
        attributes = ({'title':'A'}, {'title':'B'}, 4096, {'renderer':{'llm_architecture_diagrams.rendering.figure.py':'a'}})
        baseline = build_fingerprint(*attributes)
        self.assertNotEqual(baseline, build_fingerprint(attributes[0], {'title':'C'}, *attributes[2:]))
        self.assertNotEqual(baseline, build_fingerprint(*attributes[:2], 1024, attributes[3]))
        self.assertNotEqual(baseline, build_fingerprint(*attributes[:3], {'renderer':{'llm_architecture_diagrams.rendering.figure.py':'b'}}))

    def test_manifest_rejects_changed_artifact(self):
        source = DIST/'models/qwen4_35b_a3b'
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)/'model'
            shutil.copytree(source,folder)
            manifest = json.loads((folder/'manifest.json').read_text())
            verify_manifest(folder,manifest)
            (folder/'architecture.svg').write_text('corrupted')
            with self.assertRaises(AssertionError):
                verify_manifest(folder,manifest)

    def test_partial_build_preserves_catalog_and_failed_build_keeps_release(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'site'
            shutil.copytree(DIST,output)
            before=(output/'catalog.json').read_bytes()
            manifest=json.loads((output/'models/qwen4_35b_a3b/manifest.json').read_text())
            with patch('llm_architecture_diagrams.site.build.render_environment',return_value=manifest['build_environment']):
                build(output,only=['qwen4_35b_a3b'],web_only=True)
                self.assertEqual((output/'catalog.json').read_bytes(),before)
                verify(output)
                (output/'models/qwen4_35b_a3b/architecture.svg').write_text('corrupted')
                with self.assertRaises(ValueError):
                    build(output,only=['qwen4_35b_a3b'],web_only=True)
                self.assertEqual((output/'catalog.json').read_bytes(),before)

    def test_overview_configs_and_node_claims(self):
        catalog,specs=load_catalog_specs()
        for row in catalog:
            spec=specs[row['id']]
            config=spec['evidence_contract']['configuration']
            if row.get('coverage')=='overview':
                self.assertIn(config['status'],('exact','unavailable'))
                self.assertTrue(all(m['available_level']==2 for m in spec['modules']))
            self.assertTrue(all(m['evidence_scope'] in ('module','context','missing') for m in spec['modules']))
        for module in specs['qwen4_35b_a3b']['modules']:
            self.assertTrue(module['claims'])
            for claim in module['claims']:
                self.assertTrue(set(claim['targets'])<={n['id'] for n in module['graph']['nodes']})
                self.assertEqual(claim['status'],'source-verified')
