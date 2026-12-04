"""Coverage, source identity, and browser calculation regressions."""
import hashlib
import json
import shutil
import subprocess
import unittest
from pathlib import Path

from llm_architecture_diagrams.adapters.builders import from_config
from llm_architecture_diagrams.execution.cost import phase_report
from llm_architecture_diagrams.paths import ROOT, STATIC, model_directory
from llm_architecture_diagrams.registry.catalog import load_catalog_specs, read_json
from llm_architecture_diagrams.site.pages import state_scenario
from llm_architecture_diagrams.evidence.contract import annotate_evidence


class ExpandedCoverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows,cls.specs=load_catalog_specs()
        cls.audit=read_json(ROOT/'data/coverage_audit.json')['models']

    def test_original_overview_intake_and_source_digests(self):
        self.assertEqual(len(self.audit),43)
        self.assertEqual(len({item['id'] for item in self.audit}),43)
        records=read_json(ROOT/'data/upstream/index.json')
        self.assertEqual(len(records),len({item['path'] for item in records.values()}))
        for item in records.values():
            with self.subTest(path=item['path']):
                self.assertEqual(hashlib.sha256((ROOT/item['path']).read_bytes()).hexdigest(),item['sha256'])
        for item in self.audit:
            if item['status']=='source_snapshotted':
                spec=self.specs[item['id']]
                self.assertEqual(spec['evidence_contract']['source_snapshot']['sha256'],item['sha256'])

    def test_upgraded_models_rebuild_from_immutable_input(self):
        for item in self.audit:
            if item.get('forward_review')!='full_text_backbone':
                continue
            slug=item['id']
            with self.subTest(model=slug):
                config=read_json(model_directory(slug)/'config.json')
                saved=read_json(model_directory(slug)/'architecture.json')
                regenerated=from_config(config)
                self.assertEqual(regenerated['main'],saved['main'])
                for module in regenerated['modules']:
                    module.pop('claims')
                self.assertEqual(regenerated['modules'],saved['modules'])
                spec=self.specs[slug]
                self.assertEqual(spec['main']['layers'],len(spec['main']['execution']['layer_types']))
                self.assertTrue(all(module['evidence_scope']=='module' and module['claims'] for module in spec['modules']))
                self.assertEqual(spec['evidence_contract']['configuration']['status'],'exact')

    def test_olmicro_and_gemma_distinct_state_contracts(self):
        o=self.specs['olmicro_2_7b'];gdn=next(m for m in o['modules'] if m['id']=='gdn')
        self.assertIn('2σ(b)',next(n['sub'] for n in gdn['graph']['nodes'] if n['id']=='ab'))
        conv=[state for state in gdn['states'] if state['kind']=='conv']
        self.assertEqual([state['shape'][-1] for state in conv],[3,3,3])
        a=next(m for m in self.specs['gemma4_31b']['modules'] if m['id']=='global_gqa')
        self.assertEqual(a['cost']['kv_projection_count'],1)
        self.assertEqual(a['states'][0]['count'],2)
        self.assertFalse(any(n['id']=='vproj' for n in a['graph']['nodes']))
        self.assertTrue(any(n['id']=='vnorm' for n in a['graph']['nodes']))
        self.assertGreater(phase_report(o,'decode',4096)['known_persistent_state_bytes_after'],0)

    def test_claim_symbol_tampering_is_rejected(self):
        slug='olmicro_2_7b';row=next(r for r in self.rows if r['id']==slug)
        evidence=read_json(model_directory(slug)/'evidence.json')
        evidence['claims']['gdn'][0]['evidence']['start']+=1
        with self.assertRaisesRegex(ValueError,'symbol and line range disagree'):
            annotate_evidence(read_json(model_directory(slug)/'architecture.json'),row,ROOT,evidence)

    def test_parallel_backbone_callouts_and_residual(self):
        from llm_architecture_diagrams.rendering.figure import render_figure
        from llm_architecture_diagrams.rendering.review import wire_intrusions
        spec=self.specs['command_a_plus']
        edges=spec['main']['graph']['edges']
        self.assertTrue(any(edge['from']=='layer_input' and edge['to']=='sum' and edge.get('residual') for edge in edges))
        audit={}
        render_figure(spec,audit=audit)
        self.assertEqual(wire_intrusions(audit),[])

    def test_frozen_blind_benchmark_identity(self):
        folder=ROOT/'benchmarks/diagram_to_code/expanded'
        protocol=read_json(folder/'protocol.json')
        oracle=ROOT/'src/llm_architecture_diagrams/benchmarks/heldout_expanded.py'
        self.assertEqual(hashlib.sha256(oracle.read_bytes()).hexdigest(),protocol['oracle_sha256'])
        report=read_json(folder/'results_round1.json')
        for entry in protocol['cases'].values():
            self.assertEqual(hashlib.sha256((folder/'images'/entry['image']).read_bytes()).hexdigest(),entry['image_sha256'])
        for key,digest in report['candidate_sha256'].items():
            self.assertEqual(hashlib.sha256((folder/'candidates'/f'{key}.py').read_bytes()).hexdigest(),digest)

    @unittest.skipUnless(shutil.which('node'),'Node is required for browser arithmetic parity')
    def test_browser_state_calculator_matches_python(self):
        tests=[]
        expected=[]
        for slug in ('qwen4_35b_a3b','qwen3_8_max','gemma4_31b','olmicro_2_7b','lfm3_1_7b','nemotron_3_nano','gpt_oss_20b','command_a_plus','kimi_linear','sensenova_loop_9b','deepseek_v4_flash','deepseek_v4_pro','deepseek_v4_1_flash'):
            spec=self.specs[slug];scenario=state_scenario(spec)
            for prompt,batch,dtype in ((1,1,2),(4096,3,2),(min(scenario['max_prompt'],65536),2,1)):
                tests.append({'scenario':scenario,'prompt':prompt,'batch':batch,'dtype':dtype})
                report=phase_report(spec,'decode',prompt,batch,dtype)
                expected.append([item['bytes_after'] for module in report['modules'] for item in module['states']])
        code="""const fs=require('fs');const {logicalStateRows}=require(process.argv[1]);
        const tests=JSON.parse(fs.readFileSync(0,'utf8'));
        console.log(JSON.stringify(tests.map(t=>logicalStateRows(t.scenario,t.prompt,t.batch,t.dtype).map(s=>s.bytes))));"""
        actual=subprocess.run(['node','-e',code,str(STATIC/'app.js')],input=json.dumps(tests),text=True,capture_output=True,check=True)
        self.assertEqual(json.loads(actual.stdout),expected)
