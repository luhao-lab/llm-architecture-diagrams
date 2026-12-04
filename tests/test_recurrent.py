"""Parameter reuse, state slots, depth-attention and hybrid GLM regression tests."""
import json
import shutil
import subprocess
import unittest

from llm_architecture_diagrams.execution.cost import grouped_attention_pairs, module_compute, phase_report
from llm_architecture_diagrams.paths import BENCHMARKS, STATIC
from llm_architecture_diagrams.registry.catalog import load_catalog_specs
from llm_architecture_diagrams.rendering.atlas import render_mechanism
from llm_architecture_diagrams.rendering.review import ambiguous_rails, wire_intrusions
from llm_architecture_diagrams.site.build import bound_reconstructions
from llm_architecture_diagrams.site.pages import state_scenario


class RecurrentBackboneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows,cls.specs=load_catalog_specs()

    def test_inkling_cache_slots_and_parameter_weight_accounting(self):
        spec=self.specs['inkling_2_mini'];schedule=spec['main']['execution']
        self.assertEqual(schedule['execution_order'],list(range(6))+list(range(6,18))*3+list(range(18,24)))
        self.assertEqual(schedule['cache_slots'],list(range(18))+list(range(24,48))+list(range(18,24)))
        self.assertEqual(set(schedule['cache_slots']),set(range(48)))
        self.assertEqual((schedule['independent_parameter_layers'],schedule['executed_layers']),(24,48))
        modules={m['id']:m for m in spec['modules']}
        for key,p,v in [('local_gqa',20,40),('global_gqa',4,8),('moe',24,48)]:
            module=modules[key];cost=module['cost'];self.assertEqual((cost['parameter_layers'],cost['layers']),(p,v))
            actual=module_compute(module,1,1,4096,'decode')
            self.assertEqual(actual['parameter_layers'],p)
            self.assertGreater(actual['linear_weight_parameters'],0)
            if key!='moe':self.assertEqual(actual['active_linear_weights_per_token'],actual['linear_weight_parameters']*2)
        report=phase_report(spec,'decode',4096)
        self.assertEqual(report['lm_head_flops'],2*2304*200058)
        states=[s for m in report['modules'] for s in m['states']]
        self.assertEqual(sum(s['layers'] for s in states if s['kind']=='kv'),48)
        self.assertEqual(sum(s['layers'] for s in states if s['kind']=='conv'),4*48)
        self.assertTrue(all(s['bytes_per_element']==4 for s in states if s['kind']=='conv'))

    def test_block_attention_residual_and_message_costs(self):
        spec=self.specs['inkling_2_mini'];mods={m['id']:m for m in spec['modules']}
        self.assertEqual(mods['attnres']['cost']['query_vectors'],56)
        self.assertEqual(mods['loop']['cost']['bank_size'],2)
        self.assertEqual(mods['loop']['cost']['layers'],24)
        self.assertEqual(mods['loop']['cost']['parameter_layers'],12)
        self.assertEqual(module_compute(mods['loop'],1,1,2048,'decode')['linear_weight_parameters'],12*16*2304*64)
        self.assertFalse(mods['loop']['states'])
        self.assertFalse(mods['attnres']['states'])
        other=self.specs['inkling_2_small']['main']['execution']
        self.assertEqual(other['executed_layers'],48)
        self.assertFalse(other['parameter_sharing'])

    def test_glm_kda_mhc_and_nope_mla(self):
        spec=self.specs['glm_5_3_flash'];mods={m['id']:m for m in spec['modules']}
        self.assertEqual(mods['kda']['cost']['layers'],34)
        self.assertEqual(mods['mhc']['cost']['layers'],90)
        self.assertEqual(mods['mla']['cost']['layers'],11)
        self.assertEqual(mods['mla']['cost']['rope'],0)
        self.assertEqual(mods['kda']['states'][1]['shape'],['B',64,128,128])
        report=phase_report(spec,'decode',4096)
        by_id={m['id']:m for m in report['modules']}
        self.assertEqual(by_id['mla']['states'][0]['shape_after'],[1,4097,512])
        self.assertEqual(by_id['indexer']['states'][0]['shape_after'],[1,1025,128])
        self.assertEqual(by_id['indexer']['states'][1]['shape_after'],[1,4,256])
        self.assertEqual(by_id['mhc']['compute']['linear_weight_parameters'],90*(2+4)*4*4*4096)

    def test_grouped_attention_pair_count_with_tail(self):
        for g in (2,4,8):
            for k in (1,2,4):
                for p in range(20):
                    for t in (1,3,5):
                        expected_groups=sum(i//g for i in range(p+1,p+t+1))
                        expected_tokens=sum(min(i//g,k)*g+i%g for i in range(p+1,p+t+1))
                        self.assertEqual(grouped_attention_pairs(t,p,g,k),(expected_groups,expected_tokens))

    @unittest.skipUnless(shutil.which('node'),'Node is required to compare browser estimates')
    def test_browser_state_rounding(self):
        spec=self.specs['glm_5_3_flash'];scenario=state_scenario(spec)
        for prompt in (1,2,3,4,4096):
            report=phase_report(spec,'decode',prompt)
            wanted=[s['bytes_after'] for m in report['modules'] for s in m['states']]
            code="const fs=require('fs');const {logicalStateRows}=require(process.argv[1]);const {s,p}=JSON.parse(fs.readFileSync(0,'utf8'));console.log(JSON.stringify(logicalStateRows(s,p,1,2).map(x=>x.bytes)))"
            actual=subprocess.run(['node','-e',code,str(STATIC/'app.js')],input=json.dumps({'s':scenario,'p':prompt}),text=True,capture_output=True,check=True)
            self.assertEqual(json.loads(actual.stdout),wanted)

    def test_new_frozen_results(self):
        results=bound_reconstructions(BENCHMARKS/'diagram_to_code/recurrent',self.specs,'heldout_recurrent','results_round2.json')
        self.assertEqual(len(results),3)
        self.assertEqual(sum(r['total'] for r in results.values()),18)
        self.assertTrue(all(r['passed']==r['total'] for r in results.values()))
        self.assertEqual(results['inkling_2_mini']['total'],7)
        self.assertEqual(results['glm_5_3_flash']['total'],9)
        self.assertTrue(results['inkling_2_small']['related'])

    def test_new_mechanism_wiring(self):
        for key in ('inkling_2_mini','inkling_2_small','glm_5_3_flash'):
            spec=self.specs[key]
            for mod in spec['modules']:
                with self.subTest(model=key,module=mod['id']):
                    _,geometry,_=render_mechanism(spec,mod)
                    self.assertEqual(wire_intrusions(geometry),[])
                    self.assertEqual(ambiguous_rails(geometry),[])
