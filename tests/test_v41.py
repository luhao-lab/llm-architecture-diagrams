"""Regression checks for CSA2 ownership, Single-Pass mHC and Engram contracts."""
from collections import Counter
import json
import unittest

from llm_architecture_diagrams.execution.cost import causal_pairs, compressed_group_pairs, module_compute, phase_report
from llm_architecture_diagrams.paths import BENCHMARKS, ROOT
from llm_architecture_diagrams.registry.catalog import load_catalog_specs
from llm_architecture_diagrams.rendering.atlas import render_mechanism
from llm_architecture_diagrams.rendering.review import ambiguous_rails, wire_intrusions
from llm_architecture_diagrams.site.build import bound_reconstructions

SLUG = 'deepseek_v4_1_flash'


class DeepSeekV41Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.specs = load_catalog_specs()
        cls.spec = cls.specs[SLUG]
        cls.modules = {m['id']:m for m in cls.spec['modules']}

    def test_full_reindex_reuse_schedule(self):
        exe = self.spec['main']['execution']
        rows = exe['csa2_schedule']
        self.assertEqual(exe['reference_prefill_layers'], 40)
        self.assertEqual(exe['executed_layers'], 40)
        self.assertEqual(Counter(row['mode'] for row in rows), {'swa':2, 'full':4, 'reindex':4,'reuse':30})
        self.assertEqual([row['layer'] for row in rows if row['mode']=='full'], [2,8,14,20])
        self.assertEqual([row['kv_source'] for row in rows[20:]], [20]*20)
        self.assertEqual([row['index_source'] for row in rows[20:]], [i for i in (20,24,28,32,36) for _ in range(4)])
        for row in rows[2:]:
            self.assertLessEqual(row['kv_source'], row['index_source'])
            self.assertLessEqual(row['index_source'], row['layer'])
            self.assertEqual(row['ratio'], rows[row['kv_source']]['ratio'])

    def test_cache_banks_and_table_history(self):
        report=phase_report(self.spec,'decode',128)
        states={s['id']:s for m in report['modules'] for s in m['states']}
        self.assertEqual(states['window']['layers'],40)
        self.assertEqual(states['window']['shape_after'],[1,128,512])
        for prefix,hd in [('bank',512),('index_bank',128)]:
            self.assertEqual(states[f'{prefix}_1']['layers'],1)
            self.assertEqual(states[f'{prefix}_1']['shape_after'],[1,129,hd])
            self.assertEqual(states[f'{prefix}_2']['layers'],3)
            self.assertEqual(states[f'{prefix}_2']['shape_after'],[1,64,hd])
        self.assertEqual(states['pool_tail']['shape_after'],[1,2,512])
        self.assertEqual(states['pool_tail']['bytes_after'],3*2*2*512*4)
        self.assertEqual(states['token_history']['bytes_after'],129*8)
        self.assertEqual(self.modules['engram']['cost']['table_rows']*256,196613849600)

    def test_arithmetic_counts_only_owned_projections(self):
        d,hd,h,qr,ik,ih=5120,512,64,1280,128,32
        self.assertEqual(module_compute(self.modules['compressor'],1,1,127,'decode')['linear_weight_parameters'],7*d*hd)
        index=module_compute(self.modules['indexer'],1,1,127,'decode')
        self.assertEqual(index['linear_weight_parameters'],8*(qr*ih*ik+d*ih)+4*hd*ik)
        self.assertEqual(self.modules['mhc']['cost']['layers'],80)
        self.assertEqual(module_compute(self.modules['mhc'],1,1,127,'decode')['linear_weight_parameters'],80*(2+4)*4*4*d)
        self.assertEqual(module_compute(self.modules['engram'],1,1,127,'decode')['linear_weight_parameters'],2*24*256*5*d)
        attn=module_compute(self.modules['mqa'],1,1,4096,'decode')
        pairs=40*causal_pairs(1,4096,128)+18*compressed_group_pairs(1,4096,2,512)+20*compressed_group_pairs(1,4096,1,512)
        self.assertEqual(attn['core_flops'],4*h*hd*pairs)
        self.assertEqual(phase_report(self.spec,'prefill',128)['lm_head_flops'],2*d*129280)

    def test_diagrams_and_resolved_shapes(self):
        for m in self.spec['modules']:
            with self.subTest(module=m['id']):
                _,geom,_=render_mechanism(self.spec,m)
                self.assertEqual(wire_intrusions(geom),[])
                self.assertEqual(ambiguous_rails(geom),[])
        for phase in ('prefill','decode'):
            for m in phase_report(self.spec,phase,127)['modules']:
                for group in m['tensor_contracts']:
                    for edge in group['edges']:
                        for t in edge['tensors']:
                            self.assertTrue(all(isinstance(x,int) for x in t['shape']),(m['id'],t))

    def test_frozen_reconstruction(self):
        folder=BENCHMARKS/'diagram_to_code/v41'
        initial=json.loads((folder/'round1/results_round1.json').read_text())
        self.assertEqual((initial['passed'],initial['total']),(12,15))
        results=bound_reconstructions(folder,self.specs,'heldout_v41','results_round2.json')
        self.assertEqual((results[SLUG]['passed'],results[SLUG]['total']),(15,15))
        self.assertIn('source_bundle_sha256',self.spec['evidence_contract']['architecture_review'])
