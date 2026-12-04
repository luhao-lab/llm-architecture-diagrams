"""Regression checks for expanded cache, heterogeneous experts and rotary variants."""
import json
import unittest
from collections import Counter

from llm_architecture_diagrams.execution.cost import module_compute, phase_report
from llm_architecture_diagrams.registry.catalog import load_catalog_specs,read_json
from llm_architecture_diagrams.paths import ROOT,BENCHMARKS
from llm_architecture_diagrams.rendering.atlas import render_mechanism
from llm_architecture_diagrams.rendering.review import wire_intrusions,ambiguous_rails
from llm_architecture_diagrams.site.build import bound_reconstructions

COHORT=('hy4','ling_3_1_flash','ling_3_2_air','nemotron_3_5_bolt','phi_4_multimodal')


class VariantBackboneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _,cls.specs=load_catalog_specs()

    def test_ling_cache_and_direct_gate_cost(self):
        for slug,h,l,group,first,qr in [('ling_3_1_flash',64,72,8,4,1536),('ling_3_2_air',32,42,6,2,None)]:
            with self.subTest(model=slug):
                spec=self.specs[slug];modules={m['id']:m for m in spec['modules']};d=spec['main']['hidden']
                full=l//group;rec=l-full
                self.assertEqual(spec['main']['execution']['layer_types'].count('full_attention'),full)
                self.assertEqual(modules['dense']['cost']['layers'],first)
                self.assertEqual(modules['kda']['cost']['layers'],rec)
                self.assertEqual(modules['mla']['cost']['qrank'],qr)
                self.assertEqual(modules['mla']['cost']['cache_layout'],'expanded')
                self.assertEqual(modules['mla']['cost']['gate_width'],h)
                self.assertEqual(module_compute(modules['kda'],1,1,16,'decode')['linear_weight_parameters'],rec*(6*d*h*128+d*h))
                report=phase_report(spec,'decode',127)
                mla=next(m for m in report['modules'] if m['id']=='mla')
                self.assertEqual([s['shape_after'] for s in mla['states']],[[1,h,128,192],[1,h,128,128]])
                self.assertEqual(sum(s['bytes_after'] for s in mla['states']),2*full*h*128*(192+128))

    def test_hy_per_layer_index_sharing_and_ihc_weights(self):
        spec=self.specs['hy4'];m={m['id']:m for m in spec['modules']}
        self.assertEqual(spec['main']['execution']['indexer_types'].count('full'),21)
        self.assertEqual(m['mla']['states'][0]['shape'],['B','S',576])
        self.assertEqual(m['indexer']['cost']['layers'],21)
        self.assertEqual(m['indexer']['states'][0]['shape'],['B','S',128])
        self.assertEqual(m['mla']['cost']['gate_width'],64*256)
        self.assertEqual(module_compute(m['ihc'],1,1,16,'decode')['linear_weight_parameters'],(156*2+1)*4*4*6144)

    def test_bolt_uses_exact_block_geometry_for_parameters_and_shapes(self):
        spec=self.specs['nemotron_3_5_bolt'];raw=read_json(ROOT/'data/models/nemotron_3_5_bolt/config.raw.json')['llm_config']
        moe=next(m for m in spec['modules'] if m['id']=='moe');groups=Counter((b['n_routed_experts'],b['num_experts_per_tok'],b['moe_intermediate_size']) for b in raw['block_configs'] if b['block_type']=='moe')
        self.assertEqual(len(spec['main']['execution']['layer_types']),88)
        self.assertEqual(moe['cost']['layer_groups'],[{'layers':n,'experts':e,'topk':k,'width':w} for (e,k,w),n in sorted(groups.items())])
        d,latent,shared=raw['hidden_size'],raw['moe_latent_size'],raw['moe_shared_expert_intermediate_size']
        full=active=0
        for (e,k,w),n in groups.items():
            common=2*d*latent+2*d*shared+d*e
            full+=n*(common+2*latent*w*e)
            active+=n*(common+2*latent*w*k)
        compute=module_compute(moe,1,1,127,'decode')
        self.assertEqual(compute['linear_weight_parameters'],full)
        self.assertEqual(compute['active_linear_weights_per_token'],active)
        self.assertEqual(compute['linear_flops'],2*active)
        phase=phase_report(spec,'decode',127)
        contracts=next(m for m in phase['modules'] if m['id']=='moe')['tensor_contracts']
        for group in contracts:
            for edge in group['edges']:
                for t in edge['tensors']:
                    self.assertTrue(all(isinstance(x,int) for x in t['shape']))
        ssm=next(m for m in spec['modules'] if m['id']=='mamba')['states'][1]
        self.assertEqual(ssm['dtype'],'activation')

    def test_phi_fused_projection_and_partial_rotary(self):
        spec=self.specs['phi_4_multimodal'];modules={m['id']:m for m in spec['modules']}
        graph=modules['gqa']['graph'];nodes={n['id']:n for n in graph['nodes']}
        self.assertIn('96 of 128',nodes['rope']['sub'])
        self.assertEqual(nodes['qkv']['runtime'][0]['output'],['B','T',5120])
        self.assertIn('channels',nodes['qproj']['sub'])
        self.assertTrue(all(e.get('tensors') for e in modules['dense']['graph']['edges']))
        self.assertTrue(spec['main']['tied_embeddings'])

    def test_frozen_reconstructions_and_geometry(self):
        results=bound_reconstructions(BENCHMARKS/'diagram_to_code/variants',self.specs,'heldout_variants','results_round2.json')
        self.assertEqual(set(results),set(COHORT))
        self.assertEqual(sum(r['total'] for r in results.values()),15)
        self.assertTrue(all(r['passed']==r['total'] for r in results.values()))
        for slug in COHORT:
            spec=self.specs[slug]
            for mod in spec['modules']:
                with self.subTest(model=slug,module=mod['id']):
                    _,geometry,_=render_mechanism(spec,mod)
                    self.assertEqual(wire_intrusions(geometry),[])
                    self.assertEqual(ambiguous_rails(geometry),[])
