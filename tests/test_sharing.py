"""Exact layer-sharing, asymmetric cache, and sparse-index contracts."""
import unittest

from llm_architecture_diagrams.execution.cost import local_block_sparse_pairs, module_compute, phase_report
from llm_architecture_diagrams.paths import BENCHMARKS
from llm_architecture_diagrams.registry.catalog import load_catalog_specs
from llm_architecture_diagrams.rendering.atlas import render_mechanism
from llm_architecture_diagrams.rendering.review import ambiguous_rails, wire_intrusions
from llm_architecture_diagrams.site.build import bound_reconstructions


class SharingBackboneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.specs = load_catalog_specs()

    def test_gemma_shares_full_kv_with_q_only_consumers(self):
        spec = self.specs['gemma4_e4b']
        schedule = spec['main']['execution']['kv_source_layers']
        self.assertEqual(schedule[:24], list(range(24)))
        self.assertEqual(set(schedule[24:]), {22, 23})
        local, global_, _, ple = spec['modules']
        self.assertEqual([local['states'][0]['layer_count'],global_['states'][0]['layer_count']],[20,4])
        for module in (local,global_):
            c = module['cost']
            h,k,d,hd = (c[key] for key in ('heads','kv_heads','hidden','head_dim'))
            expected = d*hd*(2*c['layers']*h+2*module['states'][0]['layer_count']*k)
            self.assertEqual(module_compute(module,1,1,1024,'decode')['linear_weight_parameters'],expected)
        report = phase_report(spec,'decode',1024)
        for module in report['modules'][:2]:
            edges = {edge['canonical_edge'] for edge in module['tensor_contracts'][1]['edges']}
            self.assertIn('shared_kv->attn',edges)
            self.assertNotIn('x->kproj',edges)
            self.assertNotIn('x->vproj',edges)
        self.assertEqual(ple['cost']['table_rows']*ple['cost']['width']*ple['cost']['layers'],2818572288)
        self.assertIn('GELU (tanh)',next(n['label'] for n in ple['graph']['nodes'] if n['id']=='gate'))

    def test_mistral_shares_latent_but_keeps_expansion(self):
        spec = self.specs['mistral_large_4']
        report = phase_report(spec,'decode',4096)
        mla,idx = report['modules'][:2]
        self.assertEqual(sum(s['layers'] for s in mla['states']),63)
        self.assertEqual(idx['states'][0]['layers'],44)
        self.assertEqual([s['shape_after'][-1] for s in mla['states']],[576,512])
        rope,owner,consumer = mla['tensor_contracts']
        self.assertTrue(any(t['name']=='RoPE key' for e in rope['edges'] for t in e['tensors']))
        self.assertFalse(any(t['name']=='RoPE key' for e in owner['edges'] for t in e['tensors']))
        edges = {edge['canonical_edge'] for edge in consumer['edges']}
        self.assertIn('shared->expand',edges)
        self.assertIn('expand->attn',edges)
        self.assertNotIn('x->kv',edges)
        c=spec['modules'][0]['cost']
        d,h,kr,vd=(c[key] for key in ('hidden','heads','kvrank','value_dim'))
        expected=sum(g['layers']*(d*h*(g['nope']+g['rope'])+kr*h*(g['nope']+vd)+d*h*vd+
            (d*(kr+g['rope']) if g['kv_down_projection'] else 0)) for g in c['layer_groups'])
        self.assertEqual(mla['compute']['linear_weight_parameters'],expected)

    def test_mimo_asymmetric_cache_and_attention_arithmetic(self):
        spec = self.specs['mimo_v2_6_flash']
        local,global_ = spec['modules'][:2]
        self.assertEqual([m['cost']['kv_heads'] for m in (local,global_)],[8,4])
        for module in (local,global_):
            c=module['cost'];h,k,d,hd,vd=(c[key] for key in ('heads','kv_heads','hidden','head_dim','value_dim'))
            self.assertEqual((hd,vd),(192,128))
            self.assertEqual([s['shape'][-1] for s in module['states']],[192,128])
            self.assertEqual(module_compute(module,1,1,4096,'decode')['linear_weight_parameters'],
                             c['layers']*d*(h*hd+k*(hd+vd)+h*vd))
        self.assertIn('Inference-only',spec['main']['execution']['training_scope'])

    def test_block_sparse_pairs_and_indexer_layers(self):
        for size in (2,3,5):
            for budget in (1,2,4):
                for past in range(12):
                    for tokens in (1,3,5):
                        expected=sum(min(i//size,budget-1)*size+i%size+1 for i in range(past,past+tokens))
                        self.assertEqual(local_block_sparse_pairs(tokens,past,size,budget),expected)
        for slug,expected in (('minimax_m3',57),('minimax_m3_1_flash',60)):
            gqa,index = self.specs[slug]['modules'][:2]
            self.assertEqual(index['cost']['layers'],expected)
            self.assertEqual(gqa['cost']['layers'],60)
            self.assertEqual(sum(g['layers'] for g in gqa['cost']['layer_groups'] if g['indexed']),expected)

    def test_frozen_results_aggregate_multiple_mechanisms_per_model(self):
        results = bound_reconstructions(BENCHMARKS/'diagram_to_code/sharing',self.specs,
                                        'heldout_sharing','results_round2.json')
        self.assertEqual(len(results),6)
        self.assertEqual(sum(r['total'] for r in results.values()),18)
        self.assertTrue(all(r['passed']==r['total'] for r in results.values()))
        self.assertEqual(results['gemma4_e4b']['total'],6)
        self.assertEqual(results['mistral_large_4']['total'],6)
        self.assertTrue(results['mimo_v2_6_flash']['related'])
        self.assertTrue(results['minimax_m3_1_flash']['related'])

    def test_new_mechanisms_have_unambiguous_routing(self):
        for slug in ('gemma4_e4b','mimo_v2_6_pro','mimo_v2_6_flash','mistral_large_4','minimax_m3','minimax_m3_1_flash'):
            for module in self.specs[slug]['modules']:
                with self.subTest(model=slug,module=module['id']):
                    _,geometry,_=render_mechanism(self.specs[slug],module)
                    self.assertEqual(wire_intrusions(geometry),[])
                    self.assertEqual(ambiguous_rails(geometry),[])
