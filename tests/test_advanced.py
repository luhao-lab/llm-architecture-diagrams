"""Regression checks for the next source-reviewed text-backbone cohort."""
import unittest

from llm_architecture_diagrams.execution.cost import chunked_causal_pairs, module_compute
from llm_architecture_diagrams.paths import BENCHMARKS
from llm_architecture_diagrams.registry.catalog import load_catalog_specs
from llm_architecture_diagrams.rendering.atlas import render_mechanism
from llm_architecture_diagrams.rendering.review import wire_intrusions, ambiguous_rails
from llm_architecture_diagrams.site.build import bound_reconstructions


class AdvancedBackboneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.specs=load_catalog_specs()

    def test_chunked_causal_pairs_reset_at_chunk_boundary(self):
        for chunk in (2,3,8):
            for past in range(12):
                for tokens in (1,3,5):
                    expected=sum(i%chunk+1 for i in range(past,past+tokens))
                    self.assertEqual(chunked_causal_pairs(tokens,past,chunk),expected)
        self.assertEqual(chunked_causal_pairs(1,8192,8192),1)

    def test_llama4_router_weights_inputs_and_chunked_mask(self):
        spec=self.specs['llama_4_maverick']
        a,m,f=spec['modules']
        self.assertEqual(m['cost']['routing_weight_location'],'input')
        self.assertEqual(m['cost']['layers'],24)
        self.assertEqual(f['cost']['layers'],24)
        self.assertEqual(a['cost']['layer_groups'],[{'layers':36,'chunk_size':8192},{'layers':12}])
        self.assertTrue(any(edge['from']=='scale' and edge['to']=='expert' for edge in m['graph']['edges']))
        svg,_,_=render_mechanism(spec,m)
        self.assertIn('Weight inputs',svg)
        svg,_,_=render_mechanism(spec,a)
        self.assertIn('Chunked vs full causal mask',svg)

    def test_gemma_parallel_branch_and_ergo_stable_gate(self):
        g=self.specs['gemma4_26b_a4b']
        self.assertEqual(g['modules'][-1]['cost']['shared_branch'],'dense')
        self.assertNotIn('fnorm',{n['id'] for n in g['main']['graph']['nodes']})
        gate=next(m for m in self.specs['amazon_ergo']['modules'] if m['id']=='residual_gate')
        self.assertIn('softplus',next(n['sub'] for n in gate['graph']['nodes'] if n['id']=='b'))

    def test_latent_expert_cost_and_full_width_shared_branch(self):
        spec=self.specs['nemotron_3_ultra']
        m=next(m for m in spec['modules'] if m['id']=='moe')
        c=m['cost']
        self.assertEqual(c['latent_dim'],2048)
        d,r,w,e,k,l=(c[key] for key in ('hidden','latent_dim','width','experts','topk','layers'))
        expected=l*(2*r*w*k+2*d*c['shared_width']+d*e+2*d*r)
        self.assertEqual(module_compute(m,1,1,4096,'decode')['active_linear_weights_per_token'],expected)
        self.assertTrue(any(edge['from']=='x' and edge['to']=='shared' for edge in m['graph']['edges']))
        self.assertFalse(any(edge['from']=='latent_in' and edge['to']=='shared' for edge in m['graph']['edges']))
        svg,geometry,_=render_mechanism(spec,m)
        self.assertEqual(wire_intrusions(geometry),[])
        self.assertEqual(ambiguous_rails(geometry),[])
        self.assertIn('Restore original hidden width',svg)

    def test_frozen_advanced_results_match_exact_models_and_variant_scopes(self):
        results=bound_reconstructions(BENCHMARKS/'diagram_to_code/advanced',self.specs,
                                    'heldout_advanced','results_round2.json')
        self.assertEqual(len(results),7)
        self.assertEqual(sum(item['total'] for item in results.values()),16)
        self.assertTrue(all(item['passed']==item['total'] for item in results.values()))
        self.assertFalse(results['nemotron_3_ultra']['related'])
        self.assertTrue(results['nemotron_3_5_super_vl']['related'])
        self.assertTrue(results['nemotron_3_5_lightning']['related'])
