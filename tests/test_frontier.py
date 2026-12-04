"""Verify compressed shared K/V, source-specific recurrence and execution slots."""
import hashlib
import unittest
from collections import Counter

from llm_architecture_diagrams.evidence.architecture import benchmark_binding
from llm_architecture_diagrams.execution.cost import compressed_group_pairs, module_compute, phase_report
from llm_architecture_diagrams.paths import BENCHMARKS, ROOT
from llm_architecture_diagrams.registry.catalog import load_catalog_specs, read_json
from llm_architecture_diagrams.rendering.atlas import render_mechanism
from llm_architecture_diagrams.rendering.review import ambiguous_rails, wire_intrusions
from llm_architecture_diagrams.site.build import bound_reconstructions

COHORT = ('kimi_linear', 'sensenova_loop_9b', 'deepseek_v4_flash', 'deepseek_v4_pro')


class FrontierBackboneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.specs = load_catalog_specs()

    def test_kimi_expanded_nope_cache(self):
        spec = self.specs['kimi_linear']
        modules = {m['id']: m for m in spec['modules']}
        self.assertEqual(modules['kda']['cost']['layers'], 20)
        self.assertEqual(modules['mla']['cost']['layers'], 7)
        self.assertEqual(modules['moe']['cost']['layers'], 26)
        self.assertEqual(modules['mla']['cost']['cache_layout'], 'expanded')
        self.assertTrue(modules['mla']['cost']['no_position_encoding'])
        phase = phase_report(spec, 'decode', 127)
        mla = next(m for m in phase['modules'] if m['id'] == 'mla')
        self.assertEqual([s['shape_after'] for s in mla['states']], [[1, 32, 128, 192], [1, 32, 128, 128]])

    def test_loop_distinguishes_parameter_and_execution_cache_slots(self):
        spec = self.specs['sensenova_loop_9b']
        schedule = spec['main']['execution']
        self.assertEqual(schedule['execution_order'], list(range(4)) + list(range(4, 28))*2 + list(range(28, 32)))
        self.assertEqual((schedule['independent_parameter_layers'], schedule['executed_layers']), (32, 56))
        modules = {m['id']: m for m in spec['modules']}
        for key, expected in {'gqa': (8, 14), 'gdn': (24, 42), 'dense': (32, 56), 'mhc': (48, 96)}.items():
            cost = modules[key]['cost']
            self.assertEqual((cost['parameter_layers'], cost['layers']), expected)
        phase = phase_report(spec, 'decode', 127)
        for key, visits in [('gqa', 14), ('gdn', 42)]:
            states = next(m['states'] for m in phase['modules'] if m['id'] == key)
            self.assertTrue(all(s['layers'] == visits for s in states))

    def test_compressed_pair_count_matches_causal_enumeration(self):
        for ratio in (4, 8, 128):
            for past in (0, 2, 4, 127, 129, 2048):
                for tokens in (1, 5, 137):
                    for topk in (None, 1, 3, 512):
                        expected = sum(min(i//ratio, topk) if topk else i//ratio for i in range(past+1, past+tokens+1))
                        self.assertEqual(compressed_group_pairs(tokens, past, ratio, topk), expected)

    def test_v4_shared_vector_banks_and_grouped_output(self):
        for slug, counts in [('deepseek_v4_flash', {0: 2, 4: 21, 128: 20}), ('deepseek_v4_pro', {4: 30, 128: 31})]:
            with self.subTest(model=slug):
                spec = self.specs[slug]
                self.assertEqual(Counter(spec['main']['execution']['compress_ratios']), counts)
                modules = {m['id']: m for m in spec['modules']}
                d = spec['main']['hidden']
                cost = modules['mqa']['cost']
                h, hd, q, g, r = (cost[k] for k in ('heads','head_dim','qrank','output_groups','output_rank'))
                self.assertEqual(module_compute(modules['mqa'], 1, 1, 127, 'decode')['linear_weight_parameters'], sum(counts.values())*(d*q+q*h*hd+d*hd+h*hd*r+g*r*d))
                phase = phase_report(spec, 'decode', 126)
                states = {s['id']: s for m in phase['modules'] for s in m['states']}
                self.assertEqual(states['window']['shape_after'], [1,127,hd])
                self.assertEqual(states['bank_4']['shape_after'], [1,31,hd])
                self.assertIsNone(states['bank_128']['shape_after'])
                self.assertEqual(states['bank_128']['bytes_after'],0)
                self.assertEqual(states['index_bank']['layers'], counts[4])
                self.assertEqual(states['pool_tail_4']['shape_after'], [1,8,2*hd])
                prefill = phase_report(spec, 'prefill', 128)
                self.assertEqual(prefill['lm_head_flops'], 2*d*spec['main']['vocab'])
                for m in prefill['modules']:
                    for contract in m['tensor_contracts']:
                        for edge in contract['edges']:
                            for tensor in edge['tensors']:
                                self.assertTrue(all(isinstance(dim,int) for dim in tensor['shape']), (m['id'], tensor))

    def test_frozen_results_geometry_and_source_bundle(self):
        results = bound_reconstructions(BENCHMARKS/'diagram_to_code/frontier', self.specs, 'heldout_frontier', 'results_round1.json')
        self.assertEqual(set(results), set(COHORT))
        self.assertEqual(sum(r['total'] for r in results.values()), 15)
        self.assertTrue(all(r['passed']==r['total'] for r in results.values()))
        for slug in COHORT:
            self.assertIn('source_bundle_sha256', benchmark_binding(slug,ROOT))
            record = read_json(ROOT/'data/models'/slug/'evidence.json')
            for snap in [record['source_snapshot']]+record['supplemental_snapshots']:
                if snap.get('license_path'):
                    self.assertEqual(hashlib.sha256((ROOT/snap['license_path']).read_bytes()).hexdigest(), snap['license_sha256'])
            for m in self.specs[slug]['modules']:
                with self.subTest(model=slug, module=m['id']):
                    _, geometry, _ = render_mechanism(self.specs[slug],m)
                    self.assertEqual(wire_intrusions(geometry), [])
                    self.assertEqual(ambiguous_rails(geometry), [])
