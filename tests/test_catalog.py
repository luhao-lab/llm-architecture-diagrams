"""Public catalog regression: source identity, adapter reuse and execution contracts."""
import json
import hashlib
from pathlib import Path
import unittest

from llm_architecture_diagrams.adapters.builders import from_config
from llm_architecture_diagrams.rendering.graph import validate_spec
from llm_architecture_diagrams.execution.cost import phase_report,causal_pairs
from llm_architecture_diagrams.core.semantic_graph import module_graph

from llm_architecture_diagrams.paths import ROOT, DIST, FIXTURES, architecture_path, config_path, model_directory, source_snapshot
from llm_architecture_diagrams.registry.catalog import read_catalog
CATALOG=[r for r in read_catalog() if r['coverage']=='full']


def spec(id):
    row=next(m for m in CATALOG if m['id']==id)
    return json.loads((architecture_path(row["id"])).read_text())


class PublicCatalogTests(unittest.TestCase):
    def test_every_catalog_entry_has_valid_spec_and_fixed_source(self):
        self.assertEqual(len(CATALOG),len({m['id'] for m in CATALOG}))
        self.assertGreaterEqual(len({m['family'] for m in CATALOG}),10)
        for row in CATALOG:
            with self.subTest(model=row['id']):
                s=validate_spec(spec(row['id']))
                for m in s['modules']:module_graph(m,3)
                source=ROOT/row['source_file']
                self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),row['source_sha256'])
                self.assertEqual(s['sources'][1]['sha256'],row['source_sha256'])
                self.assertTrue(s['sources'][0]['url'].startswith('https://'))
                report=phase_report(s,'decode',4096)
                self.assertGreater(report['known_forward_flops'],0)
                self.assertFalse(report['coverage']['forward_cost']['complete_forward'])

    def test_holdout_variants_reuse_reviewed_adapter(self):
        heldouts=[m for m in CATALOG if m.get('holdout_variant')]
        self.assertEqual(len(heldouts),5)
        for row in heldouts:
            with self.subTest(model=row['id']):
                c=json.loads((config_path(row["id"])).read_text())
                rebuilt=from_config(c);s=spec(row['id'])
                self.assertEqual(rebuilt['main'],s['main'])
                self.assertEqual(rebuilt['modules'],s['modules'])

    def test_gpt_oss_sink_and_alternating_capacity(self):
        s=spec('gpt_oss_20b');a=next(m for m in s['modules'] if m['id']=='gqa')
        self.assertEqual(a['cost']['layer_groups'],[{'layers':12},{'layers':12,'window':128}])
        nodes={n['id']:n for n in module_graph(a,3)['nodes']}
        self.assertEqual(nodes['sink']['label'],'Learned sink logit')
        self.assertIn('discard sink',nodes['softmax']['label'])
        r=phase_report(s,'decode',4096);states={x['id']:x for m in r['modules'] for x in m['states']}
        self.assertEqual(states['window_kv']['shape_after'][2],128)
        self.assertEqual(states['global_kv']['shape_after'][2],4097)

    def test_dsa_has_separate_index_cache_and_sparse_pairs(self):
        s=spec('deepseek_v3_2');modules={m['id']:m for m in s['modules']}
        self.assertEqual(modules['mla']['cost']['topk'],2048)
        self.assertEqual(modules['indexer']['cost']['index_head_dim'],128)
        self.assertEqual(modules['indexer']['states'][0]['shape'],['B','S',128])
        self.assertEqual(causal_pairs(1,4096,2048),2048)
        self.assertEqual(causal_pairs(1,4096),4097)

    def test_moe_routing_distinctions(self):
        for id,expected in [('qwen3_30b_a3b','Top-8 probabilities'),('glm_4_7','Top-8 by s + bias'),('gpt_oss_120b','Top-4 logits')]:
            m=next(m for m in spec(id)['modules'] if m['id']=='moe')
            self.assertIn(expected,[n['label'] for n in module_graph(m,3)['nodes']])
        mini=next(m for m in spec('minimax_m2_5')['modules'] if m['id']=='gqa')
        self.assertIn('Across 6,144 features',[n.get('sub') for n in mini['graph']['nodes']])

    def test_gemma3_layer_schedule_and_norms(self):
        s=spec('gemma3_4b');a=next(m for m in s['modules'] if m['id']=='gqa')
        self.assertEqual(a['cost']['layer_groups'],[{'layers':29,'window':1024},{'layers':5}])
        self.assertEqual(sum(n['label']=='RMSNorm (post)' for n in s['main']['graph']['nodes']),2)
