"""Protect architecture evidence and publication from stale configuration and benchmarks."""
from copy import deepcopy
import json
import shutil
from pathlib import Path
import tempfile
import unittest

from llm_architecture_diagrams.adapters.builders import from_config
from llm_architecture_diagrams.adapters.compatibility import validate_variant
from llm_architecture_diagrams.core.schema import SpecError
from llm_architecture_diagrams.evidence.architecture import make_review, verify_review
from llm_architecture_diagrams.paths import BENCHMARKS, ROOT, model_directory
from llm_architecture_diagrams.registry.catalog import load_catalog_specs, read_json, write_json
from llm_architecture_diagrams.site.build import bound_benchmark, bound_reconstructions


class ArchitectureContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.specs = load_catalog_specs()

    def test_full_atlas_has_review_and_matching_configuration_facts(self):
        counts = {}
        for row in self.rows:
            if row['coverage'] != 'full':
                continue
            contract = self.specs[row['id']]['evidence_contract']
            mode = contract['architecture_review']['mode']
            counts[mode] = counts.get(mode, 0)+1
            self.assertTrue(all(fact['status'] != 'unresolved' for fact in contract['configuration']['facts']))
            self.assertTrue(any(fact['path'].startswith('modules.') for fact in contract['configuration']['facts']))
        self.assertGreaterEqual(counts['adapter-replay'],38)
        self.assertGreaterEqual(counts['reviewed-spec'],4)

    def test_activation_mutation_is_rejected_before_adapter_dispatch(self):
        config = read_json(model_directory('seed_oss_36b')/'config.json')
        config['hidden_act'] = 'gelu'
        with self.assertRaisesRegex(SpecError, 'activation'):
            from_config(config)

    def test_variant_rejects_new_semantic_flags(self):
        old = read_json(model_directory('qwen3_4b')/'config.raw.json')
        new = deepcopy(old)
        new['attention_bias'] = not old.get('attention_bias', False)
        with self.assertRaisesRegex(SpecError, 'attention_bias'):
            validate_variant(old, new)
        new = deepcopy(old)
        new['hidden_size'] *= 2
        self.assertEqual(validate_variant(old, new), {'hidden_size'})

    def test_stale_review_rejects_changed_graph(self):
        slug = 'qwen4_35b_a3b'
        folder = model_directory(slug)
        row = read_json(folder/'model.json')
        raw = read_json(folder/'architecture.json')
        record = read_json(folder/'evidence.json')
        raw['main']['layers'] -= 1
        with self.assertRaisesRegex(SpecError, 'stale'):
            verify_review(raw, row, ROOT, record)

    def test_review_cannot_hide_removed_configuration_fields(self):
        slug = 'seed_oss_36b'
        folder = model_directory(slug)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = model_directory(slug, root)
            target.parent.mkdir(parents=True)
            shutil.copytree(folder, target)
            record = read_json(target/'evidence.json')
            row = read_json(target/'model.json')
            spec = read_json(target/'architecture.json')
            config = read_json(target/'config.json')
            config.pop('hidden_act')
            record['architecture_review'] = make_review(config, spec, record, 'adapter-replay')
            write_json(target/'config.json', config)
            with self.assertRaisesRegex(SpecError, 'differs from snapshot'):
                verify_review(spec, row, root, record)

    def test_benchmark_labels_require_current_artifacts(self):
        report = read_json(BENCHMARKS/'expanded/report.json')
        slug = 'granite_4_1_30b'
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp)/'report.json'
            report['models'][slug]['binding']['architecture_sha256'] = 'stale'
            file.write_text(json.dumps(report))
            results = bound_benchmark(file, self.specs, 'expanded')['models']
            self.assertNotIn(slug, results)
            self.assertEqual(len(results), len(report['models'])-1)
            report['benchmark_sha256'] = 'stale'
            file.write_text(json.dumps(report))
            self.assertEqual(bound_benchmark(file, self.specs, 'expanded'), {})

    def test_new_clean_room_cases_match_frozen_contract(self):
        results = bound_reconstructions(BENCHMARKS/'diagram_to_code/contracts', self.specs)
        self.assertEqual(set(results), {'granite_4_1_30b', 'trinity_large'})
        self.assertTrue(all(result['passed'] == result['total'] == 3 for result in results.values()))

    def test_centered_and_grid_compositions_reduce_layout_defects(self):
        from llm_architecture_diagrams.rendering.review import review_overview
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            granite = review_overview(self.specs['granite_4_1_30b'], root/'granite', root/'granite.svg')
            candidate = next(c for c in granite['candidates'] if c['profile']=='single-centered')
            baseline = granite['candidates'][0]['metrics']
            self.assertTrue(candidate['eligible'])
            self.assertLess(candidate['metrics']['module_largest_blank_band'], baseline['module_largest_blank_band'])
            qwen4 = review_overview(self.specs['qwen4_35b_a3b'], root/'qwen4', root/'qwen4.svg')
            candidate = next(c for c in qwen4['candidates'] if c['profile']=='module-grid-readable')
            self.assertTrue(candidate['eligible'])
            self.assertGreaterEqual(candidate['metrics']['core_font_p10_at_1200'], 9.0)
            self.assertEqual(candidate['metrics']['backbone_full_height_ratio'], 1.0)
