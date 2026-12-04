"""Semantic regression tests for learning figures and trace import."""
import json
import math
from pathlib import Path
import tempfile
import unittest

from llm_architecture_diagrams.rendering.graph import SpecError
from llm_architecture_diagrams.execution.cost import PHASES, grouped_attention_pairs, phase_report
from llm_architecture_diagrams.rendering.atlas import (comparison_report, parse_chrome_trace, phase_summary, publish_learning, render_phase_detail,
                            render_mechanism, state_series, trace_tracks)
from llm_architecture_diagrams.rendering.primitives import causal_cells, delta_example, mechanism_illustration, validate_illustration

from llm_architecture_diagrams.paths import ROOT, DIST, FIXTURES, architecture_path, config_path, model_directory, source_snapshot
from fixture_paths import fixture_spec


def spec(name):
    return json.loads((fixture_spec(name)).read_text())


class LearningViewTests(unittest.TestCase):
    def test_gdn_example_is_decay_then_error_correction(self):
        e=delta_example()
        self.assertEqual(e['faded'],[[.5,1.],[1.5,2.]])
        self.assertEqual(e['prediction'],[.5,1.])
        self.assertEqual(e['update'],[[.75,0.],[0.,0.]])
        self.assertEqual(e['state'],[[1.25,1.],[1.5,2.]])
        self.assertAlmostEqual(e['read'][0],1.25/math.sqrt(2))
        self.assertAlmostEqual(e['read'][1],1/math.sqrt(2))

    def test_causal_visibility_with_window(self):
        self.assertEqual(causal_cells(3),{(0,0),(1,0),(1,1),(2,0),(2,1),(2,2)})
        self.assertNotIn((2,0),causal_cells(3,2))
        self.assertIn((2,1),causal_cells(3,2))

    def test_source_descriptors_are_config_bound(self):
        s=spec('qwen4_35b_a3b');m={m['id']:mechanism_illustration(m) for m in s['modules']}
        self.assertEqual(m['qsa']['tokens_per_group']*m['qsa']['max_selected_groups'],2048)
        self.assertEqual((m['gdn']['value_heads'],m['gdn']['key_dim'],m['gdn']['value_dim']),(32,128,128))
        self.assertEqual(m['hc']['hidden']*m['hc']['streams'],8192)
        self.assertEqual(m['ple']['head_dim']*(m['ple']['max_order']-1)*m['ple']['heads_per_order'],2048)
        self.assertTrue(all(d.get('evidence') for d in m.values()))

    def test_invalid_visual_parameters_are_rejected(self):
        for d in [{'kind':'moe','experts':2,'topk':3,'width':10},
                  {'kind':'shared_loop','independent_parameter_layers':2,'executed_layers':5,'rounds':3}]:
            with self.assertRaises(SpecError):validate_illustration(d)

    def test_state_growth_is_exact_and_partial_coverage_visible(self):
        s=spec('qwen4_35b_a3b');rows=state_series(s,4096,1,2);row=next(x for x in rows if x['context']==4097)
        self.assertEqual(row['capacity_bytes']['growing'],10*2*2*256*4097*2+10*(4097//4)*128*2)
        self.assertEqual(len({r['capacity_bytes']['fixed'] for r in rows}),1)
        self.assertFalse(row['complete'])
        reports={p:phase_report(s,p,4096) for p in PHASES}
        data=comparison_report(s,reports,spec('qwen3_8_flash_next'))
        self.assertFalse(any(m['state_complete'] for m in data['models']))
        self.assertEqual(data['structure']['modules']['gdn'],'resized')
        self.assertIn('Partial coverage',phase_summary(s,reports))

    def test_grouped_index_pair_counts_and_state_boundaries(self):
        for g in (2,4,8):
            for k in (1,2,5):
                for past in (0,1,7,20):
                    for tokens in (1,3,13):
                        lengths=range(past+1,past+tokens+1)
                        want=(sum(t//g for t in lengths),sum(min(t//g,k)*g+t%g for t in lengths))
                        self.assertEqual(grouped_attention_pairs(tokens,past,g,k),want)
        s=spec('qwen4_35b_a3b');d=phase_report(s,'decode',4095)
        records={st['id']:st for m in d['modules'] for st in m['states']}
        self.assertEqual(records['index_keys']['shape_before'],[1,1023,128])
        self.assertEqual(records['index_keys']['shape_after'],[1,1024,128])
        self.assertEqual(records['conv_history']['shape_after'],[1,8192,4])
        self.assertEqual(records['recurrent']['bytes_per_element'],4)
        self.assertEqual(set(d['coverage']['forward_cost']['modeled_modules']),{'ple','qsa','hc','gdn','moe'})
        svg=render_phase_detail(s,d)
        self.assertIn('Compressed index keys',svg)
        self.assertIn('Original token K/V',svg)
        self.assertIn('4 B/element',svg)

    def test_qwen_learning_mechanisms_expose_math_without_changing_overview_budget(self):
        from llm_architecture_diagrams.core.semantic_graph import module_graph
        for name in ('qwen4_35b_a3b','qwen3_8_flash_next'):
            s=spec(name)
            for m in s['modules']:
                self.assertGreater(len(module_graph(m,3)['nodes']),len(module_graph(m,2)['nodes']))
            self.assertIn('MTP',s['learning_scopes'][0]['figure_detail']['title'])
            self.assertEqual(len(s['learning_scopes']),1)

    def test_trace_nested_slices_keep_measured_intervals(self):
        trace={'traceEvents':[{'ph':'M','name':'thread_name','pid':1,'tid':2,'args':{'name':'CPU'}},
            {'ph':'X','name':'outer','cat':'user','pid':1,'tid':2,'ts':100,'dur':10},
            {'ph':'X','name':'inner','cat':'user','pid':1,'tid':2,'ts':102,'dur':3},
            {'ph':'X','name':'other','cat':'kernel','pid':1,'tid':2,'ts':110,'dur':2}]}
        events=parse_chrome_trace(trace,'user')
        self.assertEqual([e['start_us'] for e in events],[0,2])
        self.assertEqual([e['duration_us'] for e in events],[10,3])
        self.assertEqual(len(next(iter(trace_tracks(events).values()))),2)
        with self.assertRaises(SpecError):parse_chrome_trace(trace,'user',max_events=1)

    def test_logical_schedule_requires_data_readiness(self):
        from llm_architecture_diagrams.rendering.schedule import render_schedule
        schedule=json.loads((FIXTURES/'schedules'/'minimax_m4_lookahead.json').read_text())
        self.assertIn('two-layer indexer lookahead',render_schedule(schedule))
        schedule['dependencies'].append({'from':'a3','to':'a0'})
        with self.assertRaises(SpecError):render_schedule(schedule)

    def test_bundle_all_four_views_without_optional_raster(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp); m=publish_learning(spec('qwen3_8b'),out,prompt_tokens=128,png=False,stage_views=False,pdf=True)
            self.assertEqual(set(m['views']),{'architecture','mechanisms','execution','comparison'})
            self.assertTrue((out/'index.html').exists())
            for views in m['views'].values():
                for view in views:self.assertTrue((out/view['file']).is_file())
            import fitz
            with fitz.open(out/'learning_atlas.pdf') as atlas:
                self.assertEqual(len(atlas), sum(len(v) for v in m['views'].values()))
                self.assertEqual({(p.rect.width, p.rect.height) for p in atlas}, {(1640, 1320)})
                for i, page in enumerate(atlas, 1):
                    self.assertIn(f'{i:02d} / {len(atlas):02d}', page.get_text())
                    self.assertTrue(page.get_xobjects())


if __name__=='__main__':unittest.main()
