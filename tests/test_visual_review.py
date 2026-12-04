import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from llm_architecture_diagrams.rendering.graph import SpecError
from llm_architecture_diagrams.rendering.figure import render_figure
from llm_architecture_diagrams.rendering.review import (
    ambiguous_rails, best_candidate, compare_to_baseline, decision_candidate, fingerprint,
    render_candidate, review_metrics, review_overview, segment_inside_length,
)


from llm_architecture_diagrams.paths import ROOT, DIST, FIXTURES, architecture_path, config_path, model_directory, source_snapshot
from fixture_paths import fixture_spec


def spec(name):
    return json.loads((fixture_spec(name)).read_text())


class GeometryTests(unittest.TestCase):
    def test_segment_intrusion(self):
        self.assertGreater(segment_inside_length((0,10),(30,10),(5,5,20,10)),5)
        self.assertEqual(segment_inside_length((0,0),(30,0),(5,5,20,10)),0)

    def test_cache_rail_has_separate_input_and_output(self):
        geometry = {}
        render_figure(spec("gemma2_9b_it"),profile="balanced",
                      expanded_modules=["gqa"],audit=geometry)
        into = next(e for e in geometry["edges"] if e["from"]=="v" and e["to"]=="cache")
        out = next(e for e in geometry["edges"] if e["from"]=="cache" and e["to"]=="value")
        self.assertGreater(into["points"][-1][1],out["points"][0][1])
        self.assertFalse(ambiguous_rails(geometry))

    def test_ambiguous_overlapping_rails_are_detected(self):
        edges = [
            {"panel":"module:a","from":"x","to":"y","points":[(0,20),(0,0)]},
            {"panel":"module:a","from":"y","to":"z","points":[(0,15),(0,5)]},
        ]
        self.assertEqual(len(ambiguous_rails({"edges":edges})),1)

    def test_dirty_baseline_does_not_pass_absolute_gate(self):
        def candidate(name,defects,score,tiny=0):
            return {"id":name,"metrics":{"defects":{"text_collisions":defects},
                                           "score":score,"tiny_text_fraction":tiny}}
        baseline=candidate("baseline",2,100)
        improved_but_dirty=candidate("less-dirty",1,99)
        clean=candidate("clean",0,90,.04)
        for item in (baseline,improved_but_dirty,clean):
            compare_to_baseline(item,baseline)
        self.assertFalse(baseline["eligible"])
        self.assertFalse(improved_but_dirty["eligible"])
        self.assertTrue(clean["eligible"])
        self.assertEqual(best_candidate([baseline,improved_but_dirty,clean])["id"],"clean")
        with self.assertRaisesRegex(SpecError,"failed"):
            decision_candidate({"selected":"less-dirty","reason":"cheaper"},[improved_but_dirty])

    def test_review_cannot_select_regressed_layout(self):
        baseline = {"id":"baseline","metrics":{"defects":{"text_collisions":0},"tiny_text_fraction":0}}
        bad = {"id":"bad","metrics":{"defects":{"text_collisions":1},"tiny_text_fraction":0}}
        compare_to_baseline(bad,baseline)
        self.assertFalse(bad["eligible"])
        with self.assertRaisesRegex(SpecError,"failed"):
            decision_candidate({"selected":"bad","reason":"wider"},[bad])


@unittest.skipUnless(importlib.util.find_spec("fitz"),"PyMuPDF is required for visual review")
class ReviewTests(unittest.TestCase):
    def test_no_clean_candidate_saves_diagnostic_and_fails_strict_gate(self):
        def force_defect(*args):
            metrics=review_metrics(*args)
            metrics["defects"]["text_collisions"]+=1
            return metrics
        with tempfile.TemporaryDirectory() as tmp, patch("llm_architecture_diagrams.rendering.review.review_metrics",side_effect=force_defect):
            root=Path(tmp)
            with self.assertRaisesRegex(SpecError,"absolute geometry gate"):
                review_overview(spec("llama_3_2_3b"),root/"candidates",root/"result.svg",require_quality=True)
            report=json.loads((root/"candidates"/"review.json").read_text())
            self.assertEqual(report["quality_status"],"failed")
            self.assertTrue((root/"result.svg").exists())
            self.assertFalse(any(c["eligible"] for c in report["candidates"]))
            result=review_overview(spec("llama_3_2_3b"),root/"again",root/"again.svg",
                 command=[sys.executable,"-c","import json; print(json.dumps({'selected':'baseline','reason':'looks fine'}))"])
            self.assertEqual(result["mode"],"geometry-fallback")
            self.assertEqual(result["quality_status"],"failed")
            self.assertIn("failed the layout",result["reviewer_error"])

    def test_baseline_render_failure_still_checks_other_profiles(self):
        def fail_baseline(spec,directory,candidate_id,profile,expanded):
            if candidate_id=="baseline":
                raise SpecError("Baseline layout cannot fit")
            return render_candidate(spec,directory,candidate_id,profile,expanded)
        with tempfile.TemporaryDirectory() as tmp, patch("llm_architecture_diagrams.rendering.review.render_candidate",side_effect=fail_baseline):
            root=Path(tmp)
            result=review_overview(spec("llama_3_2_3b"),root/"candidates",root/"result.svg",require_quality=True)
            self.assertNotIn("metrics",result["candidates"][0])
            self.assertEqual(result["quality_status"],"passed")

    def test_gemma_balance_improves_with_source_backed_expansion(self):
        original = spec("gemma2_9b_it")
        before = copy.deepcopy(original)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = review_overview(original,root/"candidates",root/"result.svg")
            self.assertEqual(result["selected"],"focus")
            self.assertGreater(result["selected_metrics"]["column_balance"],.85)
            self.assertTrue(all(value==0 for value in result["remaining_defects"].values()))
            self.assertIn("K/V cache",(root/"result.svg").read_text())
            self.assertTrue((root/"result.png").exists())
            self.assertEqual(original,before)
            self.assertEqual(result["spec_sha256"],fingerprint(before))

    def test_legacy_spec_does_not_expand_just_to_fill_space(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = review_overview(spec("llama_3_2_3b"),root/"candidates",root/"result.svg")
            self.assertFalse(any(c["expanded_modules"] for c in result["candidates"]))
            self.assertEqual(result["selected"],"single-compact")
            self.assertEqual(result["composition"],"single-focus")
            baseline=result["candidates"][0]["metrics"]
            compact=result["selected_metrics"]
            self.assertLess(compact["width"]*compact["height"],baseline["width"]*baseline["height"])
            self.assertLess(compact["module_largest_blank_band"],baseline["module_largest_blank_band"])
            self.assertTrue(all(value==0 for value in compact["defects"].values()))

    def test_saved_visual_review_rounds_reproduce_refinement(self):
        original=spec("qwen3_8_max_source")
        first={"selected":"balanced","reason":"Try the detailed GQA at wider spacing",
               "spec_sha256":fingerprint(original),
               "refinement":{"profile":"spacious","expanded_modules":["gqa"]}}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            initial=review_overview(original,root/"candidates",root/"result.svg",decision=first)
            self.assertTrue(initial["pending_refinement"])
            packet=json.loads((root/"candidates"/"review_packet.json").read_text())
            self.assertEqual(packet["spec_sha256"],fingerprint(original))
            self.assertTrue(any(c["id"]=="refined-1" for c in packet["candidates"]))
            second={"selected":"balanced","reason":"Keep the compact GQA because expansion adds low-priority detail"}
            final=review_overview(original,root/"candidates",root/"result.svg",decision=[first,second])
            self.assertFalse(final["pending_refinement"])
            self.assertEqual(final["mode"],"reviewed")
            self.assertEqual(len(final["review_rounds"]),2)
            self.assertEqual(final["spec_sha256"],fingerprint(original))

    def test_strict_visual_review_reports_provider_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with self.assertRaisesRegex(SpecError,"Required visual reviewer failed"):
                review_overview(spec("llama_3_2_3b"),root/"candidates",root/"result.svg",
                                command=[sys.executable,"-c","raise SystemExit(1)"],require_vision=True)
            report=json.loads((root/"candidates"/"review.json").read_text())
            self.assertEqual(report["mode"],"geometry-fallback")
            self.assertTrue((root/"result.svg").exists())

    def test_provider_reads_images_and_requests_refinement(self):
        code = r"""
import json, pathlib, sys
p=json.load(sys.stdin)
for candidate in p["candidates"]:
    if candidate.get("image_path"):
        assert pathlib.Path(candidate["image_path"]).read_bytes()[:8]==b'\x89PNG\r\n\x1a\n'
r={"selected":"balanced","reason":"Preserve the two compact panels"}
if p["previous_decision"] is None:
    r["refinement"]={"profile":"spacious","expanded_modules":["gqa"]}
else:
    assert any(c["id"]=="refined-1" for c in p["candidates"])
print(json.dumps(r))
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = review_overview(
                spec("qwen3_8_max_source"),root/"candidates",root/"result.svg",
                command=[sys.executable,"-c",code],
            )
            self.assertEqual(result["mode"],"vision-provider")
            self.assertEqual(len(result["review_rounds"]),2)
            self.assertTrue(any(c["id"]=="refined-1" for c in result["candidates"]))

    def test_reviewer_error_uses_geometry_fallback(self):
        code = 'import json; print(json.dumps({"selected":"missing","reason":"invalid"}))'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = review_overview(
                spec("gemma2_9b_it"),root/"candidates",root/"result.svg",
                command=[sys.executable,"-c",code],
            )
            self.assertEqual(result["mode"],"geometry-fallback")
            self.assertIn("unknown candidate",result["reviewer_error"])
            self.assertTrue((root/"result.svg").exists())


if __name__=="__main__":
    unittest.main()
