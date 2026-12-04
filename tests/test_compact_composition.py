"""Readability regressions for the compact architecture overview."""
import json
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

from llm_architecture_diagrams.rendering.figure import available_profiles, main_presentation_graph, render_figure, source_display_label
from llm_architecture_diagrams.core.semantic_graph import main_graph

from llm_architecture_diagrams.paths import ROOT, DIST, FIXTURES, architecture_path, config_path, model_directory, source_snapshot
from llm_architecture_diagrams.registry.catalog import read_catalog
from fixture_paths import fixture_spec
SVG_TEXT="{http://www.w3.org/2000/svg}text"


def model_spec(name):
    return json.loads((fixture_spec(name)).read_text())


class CompactCompositionTests(unittest.TestCase):
    def test_modules_never_occupy_the_backbone_column(self):
        dense=model_spec("qwen3_8b")
        self.assertNotIn("module-grid",available_profiles(dense))
        for name in ("qwen3_8_flash_next","qwen4_35b_a3b"):
            with self.subTest(model=name):
                spec=model_spec(name)
                self.assertIn("module-grid",available_profiles(spec))
                self.assertNotIn("split-stack",available_profiles(spec))
                stacked={}
                render_figure(spec,profile="compact",audit=stacked)
                grid={}
                svg=render_figure(spec,profile="module-grid",audit=grid)
                self.assertEqual(grid["backbone_height"],grid["body_height"])
                self.assertEqual(grid["module_columns"],2)
                self.assertIsNone(grid["inset_module"])
                self.assertLess(grid["height"],stacked["height"]*.80)
                x,y,w,h=grid["main_box"]
                self.assertTrue(all(box[0]>=x+w for box in grid["module_positions"].values()))
                expected={"hc","qsa","ple"}
                if name=="qwen4_35b_a3b":
                    expected.add("gdn")
                self.assertEqual(set(grid["module_positions"]),expected)
                self.assertIn("Gated Residual (HC)",svg)

    def test_qwen4_backbone_and_index_illustration(self):
        spec=model_spec("qwen4_35b_a3b")
        audit={}
        svg=render_figure(spec,audit=audit)
        self.assertIn("Grouped index keys (illustration)",svg)
        self.assertIn("Top 512 groups",svg)
        self.assertIn("green = selected",svg)
        self.assertTrue({"hc","qsa","gdn","ple"}<=set(audit["module_positions"]))
        self.assertTrue(all(node.get("font_scale",1)<=1.12 for node in audit["nodes"] if node["panel"]=="main"))
        edges={(edge["from"],edge["to"]):edge for edge in audit["edges"] if edge["panel"]=="main"}
        spine=main_graph(spec["main"],2)["spine"]
        for a,b in zip(spine,spine[1:]):
            points=edges[a,b]["points"]
            self.assertAlmostEqual(points[0][0],points[-1][0])
        self.assertEqual(svg.count("Gated Residual (HC)"),3)
        self.assertNotIn("HC input mixing",svg)
        self.assertNotIn("HC residual update",svg)
        displayed=main_presentation_graph(spec["main"],spec["modules"])
        self.assertEqual(sum("hc" in n.get("expansion_refs",[]) for n in displayed["nodes"]),1)
        self.assertEqual({n["id"] for n in displayed["nodes"] if n.get("wrapper")},{"attn","moe"})

    def test_default_overview_has_a_full_height_main_column(self):
        for path in sorted([architecture_path(r["id"]) for r in read_catalog() if r["coverage"]=="full"]+list((FIXTURES/"specs").glob("*.json"))):
            with self.subTest(model=path.stem):
                audit={}
                render_figure(json.loads(path.read_text()),audit=audit)
                self.assertEqual(audit["backbone_height"],audit["body_height"])
                left,top,width,height=audit["main_box"]
                self.assertEqual((top,height),(audit["body_box"][1],audit["body_height"]))
                for x,y,w,h in audit["module_positions"].values():
                    self.assertGreaterEqual(x,left+width)
                    self.assertGreaterEqual(y,top)
                    self.assertLessEqual(y+h,top+height)

    def test_multiport_attention_rails_remain_distinct_and_straight(self):
        for name in ("qwen3_8_max","qwen3_8b","nemotron_3_nano"):
            with self.subTest(name=name):
                audit={}
                render_figure(model_spec(name),audit=audit)
                rails=[edge["points"] for edge in audit["edges"]
                       if edge["panel"]=="module:gqa" and edge["to"]=="attn"]
                self.assertEqual(len(rails),3)
                self.assertEqual(len({round(rail[-1][0],3) for rail in rails}),3)
                for rail in rails:
                    self.assertEqual(len(rail),2)
                    self.assertAlmostEqual(rail[0][0],rail[-1][0])

    def test_common_section_title_baseline_and_source_revision(self):
        spec=model_spec("qwen3_8b")
        root=ET.fromstring(render_figure(spec))
        headings={node.text:node.attrib["y"] for node in root.findall(SVG_TEXT)
                  if node.text in ("Model dataflow","Key modules")}
        self.assertEqual(headings["Model dataflow"],headings["Key modules"])
        label=source_display_label({
            "label":"Model config",
            "url":"https://example.org/blob/812d96e123/config.json",
            "sha256":"1c9f263abcdef",
        })
        self.assertEqual(label,"Model config @812d96e [sha:1c9f263]")


if __name__=="__main__":
    unittest.main()
