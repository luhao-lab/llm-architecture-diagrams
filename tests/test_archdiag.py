import json
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET
from pathlib import Path

from llm_architecture_diagrams.rendering.graph import Box, SpecError, layout_graph, render, validate_spec
from llm_architecture_diagrams.adapters.builders import compact_schedule, from_config

from llm_architecture_diagrams.paths import ROOT, DIST, FIXTURES, architecture_path, config_path, model_directory, source_snapshot
from fixture_paths import fixture_spec

class ArchitectureDiagramTests(unittest.TestCase):
    def config(self,name):
        return json.loads((config_path(name)).read_text())

    def test_real_configs_render_and_roundtrip(self):
        for name in ("qwen3_8_max","qwen3_8b","deepseek_v3","llama_3_2_3b","nemotron_3_nano"):
            with self.subTest(name=name):
                spec=from_config(self.config(name))
                svg=render(spec)
                ET.fromstring(svg)
                self.assertEqual(svg,render(json.loads(json.dumps(spec))))
                self.assertIn("Sources:",svg)
                self.assertIn("Logits",svg)
                ET.fromstring(render(spec,view="detailed"))

    def test_hybrid_schedule(self):
        spec=from_config(self.config("qwen3_8_max"))
        counts={m["id"]:m["count"] for m in spec["modules"]}
        self.assertEqual(counts,{"moe":"92 layers","gqa":"23 layers","gdn":"69 layers"})
        self.assertIn("3 GDN → 1 GQA",spec["main"]["schedule"])

    def test_operator_cards_keep_long_notes_in_spec(self):
        spec=from_config(self.config("qwen3_8_max"))
        detail=next(m["detail"] for m in spec["modules"] if m["id"]=="gdn")
        self.assertEqual([e["label"] for e in detail["equations"]],
                         ["Forget","Correct","Write","Read"])
        self.assertEqual(len(detail["metrics"]),4)
        self.assertTrue(any("softplus" in note for note in detail["notes"]))
        svg=render(spec)
        self.assertIn("Fixed state / layer / batch",svg)
        self.assertIn("softplus",svg)
        self.assertNotIn("Column-vector convention",svg)

    def test_deepseek_mixed_dense_moe(self):
        spec=from_config(self.config("deepseek_v3"))
        counts={m["id"]:m["count"] for m in spec["modules"]}
        self.assertEqual(counts,{"dense":"3 layers","moe":"58 layers","mla":"61 layers"})
        self.assertIn("Shared expert output is added directly.",str(spec))
        self.assertNotIn("× sigmoid gate",str(spec))

    def test_routine_modules_are_collapsed_by_default(self):
        spec=from_config(self.config("deepseek_v3"))
        svg=render(spec)
        self.assertNotIn("Dense SwiGLU FFN",svg)
        self.assertIn("Grouped expert routing",svg)
        self.assertIn("Dense 18,432",svg)
        dense=next(m for m in spec["modules"] if m["id"]=="dense")
        dense["expand"]=True
        self.assertIn("Dense SwiGLU FFN",render(spec))
        qwen=render(from_config(self.config("qwen3_8_max")))
        self.assertNotIn("One routed SwiGLU expert",qwen)
        self.assertNotIn("Shared expert gate",qwen)
        self.assertNotIn("Sparse Mixture of Experts",qwen)
        self.assertIn("10 / 512 routed + 1 gated shared",qwen)
        self.assertIn("Shared expert gate",render(from_config(self.config("qwen3_8_max")),view="detailed"))
        self.assertIn("Correct &amp; write",qwen)
        self.assertIn("Q + gate projection",qwen)
        self.assertIn("3× GDN",qwen)

    def test_decoder_height_adapts_to_composition(self):
        from llm_architecture_diagrams.rendering import figure as figure
        with patch("llm_architecture_diagrams.rendering.figure.draw_model",wraps=figure.draw_model) as draw:
            render(from_config(self.config("qwen3_8b")))
            render(from_config(self.config("qwen3_8_max")))
            heights=[call.args[2].h for call in draw.call_args_list]
            self.assertEqual(heights[0],630)
            self.assertGreater(heights[1],770)

    def test_overview_expands_opaque_terms(self):
        svg=render(from_config(self.config("qwen3_8_max")))
        self.assertIn("Depthwise Conv1d + SiLU",svg)
        self.assertNotIn("DW Conv1d",svg)
        self.assertIn("GDN = Gated DeltaNet",svg)
        self.assertIn("Depthwise = Per-channel convolution",svg)

    def test_custom_spec_without_right_column(self):
        spec=json.loads((FIXTURES/"specs"/"synthetic_loop.json").read_text())
        svg=render(spec)
        ET.fromstring(svg)
        self.assertIn("Shared decoder block",svg)
        self.assertIn("Next round",svg)
        self.assertNotIn("Operator details",svg)

    def test_module_order_follows_main_references(self):
        spec=from_config(self.config("deepseek_v3"))
        expected=render(spec)
        spec["modules"].reverse()
        self.assertEqual(expected,render(spec))

    def test_nemotron_layer_recipe_preserves_order(self):
        config=self.config("nemotron_3_nano")
        pattern=config["hybrid_override_pattern"]
        segments=compact_schedule(pattern)
        self.assertEqual("".join(motif*repeats for motif,repeats in segments),pattern)
        self.assertEqual(segments[0],("MEMEM*E",5))
        spec=from_config(config)
        counts={m["id"]:m["count"] for m in spec["modules"]}
        self.assertEqual(counts,{"mamba":"23 blocks","gqa":"6 blocks","moe":"23 blocks"})
        svg=render(spec)
        self.assertEqual("".join(row["motif"]*row["repeat"] for row in spec["main"]["layer_segments"]),pattern)
        stages=[node for node in spec["main"]["graph"]["nodes"] if node["id"].startswith("stage_")]
        self.assertEqual([n["pattern_repeat"] for n in stages],[5,1,1])
        self.assertEqual([[row["repeat"] for row in node["pattern_rows"]] for node in stages],[[2,1],[3,1],[4]])
        self.assertTrue(all(node["shape"]=="sequence" for node in stages))
        self.assertNotIn("schedule_card",spec["main"])
        self.assertIn("repeat ×5",svg)
        self.assertIn("Mamba-2",svg)
        self.assertEqual("".join("".join("".join(item["code"] for item in row["items"])*row["repeat"]
                                        for row in node["pattern_rows"])*node["pattern_repeat"] for node in stages),pattern)
        stages[0]["pattern_rows"][0]["repeat"]+=1
        with self.assertRaises(SpecError):
            validate_spec(spec)
        stages[0]["pattern_rows"][0]["repeat"]-=1
        self.assertIn("1–35",svg)
        self.assertIn("45–52",render(spec,view="detailed"))
        self.assertIn("Causal attention · NoPE",svg)
        self.assertIn("ReLU² expert",svg)
        self.assertIn("Selective state update",svg)
        self.assertIn("B/C group sharing",svg)
        self.assertNotIn("RoPE on Q / K",svg)

    def test_main_spine_is_a_straight_line(self):
        from llm_architecture_diagrams.rendering.figure import render_figure
        from llm_architecture_diagrams.core.semantic_graph import main_graph
        for name in ("qwen3_8_flash_next","nemotron_3_nano"):
            with self.subTest(model=name):
                spec=json.loads((fixture_spec(name)).read_text())
                audit={}
                render_figure(spec,audit=audit)
                spine=main_graph(spec["main"],2)["spine"]
                pairs=set(zip(spine,spine[1:]))
                edges=[edge for edge in audit["edges"] if edge["panel"]=="main" and (edge["from"],edge["to"]) in pairs]
                self.assertEqual(len(edges),len(pairs))
                self.assertLess(max(abs(x-edge["points"][0][0]) for edge in edges for x,_ in edge["points"]),1e-6)

    def test_qsa_gate_uses_top_port_and_single_elbow(self):
        from llm_architecture_diagrams.rendering.figure import render_figure
        spec=json.loads((architecture_path("qwen3_8_flash_next")).read_text())
        audit={}
        render_figure(spec,audit=audit)
        route=next(edge["points"] for edge in audit["edges"] if edge["panel"]=="module:qsa"
                   and (edge["from"],edge["to"])==("sig","mul"))
        self.assertEqual(len(route),3)
        self.assertEqual(route[0][0],route[1][0])
        self.assertLess(route[1][1],route[0][1])
        self.assertEqual(route[1][1],route[2][1])

    def test_dense_grouped_attention_ports_are_straight(self):
        from llm_architecture_diagrams.rendering.figure import render_figure
        spec=from_config(self.config("llama_3_2_3b"))
        audit={}
        render_figure(spec,profile="single-compact",audit=audit)
        incoming=[edge for edge in audit["edges"] if edge["panel"]=="module:gqa" and edge["to"]=="attn"]
        self.assertEqual(len(incoming),3)
        coordinates=[]
        for edge in incoming:
            xs=[p[0] for p in edge["points"]]
            self.assertLess(max(xs)-min(xs),1e-6)
            coordinates.append(xs[0])
        self.assertEqual(len(set(coordinates)),3)

    def test_adjacent_boxes_use_straight_ports(self):
        from llm_architecture_diagrams.rendering.graph import draw_graph,palette
        from llm_architecture_diagrams.rendering.figure import FigureCanvas
        audit={};c=FigureCanvas(300,300,audit)
        graph={"nodes":[{"id":"a","label":"A","rank":0,"lane":.42,"width":.6},{"id":"b","label":"B","rank":1,"lane":.5,"width":.6}],"edges":[{"from":"a","to":"b","from_frac":.5,"to_frac":.5}]}
        draw_graph(c,graph,Box(10,10,280,280),palette("other"))
        points=audit["edges"][0]["points"]
        self.assertEqual(len(points),2)
        self.assertEqual(points[0][0],points[1][0])

    def test_unknown_family_requires_spec(self):
        with self.assertRaisesRegex(SpecError,"Unsupported config"):
            from_config({"model_type":"future_model"})

    def test_invalid_edge_fails(self):
        spec=from_config(self.config("qwen3_8b"))
        spec["modules"][0]["graph"]["edges"][0]["to"]="missing"
        with self.assertRaisesRegex(SpecError,"missing node"):
            render(spec)

    def test_overlapping_graph_nodes_fail(self):
        g={"nodes":[{"id":"a","label":"a","rank":0},{"id":"b","label":"b","rank":0}]}
        with self.assertRaisesRegex(SpecError,"overlap"):
            layout_graph(g,Box(0,0,500,200))

if __name__=="__main__":
    unittest.main()
