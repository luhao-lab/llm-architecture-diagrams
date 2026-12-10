"""Dense compositional graph gates exercised in numerical and static CI."""

from copy import deepcopy
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree as ET

from llm_architecture_diagrams.reference.composition import publication
from llm_architecture_diagrams.reference.composition.ports import verify_expansion


def follow(catalog, model, phase):
    programs = catalog["programs"]
    pid = catalog["models"][model]["phases"][phase]
    result = {}
    levels = ("model", "stack", "block", "gqa", "core")
    for index, level in enumerate(levels):
        graph = programs[pid]
        if graph["level"] != level:
            raise AssertionError(f"Expected {level}, got {graph['level']}")
        result[level] = (pid, graph)
        if index < len(levels) - 1:
            pid = next(op["child"] for op in publication.children(graph)
                       if programs[op["child"]]["level"] == levels[index + 1])
    return result


class DenseCompositionTests(unittest.TestCase):
    def test_nested_calls_share_one_core_asset_per_phase(self):
        catalog = publication.load()
        for phase in ("prefill", "decode"):
            llama, qwen = (follow(catalog, model, phase) for model in ("llama_3_1_8b", "qwen3_8b"))
            self.assertNotEqual(llama["gqa"][0], qwen["gqa"][0])
            self.assertEqual(llama["core"][0], qwen["core"][0])
            core = llama["core"][1]
            q = core["inputs"]['["q"]']["shape"]
            k = core["inputs"]['["k"]']["shape"]
            self.assertEqual((q[1], k[1], q[-1]), (32, 8, 128))
            for path, count in ((llama, 32), (qwen, 36)):
                stack = path["stack"][1]
                self.assertEqual(len(publication.children(stack)), count)
                for index, child in enumerate(publication.children(stack)):
                    self.assertEqual(child["inputs"]['["past_key"]'], f'["caches",{index},0]')
                    self.assertEqual(child["inputs"]['["past_value"]'], f'["caches",{index},1]')

    def test_primitive_definitions_layouts_and_calls_remain_independent(self):
        catalog = publication.load()
        programs = catalog["programs"]
        assets = catalog["assets"]
        llama = follow(catalog, "llama_3_1_8b", "prefill")
        qwen = follow(catalog, "qwen3_8b", "prefill")

        def child(path, level, name):
            operation = next(op for op in publication.children(path[level][1]) if op["target"] == name)
            self.assertIn("source", operation)
            return programs[operation["child"]]

        norm = [child(qwen, "model", "final_norm"),
                child(qwen, "block", "attention_norm"),
                child(qwen, "gqa", "q_norm"), child(qwen, "gqa", "k_norm")]
        self.assertEqual(len({p["definition"] for p in norm}), 1)
        self.assertEqual(len({assets[p["asset"]]["template"] for p in norm}), 1)
        self.assertEqual({p["inputs"]['["x"]']["shape"][-1] for p in norm}, {128, 4096})
        self.assertEqual([p["inputs"]['["x"]']["shape"][1] for p in norm[2:]], [32, 8])
        self.assertNotEqual(norm[2]["asset"], norm[3]["asset"])
        self.assertFalse({"q_norm", "k_norm"} & {o["id"] for o in llama["gqa"][1]["operations"]})
        self.assertEqual(child(qwen, "gqa", "apply_rotary_pair")["level"], "rope")
        self.assertEqual(child(qwen, "model", "rope")["level"], "rope_factors")
        self.assertEqual(child(qwen, "block", "ffn")["level"], "swiglu")
        self.assertNotEqual(child(llama, "model", "rope")["invocation"]["module"],
                            child(qwen, "model", "rope")["invocation"]["module"])

    def test_same_shape_cache_swap_fails_the_direct_forward_gate(self):
        c = publication.load()
        _, block = follow(c, "qwen3_8b", "decode")["block"]
        broken = deepcopy(block)
        call = next(op for op in publication.children(broken) if op["target"] == "attention")
        a, b = '["past_key"]', '["past_value"]'
        self.assertEqual(block["inputs"][call["inputs"][a]], block["inputs"][call["inputs"][b]])
        call["inputs"][a], call["inputs"][b] = call["inputs"][b], call["inputs"][a]
        with self.assertRaisesRegex(ValueError, "direct forward"):
            verify_expansion(broken, c["programs"], block["dependencies"])

    def test_same_shape_output_swap_fails_the_direct_forward_gate(self):
        c = publication.load()
        _, gqa = follow(c, "llama_3_1_8b", "decode")["gqa"]
        key, value = "[2]", "[3]"
        self.assertEqual(gqa["output_ports"][key], gqa["output_ports"][value])
        broken = deepcopy(gqa)
        broken["outputs"][key], broken["outputs"][value] = broken["outputs"][value], broken["outputs"][key]
        with self.assertRaisesRegex(ValueError, "direct forward"):
            verify_expansion(broken, c["programs"], gqa["dependencies"])

    @unittest.skipUnless(find_spec("fitz"), "site rendering dependency")
    def test_rendered_heads_only_variants_keep_geometry_and_link_real_asset(self):
        c = publication.load()
        a, b = c["comparison"].values()
        self.assertNotEqual(a, b)
        self.assertEqual(c["assets"][a]["template"], c["assets"][b]["template"])

        def geometry(path):
            svg = ET.parse(path)
            return [(element.tag.rsplit("}", 1)[-1], element.attrib)
                    for element in svg.iter()
                    if element.tag.rsplit("}", 1)[-1] in {"rect", "path", "polyline", "line", "polygon"}]

        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            publication.publish(root, [], c)
            folder = root / publication.DIRECTORY
            workbench = (folder / "workbench.html").read_text()
            for symbol in ("RMSNorm.forward", "SwiGLU.forward", "apply_rotary_pair", "AttentionCore.forward"):
                self.assertIn(symbol, workbench)
            payload = workbench.split("const catalog = ", 1)[1].split(";\n", 1)[0]
            workbench_catalog = json.loads(payload)
            for model, count in (("llama_3_1_8b", 32), ("qwen3_8b", 36)):
                for phase in ("prefill", "decode"):
                    root = follow(c, model, phase)["model"][0]
                    program = workbench_catalog["programs"][root]
                    graph = workbench_catalog["graphs"][program["image"]]
                    self.assertIn(f"DecoderStack × {count}", graph["svg"])
                    self.assertIn("cos / sin", graph["svg"])
                    boxes = graph["boxes"]
                    spine = ("input_ids", "embedding", "stack", "final_norm", "lm_head", "output_0_lm_head")
                    self.assertEqual(len({boxes[id][0] + boxes[id][2] / 2 for id in spine}), 1)
                    for id in ("stack", "rope", "final_norm"):
                        self.assertIn("child", program["operations"][id])
                        self.assertIn(id, boxes)
            self.assertEqual(geometry(folder / publication.image(a)), geometry(folder / publication.image(b)))
            routes = [follow(c, model, "decode") for model in ("llama_3_1_8b", "qwen3_8b")]
            for route in routes:
                parent = ET.parse(folder / publication.image(route["gqa"][1]["asset"]))
                href = "../" + publication.target(routes[0]["core"][0])
                self.assertIn(href, [node.get("href") for node in parent.iter("{http://www.w3.org/2000/svg}a")])
                page = folder / publication.target(route["core"][0])
                self.assertIn("../" + publication.image(route["core"][1]["asset"]), page.read_text())

    @unittest.skipUnless(find_spec("torch"), "optional numerical dependency")
    def test_frozen_onboarding_and_sparse_replay(self):
        from llm_architecture_diagrams.reference.composition.acceptance import onboarding, sparse_fixtures

        rows = onboarding()
        self.assertEqual(len({row["model"] for row in rows}), 10)
        self.assertTrue(all(row["meta_parameters"] and row["output_ports"] for row in rows))
        self.assertTrue(all(row["mode"] != "runtime-verified-boundary" for row in rows))
        self.assertEqual([row["model"] for row in rows if row["workbench"]],
                         ["llama_3_1_8b", "qwen3_8b"])
        fixtures = sparse_fixtures()
        self.assertEqual(len(fixtures), 2)
        for phases in fixtures.values():
            self.assertEqual(set(phases), {"prefill", "decode"})
            self.assertTrue(all(item["replays"] == 2 for item in phases.values()))

    @unittest.skipUnless(find_spec("torch"), "optional numerical dependency")
    def test_composed_ir_regenerates_from_native_forwards(self):
        from llm_architecture_diagrams.reference.composition.compile import generate

        self.assertEqual(publication.load(), generate())
