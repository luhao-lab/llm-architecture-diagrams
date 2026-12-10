"""Tests for the extended executable reference compiler and publication data."""
import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional numerical dependency")
class UnifiedCompilerTests(unittest.TestCase):
    def test_published_constructor_example_executes(self):
        from llm_architecture_diagrams.reference.extended_publication import _definition
        snippet = _definition({"example": {
            "target": "decoder:SwiGLU", "args": [8, 12],
            "kwargs": {}, "inputs": [{"name": "x", "shape": [2, 3, 8]}],
        }})
        namespace = {}
        exec(snippet, namespace)
        self.assertEqual(tuple(namespace["output"].shape), (2, 3, 8))
        meta = {"pilot_view": "qwen3_4b-model.svg", "models": ["qwen3_4b"]}
        namespace = {}
        exec(_definition(meta), namespace)
        self.assertEqual(tuple(namespace["logits"].shape[:2]), (1, 2))
        self.assertEqual(namespace["logits"].device.type, "meta")

    def test_regular_mechanism_compiles_real_projections(self):
        from llm_architecture_diagrams.reference.unified_compile import compile_example
        result = compile_example({
            "target": "decoder:SwiGLU", "args": [8, 12],
            "inputs": [{"name": "x", "shape": [2, 3, 8]}],
        })
        self.assertEqual(result["mode"], "fx-meta")
        edges = {(edge["from"], edge["to"]) for edge in result["graph"]["edges"]}
        self.assertIn(("mechanism_gate_proj", "silu"), edges)
        self.assertIn(("mechanism_up_proj", "mul"), edges)
        self.assertIn(("silu", "mul"), edges)
        self.assertIn(("mul", "mechanism_down_proj"), edges)
        self.assertEqual(result["outputs"][0]["shape"], [2, 3, 8])
        self.assertEqual(result["cost"]["parameters"], 3 * 8 * 12)
        self.assertEqual(result["cost"]["counted_linear_conv_flops"], 3 * 2 * 3 * 2 * 8 * 12)

    def test_dynamic_module_has_verified_shape_boundary(self):
        from llm_architecture_diagrams.reference.unified_compile import compile_example
        result = compile_example({
            "target": "moe:ExpertBank", "args": [8, 12, 3],
            "inputs": [
                {"name": "tokens", "shape": [5, 8]},
                {"name": "indices", "shape": [5, 2], "dtype": "int64", "fill": "ids", "high": 3},
                {"name": "weights", "shape": [5, 2], "fill": "ones"},
            ],
            "opaque": True,
        })
        self.assertEqual(result["mode"], "runtime-verified-boundary")
        self.assertEqual(result["display_mode"], "boundary")
        self.assertEqual(result["outputs"][0]["shape"], [5, 8])
        node_ids = {node["id"] for node in result["graph"]["nodes"]}
        self.assertEqual(node_ids, {"tokens", "indices", "weights", "mechanism", "output_0_mechanism"})
        self.assertEqual(result["inputs"][1]["dtype"], "int64")

    def test_cache_contract_preserves_dtype_and_logical_bytes(self):
        from llm_architecture_diagrams.reference.unified_compile import compile_example
        result = compile_example({
            "target": "attention:GQA", "args": [8, 2, 1, 4],
            "inputs": [
                {"name": "x", "shape": [1, 2, 8]},
                {"name": "cos", "shape": [1, 2, 4], "fill": "ones"},
                {"name": "sin", "shape": [1, 2, 4], "fill": "zeros"},
                {"name": "attention_mask", "shape": [1, 1, 2, 5], "fill": "zeros"},
                {"name": "past_key", "shape": [1, 1, 3, 4]},
                {"name": "past_value", "shape": [1, 1, 3, 4]},
            ],
            "state_names": ["past_key", "past_value", "output.2", "output.3"],
            "opaque": True,
        })
        by_name = {row["name"]: row for row in result["state"]}
        self.assertEqual(by_name["past_key"]["bytes"], 1 * 1 * 3 * 4 * 4)
        self.assertEqual(by_name["output.2"]["bytes"], 1 * 1 * 5 * 4 * 4)
        self.assertEqual(by_name["output.3"]["shape"], [1, 1, 5, 4])
        self.assertEqual(by_name["output.2"]["dtype"], "float32")

    def test_dsa_prefill_specializes_absent_state_and_keeps_real_index_dependency(self):
        from llm_architecture_diagrams.reference.unified_compile import compile_example
        result = compile_example({
            "factory": "dsa_model:glm53_example",
            "input_names": ["input_ids", "position_ids", "visible", "states"],
            "constant_inputs": ["states"],
            "leaf_types": ["dsa_model:DSADecoderLayer", "model_zoo:YarnRotaryEmbedding", "primitives:RotaryEmbedding", "primitives:RMSNorm"],
            "state_names": ["output.1"],
        })
        self.assertEqual(result["mode"], "fx-meta-with-verified-leaves")
        self.assertEqual(result["constant_inputs"], {"states": [None, None, None]})
        nodes = {node["id"]: node for node in result["graph"]["nodes"]}
        self.assertEqual(nodes["mechanism_layers_0"]["label"], "DSA layer 0 · owner")
        self.assertEqual(nodes["mechanism_layers_1"]["label"], "DSA layer 1 · reader")
        edges = {(edge["from"], edge["to"]) for edge in result["graph"]["edges"]}
        self.assertIn(("mechanism_layers_0", "getitem_4"), edges)
        self.assertIn(("getitem_4", "mechanism_layers_1"), edges)

    def test_mutating_leaf_falls_back_to_runtime_boundary(self):
        from unittest.mock import patch

        import torch
        from torch import nn
        from llm_architecture_diagrams.reference.unified_compile import compile_example

        class Writer(nn.Module):
            def forward(self, state, value):
                return state.copy_(value)

        class Pair(nn.Module):
            def __init__(self):
                super().__init__()
                self.writer = Writer()

            def forward(self, state, value):
                self.writer(state, value)
                return state + 1

        model = Pair()
        with patch("llm_architecture_diagrams.reference.unified_compile.sample",
                   return_value=(model, (torch.zeros(1), torch.full((1,), 8.)), ("state", "value"))), \
             patch("llm_architecture_diagrams.reference.unified_compile.resolve", return_value=Writer):
            result = compile_example({"leaf_types": ["fixture:Writer"]})
        self.assertEqual(result["mode"], "runtime-verified-boundary")
        self.assertEqual(result["fallback_error_type"], "UnrepresentedMutationError")
        self.assertIn(("value", "mechanism"),
                      {(edge["from"], edge["to"]) for edge in result["graph"]["edges"]})

    def test_hidden_opaque_writes_cannot_disappear_from_expanded_graph(self):
        import torch
        from torch import nn
        from llm_architecture_diagrams.reference.fx_ir import UnrepresentedMutationError
        from llm_architecture_diagrams.reference.unified_compile import _trace

        class Writer(nn.Module):
            def __init__(self, box):
                super().__init__()
                self.box = box

            def forward(self, value):
                self.box["key"] = value.clone()
                return value

        class Reader(nn.Module):
            def __init__(self, box):
                super().__init__()
                self.box = box

            def forward(self, value):
                return self.box["key"] + value

        class Pair(nn.Module):
            def __init__(self):
                super().__init__()
                box = {}
                self.writer, self.reader = Writer(box), Reader(box)

            def forward(self, value, probe):
                self.writer(value)
                return self.reader(probe)

        with self.assertRaises(UnrepresentedMutationError):
            _trace(Pair(), (torch.full((1,), 8.), torch.ones(1)), ("value", "probe"), (Reader, Writer))

    def test_functional_updated_state_produces_writer_reader_edge(self):
        import torch
        from torch import nn
        from llm_architecture_diagrams.reference.unified_compile import _trace

        class Writer(nn.Module):
            def forward(self, state, value):
                return state + value

        class Reader(nn.Module):
            def forward(self, state):
                return state + 1

        class Pair(nn.Module):
            def __init__(self):
                super().__init__()
                self.writer, self.reader = Writer(), Reader()

            def forward(self, state, value):
                return self.reader(self.writer(state, value))

        graph, _, output = _trace(Pair(), (torch.zeros(1), torch.full((1,), 8.)),
                                  ("state", "value"), (Reader, Writer))
        self.assertEqual(output.item(), 9.)
        self.assertIn(("mechanism_writer", "mechanism_reader"),
                      {(edge["from"], edge["to"]) for edge in graph["edges"]})

    def test_frozen_catalog_matches_current_executable_contracts(self):
        from llm_architecture_diagrams.reference.extended_publication import load
        from llm_architecture_diagrams.reference.unified_compile import generate
        current, frozen = generate(), load()
        self.assertEqual(current["source_hashes"], frozen["source_hashes"])
        self.assertEqual(len(current["variants"]),len(frozen["variants"]))
        for actual, expected in zip(current["variants"], frozen["variants"]):
            self.assertEqual({k:v for k,v in actual.items() if k!="trace"},
                             {k:v for k,v in expected.items() if k!="trace"})
            a, b = actual["trace"],expected["trace"]
            if a is None or b is None:
                self.assertIs(a,b)
                continue
            # FX formatting and backend-specific dynamic expert hit counts
            # are not semantic dependencies or a production performance claim.
            for key in ("mode","graph","boundary_graph","inputs","outputs","state","constant_inputs"):
                self.assertEqual(a[key],b[key],f"{actual['id']} / {key}")
            # A readable view may omit metadata nodes, but its retained edges
            # must come from the real operator graph (or verified boundary).
            source_graph = a["boundary_graph"] if a["display_mode"]=="boundary" else a["graph"]
            allowed = {(edge["from"],edge["to"]) for edge in source_graph["edges"]}
            shown = {(edge["from"],edge["to"]) for edge in a["display_graph"]["edges"]}
            self.assertLessEqual(shown, allowed, actual["id"])
            for key in ("parameters","parameter_bytes"):
                self.assertEqual(a["cost"][key],b["cost"][key],f"{actual['id']} / {key}")


class UnifiedPublicationTests(unittest.TestCase):
    def test_extended_metadata_bound_to_current_code_and_models(self):
        from llm_architecture_diagrams.reference.extended_publication import load, families, model_links
        catalog = load()
        self.assertTrue(catalog["variants"])
        self.assertTrue(families(catalog))
        for model, links in model_links(catalog).items():
            self.assertTrue(all(link["href"].endswith("-" + model) for link in links))
        for variant in catalog["variants"]:
            self.assertTrue(variant["scope"])
            self.assertTrue(variant["limitations"])
            if trace := variant["trace"]:
                self.assertTrue(trace["outputs"])
                self.assertTrue(trace["graph"]["edges"])
                allowed = {"fx-meta", "fx-meta-with-verified-leaves", "runtime-verified-boundary"}
                self.assertIn(trace["mode"], allowed)
