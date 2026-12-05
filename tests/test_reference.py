"""Executable semantics and publication contracts for standard references."""
import importlib.util
import unittest

from llm_architecture_diagrams.reference.publication import load, load_decoder, core_code, PACKAGE


class ReferenceMetadataTests(unittest.TestCase):
    def test_common_topology_and_cache_storage(self):
        catalog, report = load()
        variants = catalog["variants"]
        topology = lambda v: [(e["from"], e["to"], e["kind"]) for e in v["graph"]["edges"]]
        self.assertEqual([v["name"] for v in variants], ["MHA", "GQA", "MQA"])
        self.assertTrue(all(topology(v) == topology(variants[0]) for v in variants))
        self.assertEqual([v["state_bytes_per_token"] for v in variants], [2048, 512, 256])
        self.assertEqual(len(report["cases"]), 12)
        self.assertTrue(all(case["passed"] for case in report["cases"]))
        self.assertEqual({b["model"] for b in report["bindings"]}, {"llama_3_1_8b", "qwen3_4b"})

    def test_dense_reference_family_and_projection(self):
        catalog, report = load_decoder()
        rows = {row["model"]: row for row in catalog["models"]}
        self.assertEqual(set(rows), {"llama_3_1_8b", "llama_3_2_3b", "qwen3_4b", "qwen3_8b", "qwen3_14b"})
        self.assertEqual(len(report["cases"]), 40)
        self.assertTrue(rows["qwen3_4b"]["tied_embeddings"])
        self.assertFalse(rows["llama_3_1_8b"]["tied_embeddings"])
        for row in rows.values():
            self.assertEqual(set(row["views"]), {"gqa", "swiglu", "decoder_layer", "model"})
            for view in row["views"].values():
                edges = {(e["from"], e["to"], e["kind"]) for e in view["graph"]["edges"]}
                display = {(e["from"], e["to"], e["kind"]) for e in view["display_graph"]["edges"]}
                self.assertTrue(display <= edges)
        qwen = rows["qwen3_4b"]["views"]["gqa"]["graph"]
        llama = rows["llama_3_1_8b"]["views"]["gqa"]["graph"]
        self.assertIn("q_norm", {n["id"] for n in qwen["nodes"]})
        self.assertNotIn("q_norm", {n["id"] for n in llama["nodes"]})

    def test_sparse_mechanism_reuse_and_cache_contract(self):
        from llm_architecture_diagrams.reference.sparse_publication import load_sparse
        catalog, report = load_sparse()
        ids = {b["model"]: b["variant"] for b in catalog["moe_bindings"]}
        self.assertEqual(len(ids), 8)
        self.assertEqual(len(set(ids.values())), 5)
        self.assertEqual(ids["deepseek_v3"], ids["deepseek_v3_1"])
        self.assertEqual(ids["deepseek_v3_1"], ids["deepseek_v3_2"])
        self.assertEqual(ids["glm_5"], ids["glm_5_3"])
        dims = catalog["mla_models"][0]["dimensions"]
        self.assertEqual(dims["cache_elements_per_token"], 576)
        self.assertEqual(dims["expanded_kv_elements_per_token"], 40960)
        self.assertEqual(len(report["cases"]), 31)

    def test_display_code_is_extracted_from_reference(self):
        source = (PACKAGE / "attention.py").read_text()
        code = core_code(source)
        self.assertIn("class AttentionCore(nn.Module):", code)
        self.assertIn("scores = qk_scores(q, k, self.scale)", code)
        self.assertIn("return context, weights", code)


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional numerical dependency")
class ReferenceExecutionTests(unittest.TestCase):
    def test_compile_from_executable_code(self):
        from llm_architecture_diagrams.reference.compile import generate
        current = generate()
        reviewed, _ = load()
        self.assertEqual(current["scenario"], reviewed["scenario"])
        for new, old in zip(current["variants"], reviewed["variants"]):
            self.assertEqual(new["graph"], old["graph"])
            self.assertEqual(new["state_bytes_per_token"], old["state_bytes_per_token"])

    def test_shared_fx_compiler_handles_independent_mechanism(self):
        import torch
        from torch import nn
        from llm_architecture_diagrams.reference.fx_ir import compile_fx

        class SwiGLUFixture(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate = nn.Linear(8, 16, device="meta")
                self.up = nn.Linear(8, 16, device="meta")
                self.down = nn.Linear(16, 8, device="meta")

            def forward(self, x):
                return self.down(torch.nn.functional.silu(self.gate(x)) * self.up(x))

        graph, _ = compile_fx(SwiGLUFixture(), [torch.empty(2, 3, 8, device="meta")])
        pairs = {(edge["from"], edge["to"]) for edge in graph["edges"]}
        self.assertIn(("gate", "silu"), pairs)
        self.assertIn(("up", "mul"), pairs)
        self.assertIn(("silu", "mul"), pairs)
        self.assertIn(("mul", "down"), pairs)
        self.assertEqual(graph["nodes"][-1]["sub"], "[2, 3, 8]")

    def test_pinned_source_parity(self):
        from llm_architecture_diagrams.reference.validation import run
        actual = run()
        _, reviewed = load()
        self.assertEqual(actual["bindings"], reviewed["bindings"])
        self.assertEqual([(c["model"], c["case"]) for c in actual["cases"]],
                         [(c["model"], c["case"]) for c in reviewed["cases"]])
        self.assertTrue(all(c["passed"] for c in actual["cases"]))


    def test_dense_graphs_from_actual_configurations(self):
        from llm_architecture_diagrams.reference.decoder_compile import generate
        actual, (reviewed, _) = generate(), load_decoder()
        self.assertEqual(actual["scenario"], reviewed["scenario"])
        for current, expected in zip(actual["models"], reviewed["models"]):
            self.assertEqual(current["model"], expected["model"])
            self.assertEqual(current["parameter_layers"], expected["parameter_layers"])
            self.assertEqual(current["dimensions"], expected["dimensions"])
            for kind, view in current["views"].items():
                self.assertEqual(view["graph"], expected["views"][kind]["graph"])
                self.assertEqual(view["display_graph"], expected["views"][kind]["display_graph"])

    def test_dense_reference_source_parity(self):
        from llm_architecture_diagrams.reference.decoder_validation import run
        actual = run()
        _, reviewed = load_decoder()
        self.assertEqual(actual["bindings"], reviewed["bindings"])
        self.assertEqual([(c["model"], c["case"]) for c in actual["cases"]],
                         [(c["model"], c["case"]) for c in reviewed["cases"]])
        self.assertTrue(all(c["passed"] for c in actual["cases"]))


    def test_sparse_graphs_from_executable_references(self):
        from llm_architecture_diagrams.reference.sparse_compile import generate
        from llm_architecture_diagrams.reference.sparse_publication import load_sparse
        actual, (expected, _) = generate(), load_sparse()
        self.assertEqual(actual["moe_bindings"], expected["moe_bindings"])
        for field in ("moe_variants", "mla_models"):
            for new, old in zip(actual[field], expected[field]):
                for kind, view in new["views"].items():
                    self.assertEqual(view["graph"], old["views"][kind]["graph"])
                    self.assertEqual(view["display_graph"], old["views"][kind]["display_graph"])

    def test_sparse_reference_source_parity(self):
        from llm_architecture_diagrams.reference.sparse_validation import run
        from llm_architecture_diagrams.reference.sparse_publication import load_sparse
        actual = run()
        _, reviewed = load_sparse()
        self.assertEqual(actual["bindings"], reviewed["bindings"])
        self.assertEqual([(c["model"], c["mechanism"], c["case"]) for c in actual["cases"]],
                         [(c["model"], c["mechanism"], c["case"]) for c in reviewed["cases"]])
        self.assertTrue(all(c["passed"] for c in actual["cases"]))
