from copy import deepcopy
import unittest

from llm_architecture_diagrams.paths import ROOT
from llm_architecture_diagrams.reference.composition.dense_review import verify_dense_overview
from llm_architecture_diagrams.reference.composition.publication import load
from llm_architecture_diagrams.registry.catalog import load_model_spec, read_json
from llm_architecture_diagrams.rendering.figure import render_figure


class DenseOverviewContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load()
        cls.model = "qwen3_8b"
        cls.spec, cls.audit = cls.overview(cls.model)

    @staticmethod
    def overview(model):
        spec = load_model_spec(read_json(ROOT / "data" / "models" / model / "model.json"))
        audit = {}
        render_figure(spec, audit=audit)
        return spec, audit

    def programs(self, phase="prefill"):
        record = self.catalog["models"][self.model]
        programs = deepcopy(self.catalog["programs"])
        root = programs[record["phases"][phase]]
        stack = programs[next(op["child"] for op in root["operations"] if op["id"] == "stack")]
        layer = stack["operations"][7]
        block = programs[layer["child"]]
        gqa = programs[next(op["child"] for op in block["operations"] if op["id"] == "attention")]
        return record, programs, layer, block, gqa

    def test_both_reviewed_models_and_scenarios(self):
        for model, record in self.catalog["models"].items():
            with self.subTest(model=model):
                spec, audit = self.overview(model)
                verify_dense_overview(spec, record, self.catalog["programs"], audit)

    def test_wrong_residual_producer_is_rejected(self):
        record, programs, _, block, _ = self.programs()
        next(op for op in block["operations"] if op["id"] == "ffn_norm")["inputs"]['["x"]'] = '["x"]'
        with self.assertRaisesRegex(ValueError, "ffn_norm"):
            verify_dense_overview(self.spec, record, programs, self.audit)

    def test_same_shape_kv_inputs_cannot_swap(self):
        record, programs, _, _, gqa = self.programs("decode")
        inputs = next(op for op in gqa["operations"] if op["id"] == "core")["inputs"]
        inputs['["k"]'], inputs['["v"]'] = inputs['["v"]'], inputs['["k"]']
        with self.assertRaisesRegex(ValueError, "decode/.*/attention/core"):
            verify_dense_overview(self.spec, record, programs, self.audit)

    def test_decoder_occurrences_cannot_borrow_previous_cache(self):
        record, programs, layer, _, _ = self.programs()
        layer["inputs"]['["past_key"]'] = '["caches",6,0]'
        with self.assertRaisesRegex(ValueError, "stack_layers_7"):
            verify_dense_overview(self.spec, record, programs, self.audit)

    def test_decoder_occurrences_cannot_share_weights(self):
        record, programs, _, _, _ = self.programs()
        root = programs[record["phases"]["prefill"]]
        root["invocation"]["parameter_aliases"].append([
            "stack.layers.6.attention.q_proj.weight",
            "stack.layers.7.attention.q_proj.weight",
        ])
        with self.assertRaisesRegex(ValueError, "parameter aliases across decoder layers"):
            verify_dense_overview(self.spec, record, programs, self.audit)

    def test_lost_parallel_edge_is_rejected(self):
        audit = deepcopy(self.audit)
        index = next(i for i, e in enumerate(audit["edges"])
                     if e["from"] == "qk" and e["to"] == "attn")
        del audit["edges"][index]
        with self.assertRaisesRegex(ValueError, "edge multiplicity"):
            verify_dense_overview(self.spec, self.catalog["models"][self.model], self.catalog["programs"], audit)

    def test_reviewed_gqa_count_matches_layer_count(self):
        spec = deepcopy(self.spec)
        next(module for module in spec["modules"] if module["id"] == "gqa")["count"] = "35 layers"
        with self.assertRaisesRegex(ValueError, "GQA repetition"):
            verify_dense_overview(spec, self.catalog["models"][self.model], self.catalog["programs"], self.audit)
