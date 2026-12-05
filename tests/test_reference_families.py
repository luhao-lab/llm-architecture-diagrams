import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional numerical dependency")
class ReferenceFamilyTests(unittest.TestCase):
    def test_source_method_parity(self):
        from llm_architecture_diagrams.reference.family_validation import run
        cases = run()
        self.assertEqual(len(cases), 30)
        self.assertTrue(all(r["passed"] for r in cases))

    def test_real_config_meta_and_state_contract(self):
        import torch
        from llm_architecture_diagrams.reference import model_families, validation, family_report
        for name in model_families.MODEL_IDS:
            with self.subTest(name=name):
                record, raw, _ = validation.read_model(name)
                config = model_families.normalized_config(raw)
                model = model_families.build_full_attention_model(config, device="meta")
                plan = model_families.execution_plan(config)
                self.assertEqual(len(model.stack.layers), plan.parameter_layers)
                self.assertEqual(len(model.stack.layers), plan.execution_layers)
                self.assertEqual(plan.state_nbytes({"B": 1, "S": 17}),
                                 2 * 2 * 17 * config["head_dim"] * config["num_key_value_heads"] * config["num_hidden_layers"])
                self.assertEqual(model.lm_head.weight.shape, (config["vocab_size"], config["hidden_size"]))
                self.assertEqual(model.embedding.weight is model.lm_head.weight, config["tie_word_embeddings"])
                self.assertTrue(all(p.device.type == "meta" for p in model.parameters()))
                real_meta = family_report.real_shape(name)
                self.assertEqual(real_meta["logits_shape"], [1, 2, config["vocab_size"]])
                self.assertEqual(real_meta["cache_shape_per_tensor"], [1, config["num_key_value_heads"], 5, config["head_dim"]])

    def test_registered_builders_are_explicit(self):
        from llm_architecture_diagrams.reference import models
        model = models.build_model("minicpm5_2b")
        self.assertEqual(model.lm_head.weight.shape, (130560, 2048))
        self.assertEqual(model.lm_head.weight.device.type, "meta")
        with self.assertRaisesRegex(ValueError, "No full executable reference"):
            models.build_model("minimax_m4")


if __name__ == "__main__":
    unittest.main()
