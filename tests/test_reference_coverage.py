import json
import importlib.util
import unittest

from llm_architecture_diagrams.paths import ROOT
from llm_architecture_diagrams.reference.coverage import generate


class ReferenceCoverageTests(unittest.TestCase):
    def test_frozen_coverage_matches_real_catalog(self):
        actual = generate()
        frozen = json.loads((ROOT / "data/reference/coverage.json").read_text())
        self.assertEqual(actual, frozen)
        s = actual["summary"]
        self.assertEqual(s["models"], s["legacy_full_atlas"] + s["legacy_overviews"])
        self.assertEqual(s["models"], s["reference_not_migrated_models"] + s["reference_models_with_binding"])
        self.assertEqual(s["reference_models_with_binding"], s["reference_full_models"] + s["reference_component_only_models"])
        self.assertTrue(all(row["bindings"] for row in actual["models"] if row["reference_status"] != "not_migrated"))
        from llm_architecture_diagrams.reference.models import registered_models
        self.assertEqual(set(registered_models()), {row["model"] for row in actual["models"] if row["reference_status"] == "full_reference"})

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional numerical dependency")
    def test_all_registered_models_construct_from_real_config(self):
        import gc
        from llm_architecture_diagrams.reference.models import registered_models, build_model
        for name, binding in registered_models().items():
            with self.subTest(name=name):
                model = build_model(name)
                config = binding.config()
                self.assertTrue(all(p.device.type == "meta" for p in model.parameters()))
                self.assertGreater(sum(p.numel() for p in model.parameters()), 0)
                self.assertEqual(tuple(model.lm_head.weight.shape),
                                 (config["vocab_size"], config["hidden_size"]))
                del model
                gc.collect()


if __name__ == "__main__":
    unittest.main()
