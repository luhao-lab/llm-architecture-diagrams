"""Full-depth reduced original-source parity and real-config state bindings."""
import importlib.util
import json
import unittest

from llm_architecture_diagrams.paths import ROOT


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional numerical dependency")
class NemotronModelTests(unittest.TestCase):
    def test_pinned_full_depth_source_forward_gradient_state(self):
        import torch
        from llm_architecture_diagrams.reference.nemotron_validation import run
        prior = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            report = run()
        finally:
            torch.set_num_threads(prior)
        expected = json.loads((ROOT / "data/reference/nemotron_model_validation.json").read_text())
        self.assertEqual(len(report["cases"]), 5)
        self.assertEqual([(r["model"], r["dtype"], r["layers"], r["checks"], r["source_sha256"]) for r in report["cases"]],
                         [(r["model"], r["dtype"], r["layers"], r["checks"], r["source_sha256"]) for r in expected["cases"]])
        for case in report["cases"]:
            self.assertTrue(case["passed"])
            self.assertLess(case["max_abs_error"], .025 if case["dtype"] == "bfloat16" else 7e-5)

    def test_real_config_registry_meta_parameters_and_state(self):
        import gc
        from collections import Counter
        from llm_architecture_diagrams.reference.models import build_model
        from llm_architecture_diagrams.reference.nemotron_validation import source_layer_types
        from llm_architecture_diagrams.reference.validation import read_model
        metadata = json.loads((ROOT / "data/reference/nemotron_model_extended.json").read_text())["variants"]
        for variant in metadata:
            model_id = variant["models"][0]
            with self.subTest(model=model_id):
                _, raw, _ = read_model(model_id)
                cfg = raw.get("llm_config", raw)
                kinds = source_layer_types(raw)
                counts = Counter(kinds)
                model = build_model(model_id)
                self.assertEqual([layer.kind for layer in model.stack.layers], kinds)
                self.assertTrue(all(p.is_meta for p in model.parameters()))
                params = variant["parameters"]
                self.assertEqual(sum(p.numel() for p in model.parameters()), params["unique_parameters"])
                self.assertEqual(model.lm_head.weight.shape, (cfg["vocab_size"], cfg["hidden_size"]))
                plan = model.execution_plan_for(dtype="bfloat16")
                self.assertEqual(plan.parameter_layers, len(kinds))
                self.assertEqual(plan.execution_layers, len(kinds))
                fixed = counts["linear_attention"] * (2 * cfg["conv_kernel"] * (cfg["mamba_num_heads"] * cfg["mamba_head_dim"] + 2 * cfg["n_groups"] * cfg["ssm_state_size"])
                         + 4 * cfg["mamba_num_heads"] * cfg["mamba_head_dim"] * cfg["ssm_state_size"])
                per_token = counts["full_attention"] * 4 * cfg["num_key_value_heads"] * cfg["head_dim"]
                self.assertEqual(plan.state_nbytes({"B": 1, "S": 0}), fixed)
                self.assertEqual(plan.state_nbytes({"B": 2, "S": 17}), 2 * (fixed + 17 * per_token))
                self.assertEqual(model.execution_plan_for(phase="train").state_nbytes({}), 0)
                del model
                gc.collect()

    def test_reduced_state_contract(self):
        import torch
        from llm_architecture_diagrams.reference.nemotron_model import build_nemotron_model
        from llm_architecture_diagrams.reference.nemotron_validation import reduced_config
        from llm_architecture_diagrams.reference.validation import read_model
        _, raw, _ = read_model("nemotron_3_5_lightning")
        model = build_nemotron_model(reduced_config(raw, shorten=True), dtype=torch.bfloat16).eval()
        ids = torch.randint(model.config["vocab_size"], (2, 4))
        with torch.no_grad():
            logits, state = model.forward_tokens(ids)
            self.assertEqual(logits.shape, (2, 4, model.config["vocab_size"]))
            self.assertEqual(logits.dtype, torch.float32)
            self.assertEqual(model.execution_plan.state_nbytes({"B": 2, "S": 4}),
                             sum(t.numel() * t.element_size() for pair in state for t in pair))
            out, next_state = model.forward_tokens(ids[:, :1], state)
            self.assertEqual(out.shape, (2, 1, model.config["vocab_size"]))
            self.assertEqual(model.execution_plan.state_nbytes({"B": 2, "S": 5}),
                             sum(t.numel() * t.element_size() for pair in next_state for t in pair))
            with self.assertRaisesRegex(ValueError, "schedule"):
                model.forward_tokens(ids[:, :1], state[:-1])
            with self.assertRaisesRegex(ValueError, "complete pair"):
                model.forward_tokens(ids[:, :1], ((state[0][0], None), *state[1:]))
