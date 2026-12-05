"""Full heterogeneous Qwen text model source-forward and shape contracts."""
import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional numerical dependency")
class HybridTests(unittest.TestCase):
    def test_pinned_text_model_forward_gradient_and_state(self):
        import torch
        from llm_architecture_diagrams.reference.hybrid_model import HYBRID_MODELS
        from llm_architecture_diagrams.reference.hybrid_validation import check_hybrid
        for name in HYBRID_MODELS:
            with self.subTest(model=name):
                self.assertLess(check_hybrid(name), 1e-4)
                self.assertLess(check_hybrid(name, torch.bfloat16), .03)

    def test_hybrid_execution_plan_and_cache(self):
        import torch
        from llm_architecture_diagrams.reference.hybrid_model import build_hybrid_decoder
        from llm_architecture_diagrams.reference.hybrid_validation import reduced_config
        from llm_architecture_diagrams.reference.validation import read_model
        _, raw, _ = read_model("qwen3_6_35b")
        model = build_hybrid_decoder(reduced_config(raw), dtype=torch.bfloat16)
        plan = model.execution_plan
        self.assertEqual(plan.parameter_layers, 4)
        self.assertEqual(plan.execution_layers, 4)
        self.assertEqual(plan.state_nbytes({"B": 2, "S": 3}),
                         3 * (2 * (2 * 2 * 3 + 4 * 4) * 4 * 2 + 2 * 4 * 3 * 4 * 4)
                         + 2 * 2 * 3 * 16 * 2 * 2)
        x = torch.randint(40, (2, 3))
        _, state = model.forward_tokens(x)
        self.assertEqual(plan.state_nbytes({"B": 2, "S": 3}),
                         sum(t.numel() * t.element_size() for pair in state for t in pair))
        with self.assertRaises(ValueError):
            model.forward_tokens(x, state[:-1])
        with self.assertRaises(ValueError):
            model.forward_tokens(x, ((state[0][0], state[0][1].bfloat16()), *state[1:]))

    def test_real_dimension_meta_representative_mixer_and_ffn_shapes(self):
        """Meta with actual widths/heads/expert count, representative layer types.

        Dynamic expert dispatch is tested in reduced CPU, not on Meta.
        """
        import torch
        from llm_architecture_diagrams.reference.hybrid_model import HYBRID_MODELS, build_hybrid_decoder
        from llm_architecture_diagrams.reference.model_zoo import SOURCE_MODELS, build_source_decoder
        from llm_architecture_diagrams.reference.validation import read_model
        from llm_architecture_diagrams.reference.moe import SparseMoE
        from llm_architecture_diagrams.reference.primitives import causal_mask
        expected_counts = {"qwen3_5_397b": (60, 45, 15), "qwen3_6_35b": (40, 30, 10),
                           "qwen3_8_27b": (64, 48, 16)}
        for name in (*SOURCE_MODELS, *HYBRID_MODELS):
            with self.subTest(model=name):
                _, config, _ = read_model(name)
                raw = config.get("text_config", config)
                c = dict(raw)
                if name in HYBRID_MODELS:
                    self.assertEqual((len(raw["layer_types"]), raw["layer_types"].count("linear_attention"),
                                      raw["layer_types"].count("full_attention")), expected_counts[name])
                    c.update(num_hidden_layers=2, layer_types=["linear_attention", "full_attention"])
                    model = build_hybrid_decoder(c, device="meta", dtype=torch.bfloat16).eval()
                    layouts = model.layouts
                else:
                    if c["model_type"] == "qwen3_moe":
                        c["num_hidden_layers"] = 1
                    else:
                        c.update(num_hidden_layers=2, first_k_dense_replace=1)
                    model = build_source_decoder(c, device="meta", dtype=torch.bfloat16).eval()
                    layouts = model.state_owners
                ids = torch.empty(1, 2, dtype=torch.long, device="meta")
                pos = torch.empty(1, 2, dtype=torch.long, device="meta")
                x = model.embedding(ids)
                hidden = c["hidden_size"]
                self.assertEqual(tuple(x.shape), (1, 2, hidden))
                cos, sin = model.rope(x, pos)
                mask = causal_mask(ids, 0, x.dtype)
                for layer, layout in zip(model.stack.layers, layouts):
                    out, _, a, b = layer.attention(layer.attention_norm(x), cos, sin, mask)
                    self.assertEqual(tuple(out.shape), (1, 2, hidden))
                    self.assertEqual((tuple(a.shape), tuple(b.shape)), layout.shapes(1, 2))
                    if isinstance(layer.ffn, SparseMoE):
                        logits, weights, indices = layer.ffn.router(x.reshape(-1, hidden))
                        top_k = c["num_experts_per_tok"]
                        self.assertEqual(tuple(weights.shape), (2, top_k))
                        self.assertEqual(tuple(indices.shape), (2, top_k))
                        self.assertEqual(tuple(layer.ffn.experts.experts[0](x).shape), tuple(x.shape))
                        if layer.ffn.shared is not None:
                            self.assertEqual(tuple(layer.ffn.shared(x).shape), tuple(x.shape))
                    else:
                        self.assertEqual(tuple(layer.ffn(x).shape), tuple(x.shape))
                logits = model.lm_head(model.final_norm(x))
                self.assertEqual(tuple(logits.shape), (1, 2, c["vocab_size"]))
