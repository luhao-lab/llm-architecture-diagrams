"""Source parity, state lifecycle, reproducible recurrent mechanism bindings."""
import importlib.util
import json
import unittest


from llm_architecture_diagrams.paths import ROOT


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional numerical dependency")
class RecurrentReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        import torch
        torch.set_num_threads(cls.previous_threads)

    def test_original_recurrent_mixer_forward_and_state(self):
        from llm_architecture_diagrams.reference.recurrent_validation import run
        reviewed = json.loads((ROOT / "data/reference/recurrent_validation.json").read_text())
        actual = run()
        identity = lambda case: (case["model"], case["case"], case["dtype"], case["source_sha256"], case["checks"])
        self.assertEqual([identity(c) for c in actual["cases"]], [identity(c) for c in reviewed["cases"]])
        self.assertTrue(all(c["passed"] for c in actual["cases"]))

    def test_real_geometry_meta_shape_and_state_bytes(self):
        from llm_architecture_diagrams.reference.recurrent_metadata import make_catalog, REPORT, META
        report = json.loads((ROOT / REPORT).read_text())
        reviewed = json.loads((ROOT / META).read_text())
        self.assertEqual(make_catalog(report), reviewed)
        for variant in reviewed["variants"]:
            for spec in variant["parameters"].get("model_specs", {}).values():
                total = spec["state_bytes_per_layer_batch1_bf16_conv_fp32_recurrence"]
                self.assertEqual(total, sum(s["bytes"] for s in spec["state_per_layer"]))
                self.assertEqual(total * spec["recurrent_layers"], spec["state_bytes_all_layers_batch1_bf16_conv_fp32_recurrence"])
                self.assertGreater(spec["recurrent_layers"], 0)

    def test_convolution_empty_and_kernel_one_state(self):
        import torch
        from llm_architecture_diagrams.reference.recurrent import CausalDepthwiseConv1d
        from torch.nn import functional as F
        for kernel in (1, 4):
            for width in (kernel - 1, kernel):
                torch.manual_seed(17)
                conv = CausalDepthwiseConv1d(3, kernel, activation=None, bias=True, state_width=width)
                x = torch.randn(2, 5, 3)
                out, state = conv(x)
                expected = F.conv1d(x.transpose(1, 2), conv.weight, conv.bias,
                                    padding=kernel-1, groups=3)[..., :5].transpose(1, 2)
                torch.testing.assert_close(out, expected)
                self.assertEqual(state.shape, (2, 3, width))
                empty, next_state = conv(x[:, :0], state)
                self.assertEqual(empty.shape, (2, 0, 3))
                torch.testing.assert_close(next_state, state)
                before = state.clone()
                conv(x[:, :1], state)
                torch.testing.assert_close(before, state)

    def test_gradients_cross_chunk_and_cache_not_mutated(self):
        import copy
        import torch
        from llm_architecture_diagrams.reference.recurrent import GatedDeltaNet
        torch.manual_seed(3)
        model = GatedDeltaNet(6, 1, 2, 3, 4, 3, 1e-6)
        chunked = copy.deepcopy(model)
        x = torch.randn(2, 6, 6, requires_grad=True)
        x2 = x.detach().clone().requires_grad_()
        full, conv, state = model(x)
        y1, c1, s1 = chunked(x2[:, :2])
        c1_copy, s1_copy = c1.clone(), s1.clone()
        y2, c2, s2 = chunked(x2[:, 2:], c1, s1)
        torch.testing.assert_close(c1, c1_copy)
        torch.testing.assert_close(s1, s1_copy)
        torch.testing.assert_close(conv, c2)
        torch.testing.assert_close(state, s2)
        torch.testing.assert_close(full, torch.cat((y1, y2), dim=1))
        full.square().mean().backward()
        torch.cat((y1, y2), dim=1).square().mean().backward()
        torch.testing.assert_close(x.grad, x2.grad)
        for p, q in zip(model.parameters(), chunked.parameters()):
            torch.testing.assert_close(p.grad, q.grad)


if __name__ == "__main__":
    unittest.main()
