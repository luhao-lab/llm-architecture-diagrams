"""V4/V4.1 local unquantized inference MoE parity with pinned source methods."""
import copy
import importlib.util
import json
from types import SimpleNamespace as NS
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional numerical dependency")
class DeepSeekRoutingSourceParity(unittest.TestCase):
    def _scenario(self, model, hash_layer, dtype, *, score_function="sqrtsoftplus", topk=2):
        import torch
        from torch.nn import functional as F
        from llm_architecture_diagrams.benchmarks.blind import source_functions
        from llm_architecture_diagrams.reference.validation import read_model
        from llm_architecture_diagrams.reference.deepseek_routing import build_deepseek_routed_ffn

        record, raw_config, source_path = read_model(model)
        cfg = raw_config.get("text_config", raw_config)
        v4 = cfg["model_type"] == "deepseek_v4"
        cfg = dict(cfg, hidden_size=12, n_routed_experts=8, num_experts_per_tok=topk,
                   moe_intermediate_size=9, vocab_size=16, swiglu_limit=1.25,
                   scoring_func=score_function, gate_temp=1.2)
        source = source_functions(source_path.name, set(), {("Gate", "forward"): "gate",
                                  ("Expert", "forward"): "expert", ("MoE", "forward"): "moe"},
                                  sha256=record["source_sha256"])
        # F.linear is the source wrapper's unquantized branch; world_size=1
        # explicitly removes tensor-parallel collective arithmetic.
        source.update(linear=F.linear, world_size=1)
        torch.manual_seed(1345)
        layer = 0 if hash_layer else cfg.get("num_hash_layers", 0)
        ref = build_deepseek_routed_ffn(cfg, layer, dtype=dtype)
        router = ref.router
        if hash_layer:
            table = torch.arange(16)[:, None] + torch.arange(topk)[None, :]
            router.token_to_experts.copy_(table % 8)
        else:
            router.correction_bias.data.copy_(torch.linspace(-0.2, 0.3, 8))
        src = copy.deepcopy(ref)

        def rd(m, x, token_ids):
            r = m.router
            view = NS(weight=r.projection.weight, bias=r.correction_bias, hash=hash_layer,
                      tid2eid=r.token_to_experts.long() if hash_layer else None,
                      score_func=r.score_function, topk=r.top_k, route_scale=r.scale,
                      gate_temp=r.temperature, norm_topk_prob=cfg.get("norm_topk_prob", True),
                      bias_vl=None)
            return source["gate"](view, x, token_ids if v4 else None)

        def upstream(m, x, ids):
            def make_expert(e):
                # Source inference experts refer to w1, w3 and w2 callables.
                view = NS(w1=e.gate_proj, w3=e.up_proj, w2=e.down_proj, swiglu_limit=e.limit)
                return lambda y, weights=None: source["expert"](view, y, weights)
            bank = [make_expert(e) for e in m.experts.experts]
            view = NS(dim=12, gate=lambda y, t: rd(m, y, t), experts=bank,
                      n_routed_experts=8, experts_start_idx=0, experts_end_idx=8,
                      shared_experts=make_expert(m.shared))
            return source["moe"](view, x, ids if v4 else None)

        x = (torch.randn(2, 4, 12, dtype=dtype) * 3).requires_grad_()
        z = x.detach().clone().requires_grad_()
        ids = torch.arange(8).view(2, 4)
        ix = ids.flatten()
        _, weights, indices = (ref.router(x.reshape(-1, 12), ix) if hash_layer
                               else ref.router(x.reshape(-1, 12)))
        expected_w, expected_ids = rd(src, z.reshape(-1, 12), ix)
        torch.testing.assert_close(indices, expected_ids)
        torch.testing.assert_close(weights, expected_w, rtol=2e-5, atol=2e-5)
        output, expected = ref(x, ids if hash_layer else None), upstream(src, z, ids)
        tol = 0.01 if dtype == torch.bfloat16 else 3e-5
        torch.testing.assert_close(output, expected, rtol=tol, atol=tol)
        if dtype == torch.float32:
            output.square().mean().backward()
            expected.square().mean().backward()
            torch.testing.assert_close(x.grad, z.grad, rtol=3e-5, atol=3e-5)
            for (name, a), (name_b, b) in zip(ref.named_parameters(), src.named_parameters()):
                self.assertEqual(name, name_b)
                ag = a.grad if a.grad is not None else torch.zeros_like(a)
                bg = b.grad if b.grad is not None else torch.zeros_like(b)
                torch.testing.assert_close(ag, bg, rtol=3e-5, atol=3e-5, msg=name)

    def test_text_moe_hash_and_score_modes(self):
        import torch
        for model, hash_layer in (("deepseek_v4_flash", True), ("deepseek_v4_pro", False),
                                  ("deepseek_v4_1_flash", False)):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(model=model, hash_layer=hash_layer, dtype=dtype):
                    self._scenario(model, hash_layer, dtype)

    def test_router_normalization_differences(self):
        import torch
        # V4 normalizes non-softmax, V4.1 uses config and skips TopK=1 normalization.
        for model, score_function, topk in (("deepseek_v4_flash", "sigmoid", 1),
                                            ("deepseek_v4_flash", "softmax", 2),
                                            ("deepseek_v4_1_flash", "sigmoid", 1),
                                            ("deepseek_v4_1_flash", "softmax", 2)):
            with self.subTest(model=model, score=score_function, topk=topk):
                self._scenario(model, False, torch.float32, score_function=score_function, topk=topk)

    def test_real_config_meta_weight_shapes(self):
        from llm_architecture_diagrams.paths import ROOT
        from llm_architecture_diagrams.reference.deepseek_routing import build_deepseek_routed_ffn, DeepSeekHashRouter
        for model in ("deepseek_v4_flash", "deepseek_v4_pro", "deepseek_v4_1_flash"):
            with self.subTest(model=model):
                config = json.loads((ROOT / "data/models" / model / "config.json").read_text())
                config = config.get("text_config", config)
                ref = build_deepseek_routed_ffn(config, 0, device="meta")
                self.assertTrue(all(p.is_meta for p in ref.parameters()))
                self.assertEqual(len(ref.experts.experts), config["n_routed_experts"])
                self.assertEqual(isinstance(ref.router, DeepSeekHashRouter), config["model_type"] == "deepseek_v4")
                if isinstance(ref.router, DeepSeekHashRouter):
                    self.assertTrue(ref.router.token_to_experts.is_meta)
                    self.assertEqual(tuple(ref.router.token_to_experts.shape),
                                     (config["vocab_size"], config["num_experts_per_tok"]))


if __name__ == "__main__":
    unittest.main()
