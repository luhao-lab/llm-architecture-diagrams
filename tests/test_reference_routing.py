"""Compare new FFNs and routing compositions with pinned upstream eager forwards.

Weights are synthetic and mapped into the source's packed layout. Optional
kernel decorators are stripped by source_functions; no candidate math serves as
the oracle. These are reduced CPU checks, not checkpoint or performance runs.
"""
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional numerical dependency")
class RoutingSourceParity(unittest.TestCase):
    def setUp(self):
        import torch
        torch.manual_seed(20261205)

    def _source(self, model, methods):
        from llm_architecture_diagrams.reference.validation import read_model
        from llm_architecture_diagrams.benchmarks.blind import source_functions
        record, _, source = read_model(model)
        return source_functions(source.name, set(), methods, sha256=record["source_sha256"])

    def _close(self, a, b):
        import torch
        # BF16 tolerances cover different GEMM packing/rounding and no real kernels.
        tol = (0.008, 0.008) if a.dtype == torch.bfloat16 else (3e-5, 3e-5)
        torch.testing.assert_close(a, b, atol=tol[0], rtol=tol[1])

    def _parity(self, ref, oracle, dtype, *, scale=1.0, routes=None):
        import torch
        src = copy.deepcopy(ref)
        x = (torch.randn(2, 4, 12, dtype=dtype) * scale).requires_grad_()
        z = x.detach().clone().requires_grad_()
        if routes:
            expected_route = routes(src, z.reshape(-1, 12))
            actual_route = ref.router(x.reshape(-1, 12))
            for a, b in zip(actual_route, expected_route):
                self._close(a, b)
        actual, expected = ref(x), oracle(src, z)
        self._close(actual, expected)
        if dtype == torch.float32:
            actual.square().mean().backward()
            expected.square().mean().backward()
            self._close(x.grad, z.grad)
            for (name, a), (source_name, b) in zip(ref.named_parameters(), src.named_parameters()):
                self.assertEqual(name, source_name)
                ag = a.grad if a.grad is not None else torch.zeros_like(a)
                bg = b.grad if b.grad is not None else torch.zeros_like(b)
                self._close(ag, bg)

    def test_gemma_geglu_forward_and_gradients(self):
        import torch
        from torch.nn import functional as F
        from llm_architecture_diagrams.reference.ffn import GeGLU
        bindings = {"gemma2_9b_it": "Gemma2MLP", "gemma3_4b": "Gemma3MLP",
                    "gemma4_26b_a4b": "Gemma4TextMLP", "gemma4_12b": "Gemma4UnifiedTextMLP"}
        for model, owner in bindings.items():
            source = self._source(model, {(owner, "forward"): "mlp"})
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(model=model, dtype=dtype):
                    def expected(m, x):
                        return source["mlp"](NS(gate_proj=m.gate_proj, up_proj=m.up_proj,
                                                down_proj=m.down_proj,
                                                act_fn=lambda y: F.gelu(y, approximate="tanh")), x)
                    self._parity(GeGLU(12, 17, dtype=dtype), expected, dtype)

    def test_relu2_dense_and_shared_mlp_parity(self):
        import torch
        from torch.nn import functional as F
        from llm_architecture_diagrams.reference.ffn import ReLU2FFN
        for model, owner in (("amazon_ergo", "ErgoMLP"), ("nemotron_3_nano", "NemotronHMLP")):
            source = self._source(model, {(owner, "forward"): "mlp"})
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(model=model, dtype=dtype):
                    def expected(m, x):
                        return source["mlp"](NS(up_proj=m.up_proj, down_proj=m.down_proj,
                                                act_fn=lambda y: F.relu(y).square()), x)
                    self._parity(ReLU2FFN(12, 17, dtype=dtype), expected, dtype)

    def _source_moe_case(self, model, dtype, *, kind):
        import torch
        from torch.nn import functional as F
        from llm_architecture_diagrams.reference.routing import build_routed_ffn

        base = dict(hidden_size=12, intermediate_size=9, moe_intermediate_size=9,
                    num_experts_per_tok=2, num_local_experts=8, n_routed_experts=8,
                    num_experts=8, hidden_act="silu", n_group=2, topk_group=1,
                    n_shared_experts=1, norm_topk_prob=True, routed_scaling_factor=2.5)
        if kind == "gpt_oss":
            prefix, block_name = "GptOss", "MLP"
            cfg = dict(base, model_type=kind, swiglu_limit=1.0, swiglu_alpha=1.702)
        elif kind == "nemotron_h":
            prefix, block_name = "NemotronH", "MoE"
            cfg = dict(base, model_type=kind, mlp_hidden_act="relu2", mlp_bias=True,
                       moe_latent_size=5 if model != "nemotron_3_nano" else None,
                       moe_shared_expert_intermediate_size=13)
        elif kind == "hy_v4":
            prefix, block_name = "HYV4VL", "MoE"
            cfg = dict(base, model_type=kind, swiglu_limit=1.0)
        elif kind == "qwen3_5_moe_text":
            prefix, block_name = "Qwen3_5Moe", "SparseMoeBlock"
            cfg = dict(base, model_type=kind, shared_expert_intermediate_size=11)
        elif kind == "qwen4_moe_text":
            prefix, block_name = "Qwen4MoeText", "SparseMoeBlock"
            cfg = dict(base, model_type=kind, shared_expert_intermediate_size=11)
        elif kind == "mixtral":
            prefix, block_name = "Mixtral", "SparseMoeBlock"
            cfg = dict(base, model_type=kind)
        else:
            prefix, block_name = "MiniMaxM2", "SparseMoeBlock"
            cfg = dict(base, model_type=kind)
        router_name = prefix + ("TopkRouter" if kind in ("hy_v4", "nemotron_h") else "TopKRouter")
        methods = {(prefix+block_name, "forward"): "moe", (router_name, "forward"): "router",
                   (prefix+"Experts", "forward"): "experts", (prefix+"Experts", "_apply_gate"): "apply_gate",
                   (prefix+"MLP", "forward"): "shared"}
        # GPT-OSS source's GptOssMLP is the MoE block, not a shared MLP.
        if kind == "gpt_oss":
            methods[(prefix+"MLP", "forward")] = "moe"
        source = self._source(model, methods)
        for required in ("router", "experts", "moe"):
            self.assertIn(required, source, f"Missing upstream method {required} for {model}")
        ref = build_routed_ffn(cfg, dtype=dtype).eval()
        router = ref.router
        if hasattr(router, "correction_bias"):
            router.correction_bias.copy_(torch.linspace(-.4, .4, 8))

        def routes(m, x):
            r = m.router
            view = NS(hidden_dim=12, weight=r.projection.weight, bias=r.projection.bias,
                      top_k=r.top_k, num_experts=8, norm_topk_prob=getattr(r, "normalize", True),
                      num_group=getattr(r, "groups", None), topk_group=getattr(r, "selected_groups", None),
                      e_score_correction_bias=getattr(r, "correction_bias", None),
                      routed_scaling_factor=getattr(r, "scaling", None))
            if kind == "minimax_m2":
                return source["router"](view, x, r.correction_bias)
            return source["router"](view, x)

        def oracle(m, x):
            e = m.experts.experts
            bank = NS(num_experts=len(e), act_fn=F.silu)
            if kind == "nemotron_h":
                bank.up_proj = torch.stack([a.up_proj.weight for a in e])
                bank.down_proj = torch.stack([a.down_proj.weight for a in e])
                bank.act_fn = lambda y: F.relu(y).square()
            elif kind == "gpt_oss":
                # The original packs output gate/up in interleaved order and uses
                # transposed matrix storage. Never call candidate activation.
                bank.gate_up_proj = torch.stack([torch.stack((a.gate_proj.weight.T, a.up_proj.weight.T),
                                                            dim=-1).flatten(-2) for a in e])
                bank.gate_up_proj_bias = torch.stack([torch.stack((a.gate_proj.bias, a.up_proj.bias),
                                                                 dim=-1).flatten() for a in e])
                bank.down_proj = torch.stack([a.down_proj.weight.T for a in e])
                bank.down_proj_bias = torch.stack([a.down_proj.bias for a in e])
                bank.alpha, bank.limit = e[0].alpha, e[0].limit
                bank._apply_gate = lambda y: source["apply_gate"](bank, y)
            else:
                bank.gate_up_proj = torch.stack([torch.cat((a.gate_proj.weight, a.up_proj.weight), 0) for a in e])
                bank.down_proj = torch.stack([a.down_proj.weight for a in e])
                if kind == "hy_v4":
                    bank.swiglu_limit = e[0].limit
                    bank._apply_gate = lambda y: source["apply_gate"](bank, y)
            gate_fn = lambda y: routes(m, y.reshape(-1, 12))
            block = NS(gate=gate_fn, router=gate_fn, jitter_noise=0.0, training=False,
                       experts=lambda y, ids, weights: source["experts"](bank, y, ids, weights))
            if m.shared is not None:
                dense = m.shared.expert if kind.startswith("qwen") else m.shared
                dense_view = NS(up_proj=dense.up_proj, down_proj=dense.down_proj,
                                gate_proj=getattr(dense, "gate_proj", None),
                                act_fn=(lambda y: F.relu(y).square()) if kind == "nemotron_h" else F.silu)
                shared = lambda y: source["shared"](dense_view, y)
                block.shared_experts = block.shared_expert = shared
                if kind.startswith("qwen"):
                    block.shared_expert_gate = m.shared.gate
            if kind == "nemotron_h":
                block.fc1_latent_proj = getattr(m, "latent_down", torch.nn.Identity())
                block.fc2_latent_proj = getattr(m, "latent_up", torch.nn.Identity())
            if kind == "minimax_m2":
                block.e_score_correction_bias = m.router.correction_bias
                def minimax_gate(y, bias):
                    return routes(m, y)
                block.gate = minimax_gate
            result = source["moe"](block, x)
            return result[0] if kind == "gpt_oss" else result

        self._parity(ref, oracle, dtype, scale=3.5 if kind in ("hy_v4", "gpt_oss") else 1.0,
                     routes=routes)

    def test_gpt_oss_routed_ffn_packed_interleaving_and_bias(self):
        import torch
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                self._source_moe_case("gpt_oss_20b", dtype, kind="gpt_oss")

    def test_nemotron_routed_relu2_with_and_without_latent_projection(self):
        import torch
        for model in ("nemotron_3_nano", "nemotron_3_ultra"):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(model=model, dtype=dtype):
                    self._source_moe_case(model, dtype, kind="nemotron_h")

    def test_hyv4_asymmetric_expert_clipping(self):
        import torch
        # Source-mapped projections induce active clamp for both signs of up.
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                self._source_moe_case("hy4", dtype, kind="hy_v4")

    def test_qwen_gated_shared_expert(self):
        import torch
        for model, kind in (("qwen3_5_397b", "qwen3_5_moe_text"), ("qwen4_35b_a3b", "qwen4_moe_text")):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(model=model, dtype=dtype):
                    self._source_moe_case(model, dtype, kind=kind)

    def test_mixtral_and_minimax_selection_weights_and_aggregation(self):
        import torch
        for model, kind in (("mixtral_8x7b", "mixtral"), ("minimax_m2", "minimax_m2")):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(model=model, dtype=dtype):
                    self._source_moe_case(model, dtype, kind=kind)

    def test_validation_and_real_config_meta(self):
        from llm_architecture_diagrams.paths import ROOT
        from llm_architecture_diagrams.reference.routing import build_routed_ffn, LatentMoE
        from llm_architecture_diagrams.reference.ffn import build_dense_ffn, GeGLU
        models = ("gpt_oss_120b", "gpt_oss_20b", "mixtral_8x7b", "mixtral_8x22b", "minimax_m2",
                  "minimax_m2_5", "nemotron_3_nano", "nemotron_3_ultra", "nemotron_3_5_super_vl",
                  "qwen3_5_397b", "qwen4_35b_a3b", "hy4")
        for model in models:
            with self.subTest(model=model):
                cfg = json.loads((ROOT / "data/models" / model / "config.json").read_text())
                cfg = cfg.get("text_config", cfg.get("llm_config", cfg))
                layer = build_routed_ffn(cfg, device="meta")
                self.assertTrue(all(p.is_meta for p in layer.parameters()))
                self.assertEqual(layer.router.projection.weight.shape[-1], cfg["hidden_size"])
                self.assertEqual(isinstance(layer, LatentMoE), cfg.get("moe_latent_size") is not None)
        cfg = json.loads((ROOT / "data/models/gemma2_9b_it/config.json").read_text())
        self.assertIsInstance(build_dense_ffn(cfg, device="meta"), GeGLU)


if __name__ == "__main__":
    unittest.main()
