import copy
import importlib.util
import unittest
from contextlib import nullcontext
from types import SimpleNamespace


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional numerical dependency")
class ParallelIHCSourceTests(unittest.TestCase):
    def test_cohere2_parallel_residual_and_centered_norm(self):
        import torch
        from torch import nn
        from torch.nn import functional as F
        from llm_architecture_diagrams.benchmarks.blind import source_functions
        from llm_architecture_diagrams.reference.validation import read_model
        from llm_architecture_diagrams.reference.parallel_ihc import ParallelDecoderLayer, UnbiasedLayerNorm
        from llm_architecture_diagrams.reference.decoder import SwiGLU

        row, _, source = read_model("command_a_plus")
        ns = source_functions(source.name, set(), {
            ("Cohere2MoeDecoderLayer", "forward"): "block",
            ("Cohere2MoeLayerNorm", "forward"): "norm",
            ("Cohere2MoeMLP", "forward"): "mlp"}, sha256=row["source_sha256"])

        class LinearAttention(nn.Module):
            def __init__(self, dtype):
                super().__init__()
                self.proj = nn.Linear(12, 12, bias=False, dtype=dtype)

            def forward(self, x, cos, sin, mask, key, value):
                return self.proj(x), None, key, value

        for dtype in (torch.float32, torch.bfloat16):
            torch.manual_seed(72)
            mod = ParallelDecoderLayer(UnbiasedLayerNorm(12, dtype=dtype), LinearAttention(dtype),
                                       SwiGLU(12, 17, dtype=dtype))
            other = copy.deepcopy(mod)
            x = torch.randn(2, 3, 12, dtype=dtype, requires_grad=True)
            y = x.detach().clone().requires_grad_()
            norm = SimpleNamespace(weight=other.norm.weight, variance_epsilon=1e-5)
            ff = SimpleNamespace(gate_proj=other.ffn.gate_proj, up_proj=other.ffn.up_proj,
                                 down_proj=other.ffn.down_proj, act_fn=F.silu)
            # Independent projection fixture tests the block's branch ordering,
            # not Cohere's complete attention implementation or MoE.
            view = SimpleNamespace(input_layernorm=lambda x: ns["norm"](norm, x),
                self_attn=lambda **kw: (F.linear(kw["hidden_states"], other.attention.proj.weight), None),
                mlp=lambda x: ns["mlp"](ff, x))
            actual, _, _ = mod(x, None, None, None, None, None)
            expected = ns["block"](view, y)
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
            if dtype == torch.float32:
                actual.square().mean().backward(); expected.square().mean().backward()
                torch.testing.assert_close(x.grad, y.grad, rtol=2e-5, atol=2e-5)
                for a,b in zip(mod.parameters(), other.parameters()):
                    torch.testing.assert_close(a.grad,b.grad,rtol=2e-5,atol=2e-5)

    def test_hy4_independent_hyper_connection(self):
        import torch
        from llm_architecture_diagrams.benchmarks.blind import source_functions
        from llm_architecture_diagrams.reference.validation import read_model
        from llm_architecture_diagrams.reference.parallel_ihc import IndependentHCRouter, independent_hc_merge
        row, config, source = read_model("hy4")
        ns = source_functions(source.name, set(), {
            ("HYV4VLHyperConnection", "forward"): "router",
            ("HYV4VLUnweightedRMSNorm", "forward"): "norm"}, sha256=row["source_sha256"])
        ns["maybe_autocast"] = lambda **kw: torch.autocast(**kw)
        for dtype in (torch.float32, torch.bfloat16):
            torch.manual_seed(92)
            mod = IndependentHCRouter(12, config["hc_mult"], eps=config["hc_eps"],
                                       norm_eps=config["rms_norm_eps"], magnitude=config["hc_magnitude"])
            with torch.no_grad():
                for p in mod.parameters(): p.normal_(0,0.2)
            other = copy.deepcopy(mod)
            x = torch.randn(2, 3, config["hc_mult"], 12, dtype=dtype, requires_grad=True)
            y = x.detach().clone().requires_grad_()
            norm = SimpleNamespace(variance_epsilon=config["rms_norm_eps"])
            view = SimpleNamespace(hc_mult=config["hc_mult"], hc_eps=config["hc_eps"],
                hc_post_magnitude=config["hc_magnitude"], fn=other.fn, base=other.base, scale=other.scale,
                input_norm=lambda u: ns["norm"](norm, u))
            post, branch = mod(x)
            ref_post, ref_branch = ns["router"](view,y)
            actual = independent_hc_merge(x,branch,post)
            expected = (ref_post.float().unsqueeze(-1)*ref_branch.float().unsqueeze(-2)+y.float()).to(dtype)
            for a,b in ((post,ref_post),(branch,ref_branch),(actual,expected)):
                torch.testing.assert_close(a,b,rtol=2e-5,atol=2e-5)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                current = mod(x)
                original = ns["router"](view,y)
                for a,b in zip(current,original):
                    torch.testing.assert_close(a,b,rtol=2e-5,atol=2e-5)
            if dtype==torch.float32:
                actual.square().mean().backward(); expected.square().mean().backward()
                torch.testing.assert_close(x.grad,y.grad,rtol=2e-5,atol=2e-5)
                for a,b in zip(mod.parameters(),other.parameters()):
                    torch.testing.assert_close(a.grad,b.grad,rtol=2e-5,atol=2e-5)
