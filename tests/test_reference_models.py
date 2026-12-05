"""Source-bound token-to-logits, residual, memory and loop contracts."""
import copy
import importlib.util
from types import SimpleNamespace
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional numerical dependency")
class FullModelTests(unittest.TestCase):
    def test_full_models_against_pinned_source(self):
        from llm_architecture_diagrams.reference.model_validation import check_model
        from llm_architecture_diagrams.reference.model_zoo import SOURCE_MODELS
        for name in SOURCE_MODELS:
            with self.subTest(model=name):
                self.assertLess(check_model(name), 3e-5)

    def test_bf16_and_mode(self):
        import torch
        from llm_architecture_diagrams.reference.model_validation import check_model
        for name in ("qwen3_30b_a3b", "glm_4_5_air", "deepseek_v3_1"):
            with self.subTest(model=name):
                self.assertLess(check_model(name, torch.bfloat16), .04)
        self.assertLess(check_model("deepseek_v3_1", mode="absorbed"), 3e-5)
        self.assertLess(check_model("qwen3_30b_a3b", mixed_schedule=True), 3e-5)

    def test_state_plan_rejects_wrong_shapes(self):
        import torch
        from llm_architecture_diagrams.reference.model_validation import reduced_config
        from llm_architecture_diagrams.reference.model_zoo import build_source_decoder
        from llm_architecture_diagrams.reference.validation import read_model
        _, config, _ = read_model("deepseek_v3_1")
        model = build_source_decoder(reduced_config(config)).eval()
        ids = torch.tensor([[1, 2, 3]])
        _, state = model.forward_tokens(ids)
        plan = model.execution_plan_for("decode")
        self.assertEqual(plan.parameter_layers, 3)
        self.assertEqual(plan.execution_layers, 3)
        self.assertEqual(plan.state_nbytes({"B": 1, "S": 3}), 3 * 3 * (5 + 8) * 4)
        self.assertEqual(model.execution_plan_for("train").state_nbytes({}), 0)
        with self.assertRaises(ValueError):
            model.forward_tokens(ids, state[:-1])
        with self.assertRaises(ValueError):
            model.forward_tokens(ids, ((state[0][0], state[0][0]), *state[1:]))


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional numerical dependency")
class BlockTests(unittest.TestCase):
    def test_inkling_attention_and_message_gate_source(self):
        import torch
        from llm_architecture_diagrams.benchmarks.blind import source_functions
        from llm_architecture_diagrams.reference.blocks import BlockAttentionResidual, MessageAttentionResidual, MessageGate
        from llm_architecture_diagrams.reference.validation import read_model
        rec, _, source = read_model("inkling_2_mini")
        methods = {("Inkling2LoopUnweightedRMSNorm", "forward"): "source_norm",
                   ("Inkling2LoopBlockAttentionResidual", "forward"): "source_attn",
                   ("Inkling2LoopMessageAttentionResidual", "forward"): "source_message",
                   ("Inkling2LoopMessageGate", "forward"): "source_gate"}
        ns = source_functions(source.name, {"repeat_kv", "eager_attention_forward"}, methods,
                              sha256=rec["source_sha256"])
        ns["ALL_ATTENTION_FUNCTIONS"] = SimpleNamespace(get_interface=lambda _, eager: eager)
        cfg = SimpleNamespace(_attn_implementation="eager")
        norm = lambda x: ns["source_norm"](SimpleNamespace(variance_epsilon=1e-6), x)
        torch.manual_seed(773)
        h, blocks = torch.randn(2, 3, 8), torch.randn(2, 3, 4, 8)
        for n in (1, 3):
            mod = BlockAttentionResidual(8, n)
            mod.query.data.normal_()
            fixture = SimpleNamespace(query=mod.query, norm=norm, config=cfg, num_key_value_groups=1, training=False)
            for actual, expected in zip(mod(blocks, h), ns["source_attn"](fixture, blocks, h)):
                torch.testing.assert_close(actual, expected)
        msg = MessageAttentionResidual(8, 2)
        msg.query.data.normal_()
        fixture = SimpleNamespace(query=msg.query, norm=norm, config=cfg, num_key_value_groups=1, training=False)
        torch.testing.assert_close(msg(blocks, h, 1), ns["source_message"](fixture, blocks, h, 1))
        for dtype in (torch.float32, torch.bfloat16):
            mod = MessageGate(8, 3, dtype=dtype)
            fixture = SimpleNamespace(norm=norm, down_proj=mod.down_proj,
                                      forget_gate_proj=mod.forget_gate_proj, message_gate_proj=mod.message_gate_proj)
            x, m = h.to(dtype), blocks[:, :, 0].to(dtype)
            torch.testing.assert_close(mod(x, m), ns["source_gate"](fixture, x, m))

    def test_inkling_schedule_against_original_model_forward(self):
        import torch
        from torch import nn
        from llm_architecture_diagrams.reference.blocks import InklingResetLoop, MessageAttentionResidual, loop_execution_plan
        from llm_architecture_diagrams.benchmarks.blind import source_functions
        from llm_architecture_diagrams.reference.validation import read_model

        class Layer(nn.Module):
            def __init__(self, i):
                super().__init__()
                self.i = i
                self.is_block_boundary = i % 2 == 0
                self.attention_type = "full_attention"
                self.linear = nn.Linear(6, 6, bias=False)

            def forward(self, x, blocks, messages=None, state=None):
                y = x + self.linear(x)
                if messages is not None:
                    y = y + messages.sum(-2)
                if blocks.shape[-2]:
                    y = y + blocks.mean(-2)
                value = y.mean()
                return y, value

        class Adapter(nn.Module):
            def __init__(self, layer):
                super().__init__()
                self.layer = layer
                self.is_block_boundary = layer.is_block_boundary
                self.attention_type = layer.attention_type

            def forward(self, h, blocks, messages=None, cache=None, cache_offset=0, **kwargs):
                idx = self.layer.i + cache_offset
                h, state = self.layer(h, blocks, messages, cache.layers[idx])
                cache.layers[idx] = state
                return h

        torch.manual_seed(753)
        module = InklingResetLoop([Layer(i) for i in range(6)], 2, 4, 3, 2, MessageAttentionResidual(6, 2))
        module.message_input.query.data.normal_()
        oracle_module = copy.deepcopy(module)
        record, _, source = read_model("inkling_2_mini")
        ns = source_functions(source.name, set(), {("Inkling2LoopTextModel", "forward"): "source_forward"},
                              sha256=record["source_sha256"])
        ns.update(copy=copy, get_relative_distance=lambda *args, **kwargs: None,
                  MoeModelOutputWithPast=SimpleNamespace)
        cache = SimpleNamespace(layers=[None] * 6)
        fixture = SimpleNamespace(layers=nn.ModuleList(Adapter(layer) for layer in oracle_module.layers),
                                  config=SimpleNamespace(loop_layer_index_start=2, loop_layer_index_end=4,
                                                         loop_num_passes=3, num_hidden_layers=6),
                                  message_input=oracle_module.message_input,
                                  final_input=lambda blocks, h: (h,), norm=nn.Identity())
        x = torch.randn(2, 4, 6)
        y, _, states = module(x)
        source_y = ns["source_forward"](fixture, inputs_embeds=x, cache=cache, position_ids=torch.arange(4)[None],
                                        attention_mask={"full_attention": None, "sliding_attention": None,
                                                        "linear_attention": None}).last_hidden_state
        torch.testing.assert_close(y, source_y)
        for state, expected in zip(states, cache.layers):
            torch.testing.assert_close(state, expected)
        plan = loop_execution_plan(module.plan)
        self.assertEqual((plan.parameter_layers, plan.execution_layers), (6, 10))
        self.assertEqual(len({step.state_slot for step in module.plan}), 10)

    def test_ple_sources(self):
        import torch
        from torch import nn
        import torch.nn.functional as F
        from llm_architecture_diagrams.benchmarks.blind import source_functions
        from llm_architecture_diagrams.reference.blocks import PerLayerEmbedding, PerLayerResidual
        from llm_architecture_diagrams.reference.validation import read_model
        record, _, source = read_model("gemma4_e4b")
        methods = {("Gemma4TextModel", "get_per_layer_inputs"): "source_identity",
                   ("Gemma4TextModel", "project_per_layer_inputs"): "source_projection",
                   ("Gemma4TextDecoderLayer", "forward"): "source_layer",
                   ("Gemma4RMSNorm", "forward"): "source_norm",
                   ("Gemma4RMSNorm", "_norm"): "source_unscaled"}
        ns = source_functions(source.name, set(), methods, sha256=record["source_sha256"])
        torch.manual_seed(562)
        for dtype in (torch.float32, torch.bfloat16):
            model = PerLayerEmbedding(17, 9, 3, 4, dtype=dtype)
            residual = PerLayerResidual(9, 4, dtype=dtype)

            def norm_view(norm):
                f = SimpleNamespace(weight=norm.weight, with_scale=True, variance_epsilon=norm.eps)
                f._norm = lambda x: ns["source_unscaled"](f, x)
                return lambda x: ns["source_norm"](f, x)

            view = SimpleNamespace(config=SimpleNamespace(num_hidden_layers=3), hidden_size_per_layer_input=4,
                                   embed_tokens_per_layer=lambda ids: model.token_table(ids) * 2,
                                   per_layer_input_scale=2 ** -.5, per_layer_model_projection=model.projection,
                                   per_layer_model_projection_scale=9 ** -.5, per_layer_projection_norm=norm_view(model.norm))
            ids, x = torch.randint(17, (2, 3)), torch.randn(2, 3, 9, dtype=dtype)
            expected = ns["source_projection"](view, x, ns["source_identity"](view, ids))
            actual = model(ids, x)
            torch.testing.assert_close(actual, expected)
            fixture = SimpleNamespace(input_layernorm=nn.Identity(), self_attn=lambda **kw: (torch.zeros_like(x), None),
                                      post_attention_layernorm=nn.Identity(), pre_feedforward_layernorm=nn.Identity(),
                                      mlp=lambda _: torch.zeros_like(x), enable_moe_block=False,
                                      post_feedforward_layernorm=nn.Identity(), hidden_size_per_layer_input=4,
                                      per_layer_input_gate=residual.gate, act_fn=lambda a: F.gelu(a, approximate="tanh"),
                                      per_layer_projection=residual.projection, post_per_layer_input_norm=norm_view(residual.norm),
                                      layer_scalar=1.)
            torch.testing.assert_close(residual(x, actual[..., 1, :]), ns["source_layer"](fixture, x, actual[..., 1, :]))

    def test_engram_hash_and_memory_pinned_source(self):
        import torch
        from llm_architecture_diagrams.benchmarks.blind import source_functions
        from llm_architecture_diagrams.reference.blocks import EngramHash, EngramMemory
        from llm_architecture_diagrams.reference.validation import read_model
        hash_src = "11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897"
        source_hash = source_functions("engram.py", set(), {("NgramHashState", "forward"): "source_hash"},
                                       sha256=hash_src)["source_hash"]
        torch.manual_seed(83)
        token_map = torch.tensor([0, 1, 0, 2, 3, 4])
        multipliers = torch.tensor([[3, 5, 7], [11, 13, 17]])
        primes = torch.tensor([[[7, 11], [13, 17]], [[19, 23], [29, 31]]])
        offsets = torch.cat([torch.zeros(2, 1, dtype=torch.long), primes.flatten(1).cumsum(-1)[:, :-1]], -1)
        mod = EngramHash(token_map, multipliers, primes, offsets, 1)
        fixture = SimpleNamespace(token_map=token_map, multipliers=multipliers, primes=primes, offsets=offsets,
                                  pad_id=1, DEAD=-1, cache=torch.empty(2, 16, dtype=torch.long),
                                  layout=SimpleNamespace(max_ngram_size=3))
        ids = torch.randint(6, (2, 7))
        mask = torch.ones_like(ids, dtype=torch.bool)
        mask[0, 2], mask[1, 4] = False, False
        state, actual, expected = None, [], []
        for start, end in ((0, 2), (2, 5), (5, 6), (6, 7)):
            y, state = mod(ids[:, start:end], state, mask[:, start:end])
            z = source_hash(fixture, ids[:, start:end], start, mask[:, start:end])
            self.assertTrue(torch.equal(y, z))
            actual.append(y)
            expected.append(z)
        full, _ = mod(ids, None, mask)
        self.assertTrue(torch.equal(full, torch.cat(actual, 1)))
        record, _, source = read_model("deepseek_v4_1_flash")
        src_forward = source_functions(source.name, set(), {("Engram", "forward"): "source_memory"},
                                       sha256=record["source_sha256"])["source_memory"]
        memory = EngramMemory(48, 4, 3, 7, 2)
        x = torch.randn(2, 7, 2, 7)
        fixture = SimpleNamespace(dim=memory.dim, hc_mult=memory.hc_mult, clamp_value=memory.clamp_value, eps=memory.eps,
                                  q_weight=memory.q_weight, k_weight=memory.k_weight, wkv=memory.wkv, embed=memory.embed)
        actual = memory(x, full[:, :, 0], mask)
        torch.testing.assert_close(actual, src_forward(fixture, x, full[:, :, 0], mask))
        torch.testing.assert_close(actual[~mask], x[~mask])

    def test_mhc_source_schedule_and_kernel_equations(self):
        import torch
        from torch import nn
        from llm_architecture_diagrams.benchmarks.blind import source_functions
        from llm_architecture_diagrams.reference.blocks import HCMixer, MHCSublayer, SinglePassMHCSublayer
        from llm_architecture_diagrams.reference.validation import read_model

        def sinkhorn_oracle(mixes, scales, bias, copies, iterations, eps):
            # Scalar-indexed translation of the pinned TileLang kernel reductions.
            pre, post, mat = [], [], []
            for i in range(copies):
                pre.append(torch.sigmoid(mixes[..., i] * scales[0] + bias[i]) + eps)
                post.append(2 * torch.sigmoid(mixes[..., i + copies] * scales[1] + bias[i + copies]))
                row = []
                for j in range(copies):
                    at = 2 * copies + i * copies + j
                    row.append(mixes[..., at] * scales[2] + bias[at])
                row = torch.stack(row, -1)
                exp = (row - row.amax(-1, keepdim=True)).exp()
                mat.append(exp / exp.sum(-1, keepdim=True) + eps)
            mat = torch.stack(mat, -2)
            for i in range(iterations):
                if i:
                    mat = torch.stack([mat[..., j, :] / (mat[..., j, :].sum(-1, keepdim=True) + eps)
                                       for j in range(copies)], -2)
                mat = torch.stack([mat[..., :, j] / (mat[..., :, j].sum(-1, keepdim=True) + eps)
                                   for j in range(copies)], -1)
            return torch.stack(pre, -1), torch.stack(post, -1), mat

        torch.manual_seed(979)
        x = torch.randn(2, 3, 3, 7)
        mixer, mixer2 = HCMixer(7, 3, 4), HCMixer(7, 3, 4)
        a, b = nn.Linear(7, 7), nn.Linear(7, 7)
        for name, single in (("deepseek_v4_flash", False), ("deepseek_v4_1_flash", True)):
            record, _, src = read_model(name)
            fields = {("Block", "forward"): "source_forward", ("Block", "hc_pre"): "source_pre",
                      ("Block", "hc_post"): "source_post"}
            if single:
                fields[("Block", "hc_mixes")] = "source_mixes"
            ns = source_functions(src.name, set(), fields, sha256=record["source_sha256"])
            ns["hc_split_sinkhorn"] = sinkhorn_oracle
            fixture = SimpleNamespace(hc_mult=3, norm_eps=1e-6, hc_sinkhorn_iters=4, hc_eps=1e-6,
                                      hc_attn_fn=mixer.projection.weight, hc_attn_scale=mixer.scale, hc_attn_base=mixer.base,
                                      hc_ffn_fn=mixer2.projection.weight, hc_ffn_scale=mixer2.scale, hc_ffn_base=mixer2.base,
                                      attn_norm=nn.Identity(), ffn_norm=nn.Identity(), attn=lambda h, *args: a(h),
                                      ffn=lambda h, *args: b(h))
            fixture.hc_pre = lambda *args: ns["source_pre"](fixture, *args)
            fixture.hc_post = lambda *args: ns["source_post"](fixture, *args)
            if single:
                fixture.hc_mixes = lambda *args: ns["source_mixes"](fixture, *args)
                pre = torch.randn(2, 3, 3)
                current, carry = SinglePassMHCSublayer(mixer, nn.Identity(), a)(x, pre)
                actual, next_pre = SinglePassMHCSublayer(mixer2, nn.Identity(), b)(current, carry)
                expected, expected_pre = ns["source_forward"](fixture, x, 0, pre, None)
                torch.testing.assert_close(next_pre, expected_pre)
            else:
                current = MHCSublayer(mixer, nn.Identity(), a)(x)
                actual = MHCSublayer(mixer2, nn.Identity(), b)(current)
                expected = ns["source_forward"](fixture, x, 0, None)
            torch.testing.assert_close(actual, expected)
