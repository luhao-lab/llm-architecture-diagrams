"""Independent original SenseNova MHC and virtual loop-schedule fixtures."""
import importlib.util
import unittest


def source_bindings():
    import ast
    import math
    import torch
    from torch import nn
    from llm_architecture_diagrams.reference.validation import read_model
    _, config, path = read_model("sensenova_loop_9b")
    names = {"execution_plan", "sinkhorn", "MHCRouter", "enter", "leave", "_VisitCache", "_CacheLayersView"}
    nodes = [node for node in ast.parse(path.read_text()).body if getattr(node, "name", None) in names]
    assert {node.name for node in nodes} == names
    scope = {"torch": torch, "nn": nn, "math": math}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    return scope, config


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional numerical dependency")
class SenseNovaComponentTests(unittest.TestCase):
    def test_original_router_forward_merge_and_gradients(self):
        import torch
        from llm_architecture_diagrams.reference.sensenova_components import SenseNovaMHCRouter
        source, _ = source_bindings()
        torch.manual_seed(382)
        for streams in (2, 4):
            for fixed in (False, True):
                settings = {"streams": streams, "iterations": 20, "fixed_identity": fixed, "pre_scale": .75 if fixed else 1.}
                for dtype in (torch.float32, torch.bfloat16):
                    with self.subTest(streams=streams, fixed=fixed, dtype=dtype):
                        ref = SenseNovaMHCRouter(8, settings).to(dtype=dtype)
                        oracle = source["MHCRouter"](8, settings).to(dtype=dtype)
                        self.assertEqual(ref.weight.dtype, torch.float32)
                        torch.testing.assert_close(ref.bias, oracle.bias, atol=0, rtol=0)
                        with torch.no_grad():
                            ref.weight.normal_(std=.15)
                            ref.bias.add_(torch.randn_like(ref.bias) * .13)
                            oracle.weight.copy_(ref.weight)
                            oracle.bias.copy_(ref.bias)
                        x = torch.randn(2, 3, streams, 8, dtype=dtype, requires_grad=True)
                        y = x.detach().clone().requires_grad_(True)
                        # Nonzero learned routing, native-dtype branch arithmetic
                        # and a second merge, including trainable source gains.
                        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
                            a = ref(x)
                            b = oracle(y)
                            ma = ref.merge(x, a[0] * .7, a[1], a[2])
                            mb = oracle.merge(y, b[0] * .7, b[1], b[2])
                        for u, v in zip((*a, ma), (*b, mb)):
                            torch.testing.assert_close(u, v, atol=1e-6, rtol=1e-6)
                        ma.float().square().mean().backward()
                        mb.float().square().mean().backward()
                        for u, v in ((x, y), (ref.weight, oracle.weight), (ref.bias, oracle.bias)):
                            torch.testing.assert_close(u.grad, v.grad, atol=2e-6, rtol=2e-5)
                        self.assertEqual(a[1].dtype, torch.float32)
                        self.assertEqual(a[2].dtype, torch.float32)

    def test_stream_boundary_and_sense_numerical_schedule(self):
        import copy
        import torch
        from llm_architecture_diagrams.reference.sensenova_components import enter_streams, leave_streams, loop_example
        source, config = source_bindings()
        settings = config["mhc"]
        hidden = torch.randn(2, 3, 4)
        streams = enter_streams(hidden, settings["start"], settings)
        torch.testing.assert_close(streams, source["enter"](hidden, settings["start"], settings))
        for idx in (settings["start"], settings["end"] - 1):
            merged = leave_streams(streams, idx, settings)
            torch.testing.assert_close(merged, source["leave"](streams, idx, settings))
        # A small injected synthetic branch tests the ordering and independent
        # per-invocation state contract, not the full SenseNova model.
        module, (x, states) = loop_example()
        oracle = copy.deepcopy(module)
        x.requires_grad_(True)
        y = x.detach().clone().requires_grad_(True)
        result, next_state = module(x, states)
        expected_state = []
        fixture = {"text_config": {"num_hidden_layers": 4, "layer_types": ["full_attention", "linear_attention", "full_attention", "linear_attention"]},
                   "loop_settings": {"start": 1, "end": 3, "eval_count": 2, "counts": [2]}}
        expected = y
        for virtual, physical in enumerate(source["execution_plan"](fixture)):
            expected, state = oracle.loop.layers[physical](expected, states[virtual])
            expected_state.append(state)
        torch.testing.assert_close(result, expected)
        for a, b in zip(next_state, expected_state):
            torch.testing.assert_close(a, b)
        (result.square().mean() + sum(t.square().mean() for t in next_state)).backward()
        (expected.square().mean() + sum(t.square().mean() for t in expected_state)).backward()
        torch.testing.assert_close(x.grad, y.grad)
        for a, b in zip(module.parameters(), oracle.parameters()):
            torch.testing.assert_close(a.grad, b.grad)

    def test_actual_config_physical_virtual_slots_and_bytes(self):
        import torch
        from llm_architecture_diagrams.reference.sensenova_components import sensenova_loop_plan, sensenova_execution_plan, SenseNovaMHCRouter
        source, config = source_bindings()
        sequence = source["execution_plan"](config)
        operations = sensenova_loop_plan(config)
        self.assertEqual(tuple(step.layer for step in operations), sequence)
        self.assertEqual(tuple(step.state_slot for step in operations), tuple(range(56)))
        plan = sensenova_execution_plan(config)
        self.assertEqual((plan.parameter_layers, plan.execution_layers), (32, 56))
        self.assertEqual(len(plan.slots), 112)
        self.assertEqual(len(plan.state_by_owner({"B": 1, "S": 2})), 56)
        # Original _VisitCache maps each physical module call to the enumerated
        # virtual state; no mutation of physical layer_idx and no sharing.
        class Cache:
            def __init__(self):
                self.layers = list(range(56))
                self.calls = []
            def update(self, k, v, layer_idx, **kwargs):
                self.calls.append(layer_idx)
                return k, v
        cache = Cache()
        for virtual, physical in enumerate(sequence):
            visit = source["_VisitCache"](cache, physical, virtual)
            self.assertEqual(visit.layers[physical], virtual)
            visit.update(None, None, physical)
        self.assertEqual(cache.calls, list(range(56)))
        text = config["text_config"]
        attention = sum(text["layer_types"][idx] == "full_attention" for idx in sequence)
        linear = len(sequence) - attention
        self.assertEqual((attention, linear), (14, 42))
        per_token = attention * 4 * text["num_key_value_heads"] * text["head_dim"]
        conv = 2 * (2 * text["linear_num_key_heads"] * text["linear_key_head_dim"] + text["linear_num_value_heads"] * text["linear_value_head_dim"]) * text["linear_conv_kernel_dim"]
        recurrent = 4 * text["linear_num_value_heads"] * text["linear_key_head_dim"] * text["linear_value_head_dim"]
        self.assertEqual(plan.state_nbytes({"B": 1, "S": 3}), linear * (conv + recurrent) + per_token * 3)
        self.assertEqual(sensenova_execution_plan(config, phase="train").state_nbytes({}), 0)
        router = SenseNovaMHCRouter(text["hidden_size"], config["mhc"], device="meta")
        self.assertEqual(tuple(router.weight.shape), (8, 8192))
        self.assertEqual(tuple(router.bias.shape), (8,))
