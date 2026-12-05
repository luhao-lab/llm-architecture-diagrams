"""Complete GPT-OSS token-to-logits source parity with logical full-prefix KV.

Pinned source model/layer/attention/router/experts/norm/RoPE/LM methods run
directly on separately copied synthetic weights. The fixture supplies HF's
wrapper objects and an independently prepared full/sliding additive mask map.
No checkpoint, FlashAttention, MXFP4, physical cache, or LM loss fixture.
"""
import ast
import copy
import importlib.util
import math
from types import SimpleNamespace as NS
import unittest


def oracle_masks(batch, tokens, past, window, dtype):
    """Independent loop oracle; allowed keys are [max(0,q-W+1),q]."""
    import torch
    masks = {}
    for label, w in (("full_attention", None), ("sliding_attention", window)):
        mask = torch.full((batch, 1, tokens, past + tokens), -torch.inf, dtype=dtype)
        for index in range(tokens):
            query = past + index
            start = 0 if w is None else max(0, query + 1 - w)
            mask[:, :, index, start : query + 1] = 0
        masks[label] = mask
    return masks


def load_oracle(model):
    from llm_architecture_diagrams.benchmarks.blind import source_functions
    from llm_architecture_diagrams.reference.validation import read_model
    from llm_architecture_diagrams.reference.decoder_validation import all_logits
    row, config, source = read_model(model)
    methods = {("GptOssAttention", "forward"): "source_attention",
               ("GptOssRMSNorm", "forward"): "source_norm",
               ("GptOssRotaryEmbedding", "forward"): "source_rope",
               ("GptOssMLP", "forward"): "source_mlp",
               ("GptOssTopKRouter", "forward"): "source_router",
               ("GptOssExperts", "forward"): "source_experts",
               ("GptOssExperts", "_apply_gate"): "source_gate_activation",
               ("GptOssDecoderLayer", "forward"): "source_layer",
               ("GptOssModel", "forward"): "source_model",
               ("GptOssForCausalLM", "forward"): "source_lm"}
    source_methods = source_functions(source.name, {"repeat_kv", "eager_attention_forward", "_apply_rotary_emb",
                                      "apply_rotary_pos_emb"}, methods, sha256=row["source_sha256"])
    source_methods.update(ALL_ATTENTION_FUNCTIONS=NS(get_interface=lambda _, eager: eager),
                          MoeModelOutputWithPast=lambda **kw: NS(**kw, hidden_states=None, attentions=None,
                                                               router_logits=None),
                          MoeCausalLMOutputWithPast=NS, slice_logits_to_keep=all_logits)
    return source_methods, config


def source_yarn(config):
    """Execute the pinned Transformers RoPE initializer, not shared reference math."""
    import torch
    from llm_architecture_diagrams.reference import sparse_validation
    from llm_architecture_diagrams.reference.validation import digest
    path = sparse_validation.ROPE_SOURCE
    if digest(path) != sparse_validation.ROPE_SHA:
        raise ValueError("Pinned YaRN source digest mismatch")
    tree = ast.parse(path.read_text())
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and
                 n.name in {"_compute_yarn_parameters", "yarn_get_mscale"}]
    for fn in functions:
        fn.returns = None
        for arg in ast.walk(fn.args):
            if isinstance(arg, ast.arg):
                arg.annotation = None
    namespace = {"torch": torch, "math": math}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    parameters = {"rope_theta": config["rope_theta"], **config["rope_scaling"]}
    view = NS(rope_parameters=parameters, head_dim=config["head_dim"],
              hidden_size=config["hidden_size"], num_attention_heads=config["num_attention_heads"],
              standardize_rope_params=lambda: None)
    return namespace["_compute_yarn_parameters"](view)


def run_source(ns, original, config, ids, masks, cache):
    """Adapt weight names/layouts and execute the original model Forward chain."""
    import torch
    from llm_architecture_diagrams.reference.decoder_validation import norm_callable

    def ffn_callable(ffn):
        gate = ffn.router
        router = NS(weight=gate.projection.weight, bias=gate.projection.bias, top_k=gate.top_k)
        bank = ffn.experts.experts
        def experts(x, indices, routing_weights):
            view = NS(num_experts=len(bank), alpha=bank[0].alpha, limit=bank[0].limit,
                      gate_up_proj=torch.stack([torch.stack((e.gate_proj.weight.T, e.up_proj.weight.T),
                                                           dim=-1).flatten(-2) for e in bank]),
                      gate_up_proj_bias=torch.stack([torch.stack((e.gate_proj.bias, e.up_proj.bias),
                                                                dim=-1).flatten() for e in bank]),
                      down_proj=torch.stack([e.down_proj.weight.T for e in bank]),
                      down_proj_bias=torch.stack([e.down_proj.bias for e in bank]))
            view._apply_gate = lambda y: ns["source_gate_activation"](view, y)
            return ns["source_experts"](view, x, indices, routing_weights)
        wrapper = NS(router=lambda x: ns["source_router"](router, x), experts=experts)
        return lambda x: ns["source_mlp"](wrapper, x)

    def layer_callable(layer, index):
        a = layer.attention
        view = NS(q_proj=a.q_proj, k_proj=a.k_proj, v_proj=a.v_proj, o_proj=a.o_proj,
                  head_dim=a.head_dim, num_key_value_groups=a.core.groups, scaling=a.core.scale,
                  attention_dropout=a.core.dropout, training=a.training, layer_idx=index, sinks=a.core.sinks,
                  sliding_window=config["sliding_window"] if config["layer_types"][index] == "sliding_attention" else None,
                  config=NS(_attn_implementation="eager"))
        layer_wrapper = NS(self_attn=lambda **kw: ns["source_attention"](view, **kw),
                           input_layernorm=norm_callable(ns, layer.attention_norm),
                           post_attention_layernorm=norm_callable(ns, layer.ffn_norm), mlp=ffn_callable(layer.ffn))
        return lambda *args, **kw: ns["source_layer"](layer_wrapper, *args, **kw)

    freq, scale = source_yarn(config)
    rope = NS(inv_freq=freq, attention_scaling=scale)
    conf = NS(num_hidden_layers=len(original.stack.layers), layer_types=config["layer_types"],
              output_router_logits=False)
    backbone = NS(embed_tokens=original.embedding,
                  layers=[layer_callable(layer, i) for i, layer in enumerate(original.stack.layers)],
                  norm=norm_callable(ns, original.final_norm), config=conf,
                  rotary_emb=lambda x, pos: ns["source_rope"](rope, x, pos))
    lm = NS(model=lambda **kw: ns["source_model"](backbone, **kw), lm_head=original.lm_head, config=conf)
    return ns["source_lm"](lm, input_ids=ids, attention_mask=masks, cache=cache, use_cache=True)


def check_model(model, *, past=0, tokens=6, dtype=None, training=False):
    import torch
    from llm_architecture_diagrams.reference.decoder_validation import SourceCache
    from llm_architecture_diagrams.reference.gpt_oss_model import build_gpt_oss_model, reduced_config
    ns, raw = load_oracle(model)
    dtype = torch.float32 if dtype is None else dtype
    cfg = reduced_config(raw, training=training)
    torch.manual_seed(9852)
    ref = build_gpt_oss_model(cfg, dtype=dtype).train(training)
    src = copy.deepcopy(ref)
    ids = torch.randint(cfg["vocab_size"], (2, tokens))
    shape = (2, cfg["num_key_value_heads"], past, cfg["head_dim"])
    pairs = tuple((torch.randn(shape, dtype=dtype), torch.randn(shape, dtype=dtype)) for _ in ref.stack.layers)
    cache = SourceCache(pairs)
    masks = oracle_masks(2, tokens, past, cfg["sliding_window"], dtype)
    torch.manual_seed(9130)
    actual, actual_cache = ref.forward_tokens(ids, pairs if past else None)
    torch.manual_seed(9130)
    oracle = run_source(ns, src, cfg, ids, masks, cache)
    errors = []
    def compare(a, b):
        tol = 0.008 if a.dtype == torch.bfloat16 else 4e-5
        torch.testing.assert_close(a, b, rtol=tol, atol=tol)
        errors.append((a.float() - b.float()).abs().max().item())
    compare(actual, oracle.logits)
    for pair, original in zip(actual_cache, oracle.cache.pairs):
        for a, b in zip(pair, original):
            compare(a, b)
            assert a.shape[2] == past + tokens
    if dtype == torch.float32:
        actual.float().square().mean().backward()
        oracle.logits.float().square().mean().backward()
        a, b = dict(ref.named_parameters()), dict(src.named_parameters())
        assert a.keys() == b.keys()
        for name in a:
            compare(a[name].grad if a[name].grad is not None else torch.zeros_like(a[name]),
                    b[name].grad if b[name].grad is not None else torch.zeros_like(b[name]))
    return max(errors)


def check_chunks(model):
    import torch
    from llm_architecture_diagrams.reference.gpt_oss_model import build_gpt_oss_model, reduced_config
    _, raw = load_oracle(model)
    torch.manual_seed(134)
    ref = build_gpt_oss_model(reduced_config(raw)).eval()
    ids = torch.randint(48, (2, 9))
    with torch.no_grad():
        full, cache = ref.forward_tokens(ids)
        a, state = ref.forward_tokens(ids[:, :2])
        b, state = ref.forward_tokens(ids[:, 2:7], state)
        c, state = ref.forward_tokens(ids[:, 7:], state)
    values = [(torch.cat((a, b, c), 1), full)] + [(p, q) for pair, other in zip(state, cache) for p, q in zip(pair, other)]
    for p, q in values:
        torch.testing.assert_close(p, q, rtol=4e-5, atol=4e-5)
    return max(float((p - q).abs().max()) for p, q in values)


def check_real_rope(model):
    import torch
    from llm_architecture_diagrams.reference.gpt_oss_model import HalfYarnRotaryEmbedding
    ns, cfg = load_oracle(model)
    ref = HalfYarnRotaryEmbedding(cfg["head_dim"], cfg["rope_theta"], cfg["rope_scaling"])
    freq, mscale = source_yarn(cfg)
    torch.testing.assert_close(ref.inv_freq, freq, rtol=2e-5, atol=2e-7)
    assert abs(ref.scale - mscale) < 1e-12
    pos = torch.tensor([[0, 4095, 4096, 65535, 131071]])
    x = torch.zeros(1, pos.shape[1], cfg["hidden_size"])
    outputs = ref(x, pos)
    expected = ns["source_rope"](NS(inv_freq=freq, attention_scaling=mscale), x, pos)
    for a, b in zip(outputs, expected):
        torch.testing.assert_close(a, b, rtol=4e-5, atol=4e-5)
    return max(float((a - b).abs().max()) for a, b in zip(outputs, expected))


def check_real_meta(model):
    import torch
    from llm_architecture_diagrams.reference.gpt_oss_model import build_gpt_oss_model, WindowDecoderStack
    from llm_architecture_diagrams.reference.fx_ir import compile_fx
    _, cfg = load_oracle(model)
    ref = build_gpt_oss_model(cfg, device="meta", dtype=torch.bfloat16).eval()
    ids = torch.empty(1, 2, dtype=torch.long, device="meta")
    positions = torch.empty(1, 2, dtype=torch.long, device="meta")
    mask = torch.empty(1, 1, 2, 5, dtype=torch.bfloat16, device="meta")
    masks = {"full_attention": mask, "sliding_attention": mask}
    caches = tuple(tuple(torch.empty(s, device="meta", dtype=torch.bfloat16) for s in owner.shapes(1, 3))
                   for owner in ref.state_owners)
    # Dynamic expert dispatch cannot run using Meta values. Stack shape
    # contract is explicitly documented (verified reduced CPU forward).
    def stack_shape(stack, x, cos, sin, masks, state):
        assert len(stack.layers) == len(state)
        assert tuple(masks["sliding_attention"].shape) == (1, 1, 2, 5)
        assert cos.shape[-1] == cfg["head_dim"] // 2
        new = tuple(tuple(x.new_empty((key.shape[0], key.shape[1], key.shape[2] + x.shape[1], key.shape[3]))
                          for key in pair) for pair in state)
        return x, new
    graph, _ = compile_fx(ref, (ids, positions, masks, caches), leaf_modules=(WindowDecoderStack,),
                          shape_rules={WindowDecoderStack: stack_shape})
    assert any(n["sub"] == f"[1, 2, {cfg['vocab_size']}]" for n in graph["nodes"] if n["id"].startswith("output"))
    plan = ref.execution_plan_for("decode", "bfloat16")
    assert plan.execution_layers == cfg["num_hidden_layers"] == plan.parameter_layers
    assert plan.state_nbytes({"B": 1, "S": 1}) == 2 * cfg["num_hidden_layers"] * cfg["num_key_value_heads"] * cfg["head_dim"] * 2
    assert ref.execution_plan_for("train", "bfloat16").slots == ()
    return {"num_hidden_layers": cfg["num_hidden_layers"],
            "parameter_layers": plan.parameter_layers, "execution_layers": plan.execution_layers,
            "sliding_layers": cfg["layer_types"].count("sliding_attention"),
            "full_layers": cfg["layer_types"].count("full_attention"),
            "sliding_window": cfg["sliding_window"],
            "unique_parameters": sum(x.numel() for x in ref.parameters()),
            "logical_kv_bytes_per_token_bf16": plan.state_nbytes({"B": 1, "S": 1}),
            "logits_shape": [1, 2, cfg["vocab_size"]],
            "cache_shape_per_tensor": [1, cfg["num_key_value_heads"], 5, cfg["head_dim"]],
            "mode": "real-config Meta parameters + verified stack shape contract"}


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional numerical dependency")
class GptOssCompleteModelSourceParity(unittest.TestCase):
    def test_source_token_to_logits_prefill_cached_decode_and_gradients(self):
        import torch
        from llm_architecture_diagrams.reference.gpt_oss_model import MODEL_IDS
        for model in MODEL_IDS:
            for kwargs in ({}, {"past": 4, "tokens": 3}, {"past": 5, "tokens": 1, "dtype": torch.bfloat16},
                           {"training": True}):
                with self.subTest(model=model, kwargs=kwargs):
                    check_model(model, **kwargs)

    def test_chunk_consistency_across_window_boundary(self):
        from llm_architecture_diagrams.reference.gpt_oss_model import MODEL_IDS
        for model in MODEL_IDS:
            with self.subTest(model=model):
                check_chunks(model)

    def test_pinned_yarn_at_actual_context_positions(self):
        from llm_architecture_diagrams.reference.gpt_oss_model import MODEL_IDS
        for model in MODEL_IDS:
            with self.subTest(model=model):
                check_real_rope(model)

    def test_real_config_meta_and_execution_plan(self):
        from llm_architecture_diagrams.reference.gpt_oss_model import MODEL_IDS
        for model in MODEL_IDS:
            with self.subTest(model=model):
                check_real_meta(model)


if __name__ == "__main__":
    unittest.main()
