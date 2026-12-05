"""Pinned complete MiniMax M2/M2.5 main-backbone source Forward checks."""
import copy
import importlib.util
from types import SimpleNamespace as NS
import unittest


def load_oracle(model):
    from llm_architecture_diagrams.benchmarks.blind import source_functions
    from llm_architecture_diagrams.reference.validation import read_model
    from llm_architecture_diagrams.reference.decoder_validation import all_logits
    row, cfg, src = read_model(model)
    methods = {("MiniMaxM2" + name, "forward"): "source_"+label for name, label in (
        ("Attention", "attention"), ("RMSNorm", "norm"), ("RotaryEmbedding", "rope"),
        ("SparseMoeBlock", "moe"), ("TopKRouter", "router"), ("Experts", "experts"),
        ("DecoderLayer", "layer"), ("Model", "model"), ("ForCausalLM", "lm"))}
    methods[("MiniMaxM2RotaryEmbedding", "compute_default_rope_parameters")] = "source_rope_init"
    ns = source_functions(src.name, {"repeat_kv", "eager_attention_forward", "rotate_half", "apply_rotary_pos_emb"},
                          methods, sha256=row["source_sha256"])
    ns.update(ALL_ATTENTION_FUNCTIONS=NS(get_interface=lambda _, eager: eager),
              MoeModelOutputWithPast=lambda **kw: NS(**kw, hidden_states=None, attentions=None, router_logits=None),
              MoeCausalLMOutputWithPast=NS, create_causal_mask=lambda **kw: kw["attention_mask"],
              slice_logits_to_keep=all_logits)
    return ns, cfg


def run_source(ns, ref, cfg, ids, mask, cache):
    import torch
    from torch.nn import functional as F
    from llm_architecture_diagrams.reference.decoder_validation import norm_callable
    def block_view(layer, i):
        a, ffn = layer.attention, layer.ffn
        attn = NS(q_proj=a.q_proj.projection, k_proj=a.k_proj.projection, v_proj=a.v_proj, o_proj=a.o_proj,
                  q_norm=norm_callable(ns, a.q_proj.norm), k_norm=norm_callable(ns, a.k_proj.norm),
                  head_dim=a.head_dim, num_key_value_groups=a.core.groups, scaling=a.core.scale, config=NS(_attn_implementation="eager"),
                  attention_dropout=a.core.dropout, training=a.training, layer_idx=i)
        router = NS(weight=ffn.router.projection.weight, top_k=ffn.router.top_k, hidden_dim=cfg["hidden_size"])
        bank = ffn.experts.experts
        def experts(x, idx, weights):
            view = NS(num_experts=len(bank), act_fn=F.silu,
                      gate_up_proj=torch.stack([torch.cat((a.gate_proj.weight, a.up_proj.weight)) for a in bank]),
                      down_proj=torch.stack([a.down_proj.weight for a in bank]))
            return ns["source_experts"](view, x, idx, weights)
        moe = NS(gate=lambda x, b: ns["source_router"](router, x, b), experts=experts,
                 e_score_correction_bias=ffn.router.correction_bias, training=ffn.training, jitter_noise=0.0)
        view = NS(self_attn=lambda **kw: ns["source_attention"](attn, **kw), mlp=lambda x: ns["source_moe"](moe, x),
                  input_layernorm=norm_callable(ns, layer.attention_norm), post_attention_layernorm=norm_callable(ns, layer.ffn_norm))
        return lambda *a, **kw: ns["source_layer"](view, *a, **kw)
    rope_cfg = NS(rope_parameters={"rope_theta": cfg["rope_theta"], "partial_rotary_factor": cfg["rotary_dim"] / cfg["head_dim"]},
                  head_dim=cfg["head_dim"], hidden_size=cfg["hidden_size"], num_attention_heads=cfg["num_attention_heads"])
    freq, scale = ns["source_rope_init"](rope_cfg)
    rope = NS(inv_freq=freq, attention_scaling=scale)
    conf = NS(num_hidden_layers=len(ref.stack.layers), output_router_logits=False)
    view = NS(embed_tokens=ref.embedding, layers=[block_view(layer, i) for i, layer in enumerate(ref.stack.layers)],
              norm=norm_callable(ns, ref.final_norm), rotary_emb=lambda *a, **kw: ns["source_rope"](rope, *a, **kw), config=conf)
    lm = NS(model=lambda **kw: ns["source_model"](view, **kw), lm_head=ref.lm_head, config=conf)
    return ns["source_lm"](lm, input_ids=ids, attention_mask=mask, cache=cache, use_cache=True)


def check_model(model, *, past=0, tokens=4, dtype=None, training=False):
    import torch
    from llm_architecture_diagrams.reference.decoder_validation import SourceCache
    from llm_architecture_diagrams.reference.validation import mask_for
    from llm_architecture_diagrams.reference.minimax_model import reduced_config, build_minimax_model
    ns, raw = load_oracle(model)
    cfg = reduced_config(raw, training=training)
    dtype = torch.float32 if dtype is None else dtype
    torch.manual_seed(13251)
    ref = build_minimax_model(cfg, dtype=dtype).train(training)
    for layer in ref.stack.layers:
        layer.ffn.router.correction_bias.copy_(torch.linspace(-.2, .1, cfg["num_local_experts"]))
        # Distinct per-projection normalization gains detect accidental per-head norms.
        for p in (layer.attention.q_proj, layer.attention.k_proj):
            p.norm.weight.data.copy_(torch.linspace(.5, 1.7, p.norm.weight.numel()).to(dtype))
    src = copy.deepcopy(ref)
    ids = torch.randint(cfg["vocab_size"], (2, tokens))
    shape = (2, cfg["num_key_value_heads"], past, cfg["head_dim"])
    pairs = tuple((torch.randn(shape, dtype=dtype), torch.randn(shape, dtype=dtype)) for _ in ref.stack.layers)
    torch.manual_seed(390)
    actual, state = ref.forward_tokens(ids, pairs if past else None)
    torch.manual_seed(390)
    expected = run_source(ns, src, cfg, ids, mask_for(2, tokens, past).to(dtype), SourceCache(pairs))
    errors = []
    def compare(a, b):
        tol = .008 if a.dtype == torch.bfloat16 else 3e-5
        torch.testing.assert_close(a, b, rtol=tol, atol=tol)
        errors.append((a.float() - b.float()).abs().max().item())
    compare(actual, expected.logits)
    for pair, original in zip(state, expected.cache.pairs):
        for a, b in zip(pair, original):
            compare(a, b)
    if dtype == torch.float32:
        actual.square().mean().backward()
        expected.logits.square().mean().backward()
        a, b = dict(ref.named_parameters()), dict(src.named_parameters())
        assert a.keys() == b.keys()
        for name in a:
            compare(a[name].grad if a[name].grad is not None else torch.zeros_like(a[name]),
                    b[name].grad if b[name].grad is not None else torch.zeros_like(b[name]))
    return max(errors)


def check_chunks(model):
    import torch
    from llm_architecture_diagrams.reference.minimax_model import reduced_config, build_minimax_model
    _, raw = load_oracle(model)
    torch.manual_seed(819)
    ref = build_minimax_model(reduced_config(raw)).eval()
    ids = torch.randint(48, (2, 6))
    with torch.no_grad():
        full, cache = ref.forward_tokens(ids)
        a, state = ref.forward_tokens(ids[:, :2]); b, state = ref.forward_tokens(ids[:, 2:5], state)
        c, state = ref.forward_tokens(ids[:, 5:], state)
    checks = [(torch.cat((a,b,c), 1), full)] + [(a, b) for pair, ep in zip(state, cache) for a, b in zip(pair, ep)]
    for a, b in checks:
        torch.testing.assert_close(a, b, rtol=3e-5, atol=3e-5)
    return max(float((a - b).abs().max()) for a, b in checks)


def check_meta(model):
    import torch
    from llm_architecture_diagrams.reference.minimax_model import build_minimax_model
    from llm_architecture_diagrams.reference.decoder import DecoderStack
    from llm_architecture_diagrams.reference.fx_ir import compile_fx
    _, cfg = load_oracle(model)
    ref = build_minimax_model(cfg, device="meta", dtype=torch.bfloat16).eval()
    pos = torch.empty(1, 2, device="meta", dtype=torch.long)
    mask = torch.empty(1, 1, 2, 5, device="meta", dtype=torch.bfloat16)
    state = tuple(tuple(torch.empty(s, device="meta", dtype=torch.bfloat16) for s in owner.shapes(1, 3)) for owner in ref.state_owners)
    def stack_shape(stack, x, cos, sin, mask, state):
        assert cos.shape[-1] == cfg["rotary_dim"]
        return x, tuple(tuple(x.new_empty((1,t.shape[1],t.shape[2]+x.shape[1],t.shape[-1])) for t in pair) for pair in state)
    graph, _ = compile_fx(ref, (pos, pos, mask, state), leaf_modules=(DecoderStack,), shape_rules={DecoderStack: stack_shape})
    assert any(n["sub"] == f"[1, 2, {cfg['vocab_size']}]" for n in graph["nodes"] if n["id"].startswith("output"))
    assert ref.stack.layers[0].attention.q_proj.norm.weight.numel() == cfg["num_attention_heads"] * cfg["head_dim"]
    assert ref.stack.layers[0].attention.k_proj.norm.weight.numel() == cfg["num_key_value_heads"] * cfg["head_dim"]
    plan = ref.execution_plan_for("decode", "bfloat16")
    return {"parameter_layers": plan.parameter_layers, "execution_layers": plan.execution_layers,
            "unique_parameters": sum(x.numel() for x in ref.parameters()),
            "logical_kv_bytes_per_token_bf16": plan.state_nbytes({"B": 1, "S": 1}),
            "logits_shape": [1,2,cfg["vocab_size"]], "cache_shape_per_tensor": [1,cfg["num_key_value_heads"],5,cfg["head_dim"]],
            "mode": "real-config Meta parameters + verified stack shape contract"}


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional numerical dependency")
class MiniMaxCompleteModelParity(unittest.TestCase):
    def test_source_forward_and_gradients(self):
        import torch
        from llm_architecture_diagrams.reference.minimax_model import MODEL_IDS
        for model in MODEL_IDS:
            for kw in ({}, {"past":3, "tokens":2}, {"past":5, "tokens":1, "dtype":torch.bfloat16}, {"training":True}):
                with self.subTest(model=model, kw=kw):
                    check_model(model, **kw)

    def test_chunk_consistency(self):
        from llm_architecture_diagrams.reference.minimax_model import MODEL_IDS
        for model in MODEL_IDS:
            with self.subTest(model=model):
                check_chunks(model)

    def test_actual_meta_config(self):
        from llm_architecture_diagrams.reference.minimax_model import MODEL_IDS
        for model in MODEL_IDS:
            with self.subTest(model=model):
                check_meta(model)


if __name__ == "__main__":
    unittest.main()
