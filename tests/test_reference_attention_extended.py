"""Reduced direct-source tests for heterogeneous and sparse attention.

Upstream CPU forwards are extracted from hashed snapshots: never use a
standard reference forward as an oracle. The V4/V4.1 quantized CUDA kernel
itself is not executed here; its floating-point math has a scalar oracle.
"""
from __future__ import annotations

import ast
import copy
import functools
import hashlib
import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace

from llm_architecture_diagrams.paths import ROOT

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from torch import nn
    import torch.nn.functional as F
    from llm_architecture_diagrams.benchmarks.blind import source_functions
    from llm_architecture_diagrams.reference.attention_variants import GQAVariant, causal_window_mask
    from llm_architecture_diagrams.reference.mla import MLA
    from llm_architecture_diagrams.reference.sparse_attention import (
        DSAAttention, DSAIndexer, SoftmaxPoolCompressor, SparseSharedKVCore,
        CompressedIndexSelector, CompressedWindowAttention, ErnieHCAOutput,
        causal_visibility, compressed_visibility, select_candidate_blocks, select_topk,
        window_compressed_bank,
    )


V4 = ("data/upstream/sources/ce962f1face79d4f/model.py",
      "ce962f1face79d4f633d36436576214057a7e11443c9789935e1deb5c6cd1d71")
V41 = ("data/upstream/sources/e5decd76fe70fd56/model.py",
       "e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d")
DEEP = ("modeling_deepseek_v32.py", "9b9d9ea1a8a785883cf80e3a36c4e7b14a38338cd6d80363f47d1f8c404b34f0",
        "DeepseekV32")
GLM = ("modeling_glm_moe_dsa.py", "f3313b7c1273f1989c68e45735d810541ca2249389051f41d192b036b38d5e4a",
       "GlmMoeDsa")


def checked_extract(record, functions=(), methods=()):
    """Use anchored local snapshots (where filenames collide), strip decorations."""
    relative, digest_prefix = record
    path = ROOT / relative
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == digest_prefix
    tree = ast.parse(data)
    result = []
    methods = dict(methods)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in functions:
            result.append(node)
        if isinstance(node, ast.ClassDef):
            for method in node.body:
                key = (node.name, getattr(method, "name", None))
                if key in methods:
                    method.name = methods[key]
                    result.append(method)
    for node in result:
        node.decorator_list = []
        node.returns = None
        for arg in ast.walk(node.args):
            if isinstance(arg, ast.arg):
                arg.annotation = None
    ns = {"torch": torch, "nn": nn, "F": F, "lru_cache": functools.lru_cache}
    exec(compile(ast.Module(body=result, type_ignores=[]), str(path), "exec"), ns)
    return ns


@unittest.skipUnless(HAS_TORCH, "optional numerical dependency")
class ExtendedAttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7611)

    def compare(self, a, b, *, bf16=False):
        torch.testing.assert_close(a, b, rtol=.02 if bf16 else 3e-5, atol=.012 if bf16 else 2e-5)

    def rope(self, batch, seq, width, offset=0, dtype=None):
        # This class is skipped in the static-site CI job, where torch is
        # deliberately optional. Do not resolve torch at class definition time.
        dtype = torch.float32 if dtype is None else dtype
        p = torch.arange(offset, offset + seq).float()
        angle = p[:, None] * torch.tensor([.2, .43])[:width // 2]
        angle = torch.cat((angle, angle), dim=-1)[None].expand(batch, -1, -1)
        return angle.cos().to(dtype), angle.sin().to(dtype)

    def test_glm4_attention_projection_and_source_forward(self):
        namespace = source_functions(
            "modeling_glm4_moe.py", {"repeat_kv", "eager_attention_forward", "rotate_half", "apply_rotary_pos_emb"},
            {("Glm4MoeAttention", "forward"): "original",
             ("Glm4MoeRMSNorm", "forward"): "norm"},
            sha256="84e05b3778f689a36f0e3af61fb4f29a9c6ca709b2788ef386b3afe992cfe413")
        namespace["ALL_ATTENTION_FUNCTIONS"] = SimpleNamespace(get_interface=lambda _, fn: fn)
        from llm_architecture_diagrams.reference.validation import LogicalCache
        for qk_norm in (False, True):
            with self.subTest(qk_norm=qk_norm):
                reference = GQAVariant(12, 4, 2, 8, bias=True, output_bias=False,
                                       qk_norm_eps=1e-5 if qk_norm else None).eval()
                original = copy.deepcopy(reference)
                attrs = SimpleNamespace(q_proj=original.q_proj, k_proj=original.k_proj,
                                        v_proj=original.v_proj, o_proj=original.o_proj,
                                        head_dim=8, num_key_value_groups=2, scaling=8**-.5,
                                        use_qk_norm=qk_norm, training=False, attention_dropout=0.,
                                        layer_idx=0, config=SimpleNamespace(_attn_implementation="eager"))
                if qk_norm:
                    for field in ("q_norm", "k_norm"):
                        view = SimpleNamespace(weight=getattr(original, field).weight, variance_epsilon=1e-5)
                        setattr(attrs, field, lambda x, view=view: namespace["norm"](view, x))
                x = torch.randn(2, 3, 12, requires_grad=True)
                y = x.detach().clone().requires_grad_()
                k, v = [torch.randn(2, 2, 2, 8) for _ in range(2)]
                cache = LogicalCache(k, v)
                cos, sin = self.rope(2, 3, 4, offset=2)
                mask = causal_window_mask(2, 3, 2)
                a, weights, ak, av = reference(x, cos, sin, mask, k, v)
                b, sw = namespace["original"](attrs, y, (cos, sin), mask, cache)
                for actual, expected in ((a, b), (weights, sw), (ak, cache.k), (av, cache.v)):
                    self.compare(actual, expected)
                (a.square().mean() + weights.square().mean()).backward()
                (b.square().mean() + sw.square().mean()).backward()
                self.compare(x.grad, y.grad)
                for pa, pb in zip(reference.parameters(), original.parameters()):
                    self.compare(pa.grad, pb.grad)

    def test_gemma4_source_tied_kv_and_shared_reader(self):
        ns = source_functions(
            "modeling_gemma4.py", {"rotate_half", "apply_rotary_pos_emb", "repeat_kv", "eager_attention_forward"},
            {("Gemma4TextAttention", "forward"): "source_forward",
             ("Gemma4RMSNorm", "forward"): "norm",
             ("Gemma4RMSNorm", "_norm"): "rms"},
            sha256="9485fcd93164ece7ec077e39c608459ad7cd02227922459f4c0516dca426f53f")
        ns["ALL_ATTENTION_FUNCTIONS"] = SimpleNamespace(get_interface=lambda _, fn: fn)
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                writer = GQAVariant(12, 4, 2, 8, qk_norm_eps=1e-6, norm_style="full_precision",
                                    value_norm=True, key_equals_value=True, scale=1., dtype=dtype).eval()
                reader = GQAVariant(12, 4, 2, 8, qk_norm_eps=1e-6, norm_style="full_precision",
                                    kv_reader=True, scale=1., dtype=dtype).eval()
                x = torch.randn(2, 3, 12, dtype=dtype)
                y = torch.randn_like(x)
                cos, sin = self.rope(2, 3, 4, dtype=dtype)
                # Gemma4's factors cover the full head (prefix factors can be
                # represented with neutral cos/sin on coordinates not rotated).
                cos = torch.cat((cos[..., :2], torch.ones_like(cos[..., :2]),
                                 cos[..., 2:], torch.ones_like(cos[..., 2:])), -1)
                sin = torch.cat((sin[..., :2], torch.zeros_like(sin[..., :2]),
                                 sin[..., 2:], torch.zeros_like(sin[..., 2:])), -1)
                mask = causal_window_mask(2, 3, 0, dtype=dtype)
                shared = {}

                def src_view(mod, sharing):
                    m = SimpleNamespace(q_proj=mod.q_proj, k_proj=mod.k_proj,
                                        v_proj=mod.v_proj, o_proj=mod.o_proj,
                                        head_dim=8, scaling=1., num_key_value_groups=2,
                                        config=SimpleNamespace(_attn_implementation="eager"),
                                        training=False, attention_dropout=0., sliding_window=None,
                                        is_kv_shared_layer=sharing, store_full_length_kv=not sharing,
                                        layer_type="full_attention")
                    for field in ("q_norm", "k_norm", "v_norm"):
                        norm = getattr(mod, field)
                        if norm is not None:
                            view = SimpleNamespace(variance_epsilon=norm.eps, with_scale=norm.weight is not None,
                                                   weight=norm.weight)
                            view._norm = lambda z, view=view: ns["rms"](view, z)
                            setattr(m, field, lambda z, view=view: ns["norm"](view, z))
                    return m
                a, wa, keys, values = writer(x, cos, sin, mask)
                b, wb = ns["source_forward"](src_view(writer, False), x, (cos, sin), mask, shared)
                c, wc, ck, cv = reader(y, cos, sin, mask, keys, values)
                d, wd = ns["source_forward"](src_view(reader, True), y, (cos, sin), mask, shared)
                for lhs, rhs in ((a, b), (wa, wb), (keys, shared["full_attention"][0]),
                                 (values, shared["full_attention"][1]), (c, d), (wc, wd)):
                    self.compare(lhs, rhs, bf16=dtype == torch.bfloat16)
                self.assertIs(ck, keys)
                self.assertIs(cv, values)
                self.assertIsNone(reader.k_proj)
                self.assertIsNone(reader.v_proj)

    def _dsa_oracle(self, record):
        filename, sha, prefix = record
        names = {"repeat_kv", "eager_attention_forward", "rotate_half", "apply_rotary_pos_emb",
                 "apply_rotary_pos_emb_interleave", "prepare_indexer_keys", "select_topk_indices", "select_indexer_tokens"}
        methods = {(prefix + "Attention", "forward"): "attention",
                   (prefix + "Attention", "expand_kv"): "expand",
                   (prefix + "Indexer", "forward"): "indexer",
                   (prefix + "RMSNorm", "forward"): "norm"}
        ns = source_functions(filename, names, methods, sha256=sha)
        ns["ALL_ATTENTION_FUNCTIONS"] = SimpleNamespace(get_interface=lambda _, fn: fn)

        # The pinned transformer module imports masking_utils (not vendored).
        # Independent dense-mask adapter uses per-query selected index membership.
        def mask_adapter(_config, topk_indices, query_states, kv_length):
            positions = torch.arange(kv_length, device=query_states.device)
            included = (positions == topk_indices[..., None]).any(dim=-2)
            return torch.zeros_like(included, dtype=query_states.dtype).masked_fill(~included, -torch.inf).unsqueeze(1)
        ns["build_attention_mask_from_topk"] = mask_adapter
        return ns

    def _check_dsa(self, glm=False, shared=False, bf16=False):
        dtype = torch.bfloat16 if bf16 else torch.float32
        ml = MLA(12, 4, 6, 5, 4, 4, 6, scale=8**-.5, dtype=dtype)
        indexer = None if shared else DSAIndexer(12, 6, 3, 8, 4, 4, interleave=glm, dtype=dtype)
        standard = DSAAttention(ml, indexer).eval()
        original = copy.deepcopy(standard)
        ns = self._dsa_oracle(GLM if glm else DEEP)

        class Cache:
            kv = None
            index = None
            def update(self, k, v, _i, **kwargs):
                self.kv = (k, v) if self.kv is None else tuple(torch.cat((a, b), dim=2)
                                                              for a, b in zip(self.kv, (k, v)))
                return self.kv
            def update_compressed_states(self, k, _i, _mask, _seq):
                self.index = k if self.index is None else torch.cat((self.index, k), dim=1)
                return self.index

        cache = Cache()
        def src_norm(module):
            view = SimpleNamespace(weight=module.weight, variance_epsilon=module.eps)
            return lambda x: ns["norm"](view, x)

        a = original.mla
        view = SimpleNamespace(q_a_proj=a.query.down, q_a_layernorm=src_norm(a.query.norm), q_b_proj=a.query.up,
                               kv_a_proj_with_mqa=a.compression.projection, kv_a_layernorm=src_norm(a.compression.norm),
                               kv_b_proj=a.core.projection, o_proj=a.output, qk_head_dim=8,
                               qk_nope_head_dim=4, qk_rope_head_dim=4, kv_lora_rank=5,
                               v_head_dim=6, num_key_value_groups=1, num_heads=4, attention_dropout=0.,
                               scaling=8**-.5, training=False, layer_idx=0,
                               config=SimpleNamespace(_attn_implementation="eager"))
        view.expand_kv = lambda x, y: ns["expand"](view, x, y)
        index_ref = []
        if not shared:
            i = original.indexer
            source_index_view = SimpleNamespace(wq_b=i.wq_b, wk=i.wk, k_norm=i.k_norm,
                                                weights_proj=i.weights_proj, n_heads=3, head_dim=8,
                                                qk_rope_head_dim=4, index_topk=4, softmax_scale=8**-.5,
                                                layer_idx=0)
            def run_index(**kw):
                with torch.no_grad():
                    indices = ns["indexer"](source_index_view, **kw)
                    index_ref.append(indices)
                return indices
            view.indexer = run_index
        else:
            view.indexer = None
        x = torch.randn(2, 7, 12, dtype=dtype)
        pos, state = 0, None
        for t in (5, 2):
            cos, sin = self.rope(2, t, 4, offset=pos, dtype=dtype)
            visible = causal_visibility(2, t, pos)
            counts = torch.arange(pos+t+1).unsqueeze(0).repeat(2, 1)
            fixed = None
            if shared:
                # Unique nontrivial physical selections supplied by previous layer.
                fixed = select_topk(torch.randn(2, t, pos+t), visible, 4)
            x1 = x[:, pos:pos+t].clone().requires_grad_()
            x2 = x1.detach().clone().requires_grad_()
            out, weight, state, indices = standard(x1, cos, sin, visible, state, fixed)
            kwargs = {"prev_topk_indices": fixed} if glm else {}
            result = ns["attention"](view, x2, (cos, sin), counts, cache, **kwargs)
            self.compare(out, result[0], bf16=bf16)
            self.compare(weight, result[1], bf16=bf16)
            self.compare(state.latent, cache.kv[0], bf16=bf16)
            self.compare(state.rotated_key, cache.kv[1], bf16=bf16)
            if not shared:
                self.compare(indices, index_ref[-1])
                self.compare(state.index_key, cache.index, bf16=bf16)
                self.assertFalse(state.index_key.requires_grad)
            else:
                self.assertIsNone(state.index_key)
                self.assertIs(indices, fixed)
            if not bf16 and pos == 0:
                ga = torch.autograd.grad(out.square().mean(), x1, retain_graph=True)
                gb = torch.autograd.grad(result[0].square().mean(), x2, retain_graph=True)
                self.compare(ga[0], gb[0])
            pos += t

    def test_deepseek_dsa_source_prefill_cached_chunk_grad(self):
        self._check_dsa()

    def test_glm_dsa_source_owner_and_reused_indices(self):
        self._check_dsa(glm=True)
        self._check_dsa(glm=True, shared=True)

    def test_dsa_source_bf16(self):
        self._check_dsa(glm=True, bf16=True)

    def test_v4_v41_compressor_source_and_decode(self):
        for record, ratio, overlap, ape in ((V4, 4, True, True), (V4, 8, False, True),
                                            (V41, 2, False, False), (V41, 1, False, False)):
            with self.subTest(source=record[0], ratio=ratio, overlap=overlap):
                source = checked_extract(record, ["apply_rotary_emb"],
                    [(("Compressor", "forward"), "forward"), (("Compressor", "overlap_transform"), "overlap"),
                     (("RMSNorm", "forward"), "norm")])
                # Identity RoPE + no QAT quantization: compare precisely the
                # compressor's unrotated, floating-point pooled output.
                source["act_quant"] = lambda *args: None
                source["fp4_act_quant"] = lambda *args: None
                source["scale_fmt"] = source["scale_dtype"] = None
                model = SoftmaxPoolCompressor(7, 8, ratio, overlap=overlap, positional_bias=ape)
                if model.ape is not None:
                    model.ape.data.normal_()
                src_model = copy.deepcopy(model)
                width = 16 if overlap else 8
                span = 2*ratio if overlap else ratio
                norm = SimpleNamespace(weight=src_model.norm.weight, eps=src_model.norm.eps)
                obj = SimpleNamespace(compress_ratio=ratio, overlap=overlap, head_dim=8, rope_head_dim=4,
                                      rotate=False, wkv=src_model.wkv, wgate=src_model.wgate,
                                      ape=src_model.ape, norm=lambda x: source["norm"](norm, x),
                                      kv_state=torch.zeros(2, span, width),
                                      score_state=torch.full((2, span, width), -torch.inf),
                                      kv_cache=torch.zeros(2, 64, 8),
                                      freqs_cis=torch.ones(64, 2, dtype=torch.complex64))
                if overlap:
                    obj.overlap_transform = lambda z, value=0: source["overlap"](obj, z, value)
                x = torch.randn(2, 2*ratio+3, 7)
                expected_chunks, actual_chunks = [], []
                state, pos = None, 0
                first = ratio+1
                for t in [first] + [1]*(x.shape[1]-first):
                    z = x[:, pos:pos+t]
                    expected = source["forward"](obj, z, pos)
                    actual, state = model(z, state)
                    if expected is not None:
                        self.compare(actual, expected)
                        expected_chunks.append(expected)
                    else:
                        self.assertEqual(actual.shape[1], 0)
                    actual_chunks.append(actual)
                    pos += t
                full, final = model(x)
                self.compare(torch.cat(actual_chunks, 1), full)
                self.compare(torch.cat(expected_chunks, 1), full)
                if ratio > 1:
                    self.assertLess(state.tail_value.shape[1], ratio)
                    self.compare(state.tail_value, final.tail_value)

    def test_v41_hierarchical_candidate_pinning_source(self):
        ns = checked_extract(V41, ["select_candidate_blocks"])
        logits = torch.randn(2, 5, 9)
        lengths = torch.tensor([0, 2, 4, 5, 9]).view(1, 5, 1)
        visible = torch.arange(9) < lengths
        logits = logits.masked_fill(~visible, -torch.inf)
        expected = ns["select_candidate_blocks"](logits, lengths, 2, 3)
        actual = select_candidate_blocks(logits, lengths, 2, 3)
        torch.testing.assert_close(actual, expected)
        chosen = select_topk(logits, visible.expand_as(logits) & actual, 4, position_order=True)
        self.assertTrue((chosen[chosen>=0] < 9).all())
        self.assertTrue((chosen[:, 0] == -1).all())

    def test_sparse_shared_kv_kernel_equation_duplicate_invalid_and_gradient(self):
        # Independent scalar equation transcribed from sparse_attn_kernel:
        # denominator includes sink mass, no sink value; repeated slots count.
        core = SparseSharedKVCore(3, 4)
        core.sink.data.copy_(torch.tensor([-.5, 0., .7]))
        q = torch.randn(2, 3, 2, 4, requires_grad=True)
        kv = torch.randn(2, 5, 4, requires_grad=True)
        ids = torch.tensor([[[1, -1, 2, 1], [-1, -1, -1, -1]], [[0, 3, 4, -1], [3, 1, 1, 0]]])
        context, probs = core(q, kv, ids)
        expected, weights = [], []
        for b in range(2):
            hc, hw = [], []
            for h in range(3):
                tc, tw = [], []
                for t in range(2):
                    exps, vectors = [], []
                    for idx in ids[b, t]:
                        if idx == -1:
                            exps.append(q.new_zeros(()))
                            vectors.append(q.new_zeros(4))
                        else:
                            vec = kv[b, idx]
                            exps.append(torch.exp(torch.dot(q[b, h, t], vec) * .5))
                            vectors.append(vec)
                    p = torch.stack(exps) / (torch.stack(exps).sum() + core.sink[h].exp())
                    tc.append((p[:, None]*torch.stack(vectors)).sum(0))
                    tw.append(p)
                hc.append(torch.stack(tc))
                hw.append(torch.stack(tw))
            expected.append(torch.stack(hc))
            weights.append(torch.stack(hw))
        expected, weights = torch.stack(expected), torch.stack(weights)
        self.compare(context, expected)
        self.compare(probs, weights)
        av = torch.autograd.grad(context.square().sum() + probs.square().sum(), (q, kv, core.sink), retain_graph=True)
        bv = torch.autograd.grad(expected.square().sum() + weights.square().sum(), (q, kv, core.sink))
        for a, b in zip(av, bv):
            self.compare(a, b)

    def test_window_and_shared_compressed_bank_chunk_equivalence(self):
        core = SparseSharedKVCore(2, 4)
        q = torch.randn(2, 2, 7, 4)
        kv = torch.randn(2, 7, 4)
        compressed = torch.randn(2, 3, 4)
        pos = torch.arange(7)
        visible = compressed_visibility(pos, 2, 3)
        indices = torch.arange(3).expand(2, 7, 3).masked_fill(~visible, -1)
        bank, ids, tail = window_compressed_bank(None, kv, compressed, start_pos=0,
                                                window_size=3, compressed_indices=indices)
        expected = core(q, bank, ids)[0]
        chunks, history = [], None
        for i in range(7):
            length = (i+1)//2
            bank, ids, history = window_compressed_bank(history, kv[:, i:i+1], compressed[:, :length],
                                                        start_pos=i, window_size=3,
                                                        compressed_indices=indices[:, i:i+1, :length])
            chunks.append(core(q[:, :, i:i+1], bank, ids)[0])
        self.compare(torch.cat(chunks, dim=2), expected)
        self.compare(tail, history)

    def test_v41_indexer_scoring_reader_branch(self):
        source = checked_extract(V41, ["apply_rotary_emb", "select_candidate_blocks"],
                                 [(("Indexer", "forward"), "indexer_forward")])
        source["fp4_act_quant"] = lambda *args: None
        source["fp4_block_size"] = 32
        source["world_size"] = 1
        ratio, tokens, count = 2, 9, 4
        x, qr = torch.randn(2, tokens, 12), torch.randn(2, tokens, 6)
        keys = torch.randn(2, count, 8)
        cos, sin = self.rope(2, tokens, 4)
        visible = compressed_visibility(torch.arange(tokens), ratio, count).unsqueeze(0).expand(2, -1, -1)
        logits = torch.randn(2, tokens, count).masked_fill(~visible, -torch.inf)
        candidates = select_candidate_blocks(logits, (torch.arange(tokens)+1).view(1,-1,1)//ratio, 1, 2)
        # Source reader, neither index-key owner nor candidate-source.
        source["shared_attn"] = SimpleNamespace(index_k=keys, candidates=candidates)
        model = CompressedIndexSelector(12, 6, 3, 8, budget=3, position_order=True)
        view = SimpleNamespace(owns_k=False, compress_ratio=ratio, rope_head_dim=4,
                               freqs_cis=torch.complex(cos[0, :, :2], sin[0, :, :2]),
                               is_candidate_source=False, uses_candidates=True,
                               wq_b=model.q_proj, n_heads=3, n_local_heads=3,
                               index_head_dim=8, index_topk=3,
                               weights_proj=model.weights_proj, softmax_scale=8**-.5)
        expected = source["indexer_forward"](view, x, qr, None, 0, 0)
        actual, _ = model(x, qr, keys, cos, sin, visible, candidates)
        self.compare(actual, expected)

    def test_v4_v41_attention_projection_source_swa(self):
        """Original attention forward with independent scalar-row kernel adapter.

        Quantization is explicitly disabled; compare projected Q/K, RoPE,
        ring/chronological window semantics, sink math and grouped low-rank O.
        Compressed-bank composition is separately tested above.
        """
        for record, normalize in ((V4, True), (V41, False)):
            with self.subTest(source=record[0]):
                source = checked_extract(record, ["apply_rotary_emb", "get_window_topk_idxs"],
                    [(("Attention", "forward"), "forward"), (("Attention", "_window_kv"), "window_kv"),
                     (("RMSNorm", "forward"), "norm")])
                source["act_quant"] = lambda *args: None
                source["scale_fmt"] = source["scale_dtype"] = None
                source["fp8_block_size"] = 128
                # Implement the kernel arithmetic directly per B/T row;
                # source wrapper uses [B,T,H,d], not standard [B,H,T,d].
                def kernel(q, kv, sink, ids, scale):
                    rows = []
                    for b in range(q.shape[0]):
                        tokens = []
                        for t in range(q.shape[1]):
                            selected = kv[b, ids[b,t][ids[b,t]>=0].long()]
                            logits = q[b,t] @ selected.t() * scale
                            p = torch.cat((logits, sink[:,None]), -1).softmax(-1)[...,:-1]
                            tokens.append(p @ selected)
                        rows.append(torch.stack(tokens))
                    return torch.stack(rows)
                source["sparse_attn"] = kernel
                model = CompressedWindowAttention(12, 4, 8, 6, 2, 5, 3, normalize_q_heads=normalize)
                original = copy.deepcopy(model)
                def src_norm(module):
                    view = SimpleNamespace(weight=module.weight, eps=module.eps)
                    return lambda x: source["norm"](view, x)
                cos, sin = self.rope(2, 8, 4)
                physical = torch.zeros(2, 3, 8)
                view = SimpleNamespace(wq_a=original.wq_a, q_norm=src_norm(original.q_norm),
                                       wq_b=original.wq_b, eps=1e-6,
                                       wkv=original.wkv, kv_norm=src_norm(original.kv_norm),
                                       n_local_heads=4, n_local_groups=2, o_lora_rank=5, head_dim=8,
                                       wo_a=SimpleNamespace(weight=original.output.wo_a.reshape(10,16)),
                                       wo_b=original.output.wo_b,
                                       window_size=3, compress_ratio=0, rope_head_dim=4,
                                       freqs_cis=torch.complex(cos[0,:,:2], sin[0,:,:2]),
                                       softmax_scale=8**-.5, attn_sink=original.core.sink,
                                       kv_cache=physical, window_kv_cache=physical,
                                       is_kv_source=False, compressor=None, indexer=None)
                if not normalize:
                    view._window_kv = lambda *args: source["window_kv"](view, *args)
                x = torch.randn(2, 8, 12)
                state, offset = None, 0
                with torch.no_grad():
                    for t in [5, 1, 1, 1]:
                        tokens = x[:,offset:offset+t]
                        expected = source["forward"](view, tokens, offset)
                        actual, _, state, _ = model(tokens, cos[:,offset:offset+t], sin[:,offset:offset+t],
                                                      state, start_pos=offset)
                        self.compare(actual, expected)
                        self.assertEqual(state.shape[1], 3)
                        # Rotate the physical ring into chronological order.
                        now = offset+t
                        order = torch.arange(now-3, now) % 3
                        self.compare(state, physical[:,order])
                        offset += t

    def test_ernie_hca_vha_and_gated_output(self):
        source = checked_extract(
            ("data/upstream/sources/c01daadbef2df126/attention.py",
             "c01daadbef2df1263e158d7139f4046d1cbcadc6e7e088249c231fb4362989f5"),
            methods=[(("VHAPostMix","fold"),"fold"), (("VHAPostMix","forward"),"mix"),
                     (("Ernie5_5HCAAttentionMixin","_gate"),"gate"),
                     (("Ernie5_5HCAAttentionMixin","_gated_wo_b"),"gated_output")])
        rope = checked_extract(V41, ["apply_rotary_emb"])
        model = ErnieHCAOutput(12, 4, 8, 6, 2, 5, 3)
        model.mix.U.data.normal_(0.,.2)
        model.mix.V.data.normal_(0.,.2)
        original = copy.deepcopy(model)
        context, qr = torch.randn(2,4,5,8), torch.randn(2,5,6)
        cos, sin = self.rope(2,5,4)
        view = SimpleNamespace(tp_size=1, U=original.mix.U, V=original.mix.V, m=torch.eye(4))
        src = SimpleNamespace(_fused_wo_b=None, o_gate=original.o_gate, wo_b=original.grouped.wo_b)
        with torch.no_grad():
            source["fold"](view)
            expected_context = source["mix"](view, context.transpose(1,2).reshape(10,4,8)).reshape(2,5,4,8)
            self.compare(model.mix(context).transpose(1,2), expected_context)
            rope["apply_rotary_emb"](expected_context[..., -4:], torch.complex(cos[0,:,:2],sin[0,:,:2]), True)
            grouped_input = expected_context.reshape(2,5,2,16)
            low = torch.stack([F.linear(grouped_input[:,:,g], original.grouped.wo_a[g]) for g in range(2)],
                              dim=2).flatten(2)
            gate = source["gate"](src, qr)
            expected = source["gated_output"](src, gate)(low)
            self.compare(model(context, qr, cos, sin), expected)


if __name__ == "__main__":
    unittest.main()
