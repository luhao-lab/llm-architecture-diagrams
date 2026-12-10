"""Source parity for QSA token selection and V4.1 inter-layer state ownership."""

import copy
import json
import math
from types import SimpleNamespace
import unittest

from test_reference_attention_extended import HAS_TORCH, ROOT, V41, checked_extract

if HAS_TORCH:
    import torch

    from llm_architecture_diagrams.reference.deepseek_v41_attention import V41AttentionSlice
    from llm_architecture_diagrams.reference.deepseek_v41_state import compressed_attention_plan
    from llm_architecture_diagrams.reference.qsa import Qwen4QSAAttention, qsa_eager_mask, select_qsa_tokens
    from llm_architecture_diagrams.reference.sparse_attention import topk_additive_mask


QWEN4 = (
    "data/upstream/sources/c9631783e2a1ed97/modeling_qwen4_moe.py",
    "c9631783e2a1ed9719a325a7a681f19b4e53b3763eaf943bc18d40e5ee0ed164",
)


CACHE = (
    "data/upstream/sources/ecba41a19b244632/cache_utils.py",
    "ecba41a19b244632e40e74569747deaa3128ea3ac16c1271dd07da6e0dfb6a2f",
)


def qsa_source(model):
    """Bind reference weights to pinned upstream Forward methods and cache update."""
    source = checked_extract(
        QWEN4,
        ("rotate_half", "apply_rotary_pos_emb", "prepare_compression_groups",
         "select_topk_indices", "select_compression_indices", "repeat_kv", "eager_attention_forward"),
        [(("Qwen4MoeTextQSAIndexer", "forward"), "indexer_forward"),
         (("Qwen4MoeTextAttention", "forward"), "attention_forward"),
         (("Qwen4MoeTextRMSNorm", "forward"), "rms_forward"),
         (("Qwen4MoeTextRMSNorm", "_norm"), "rms")],
    )
    dynamic = checked_extract(CACHE, methods=[
        (("DynamicCompressedLayer", "update_compressed_states"), "update_index"),
    ])

    def eager_mask(_, topk_indices, query_states, kv_length):
        # Independent dense implementation of the pinned eager masking rule.
        slots = torch.arange(kv_length, device=topk_indices.device)
        mask = (topk_indices[..., None] == slots).any(dim=-2).unsqueeze(1)
        return torch.where(mask, query_states.new_zeros(()), torch.finfo(query_states.dtype).min)

    source.update(math=math, build_attention_mask_from_topk=eager_mask,
                  ALL_ATTENTION_FUNCTIONS=SimpleNamespace(get_interface=lambda _, default: default))

    def norm(module):
        weights = SimpleNamespace(weight=module.weight, eps=module.eps, group_size=None)
        weights._norm = lambda x: source["rms"](weights, x)
        return lambda x: source["rms_forward"](weights, x)

    indexer = SimpleNamespace(
        layer_idx=0, index_head_dim=model.index_dim, index_n_heads=model.index_heads,
        index_kv_heads=1, token_budget=model.token_budget, compress_ratio=model.group_size,
        index_qk_proj=model.index_qk, q_layernorm=norm(model.index_q_norm),
        k_layernorm=norm(model.index_k_norm),
    )
    observed = SimpleNamespace()

    def index(**kwargs):
        observed.ids = source["indexer_forward"](indexer, **kwargs)
        return observed.ids

    attention = SimpleNamespace(
        config=SimpleNamespace(_attn_implementation="eager"), training=False, layer_idx=0,
        head_dim=model.head_dim, num_key_value_groups=model.heads // model.kv_heads,
        scaling=model.head_dim**-.5, attention_dropout=0., indexer=index,
        q_proj=model.q_proj, k_proj=model.k_proj, v_proj=model.v_proj, o_proj=model.o_proj,
        q_norm=norm(model.q_norm), k_norm=norm(model.k_norm),
    )
    return source, dynamic["update_index"], attention, observed


class DynamicSourceCache:
    """Minimal upstream cache facade for one attention layer and index stream."""

    def __init__(self, update_index):
        self.update_index = update_index
        self.key = self.value = None
        self.compressed_states = {}
        self.compression_tails = {}
        self.record_past = False

    def update(self, key, value, layer_idx, kwargs):
        if self.key is not None:
            key = torch.cat((self.key, key), dim=-2)
            value = torch.cat((self.value, value), dim=-2)
        self.key, self.value = key, value
        return key, value

    def get_compression_tail(self, layer_idx):
        return self.compression_tails.get("indexer")

    def update_compressed_states(self, key, layer_idx, *args, **kwargs):
        return self.update_index(self, key, *args, **kwargs)


@unittest.skipUnless(HAS_TORCH, "optional numerical dependency")
class SparseAbstractionTests(unittest.TestCase):
    def test_qsa_selection_matches_pinned_source(self):
        original = checked_extract(QWEN4, ("select_topk_indices", "select_compression_indices"))
        oracle = original["select_compression_indices"]
        scenarios = (
            ("causal prefill", [[0, 1, 2, 3, 4, 5]], 5, 2, 2, 2),
            ("padding in batch", [[0, 0, 1, 2, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5, 5, 5]], 7, 2, 2, 3),
            ("packed boundary", [0, 1, 2, 3, 5, 6, 7, 8], 7, 4, 2, 4),
            ("cached continuation", [[0, 1, 2, 3, 4, 5, 6, 7]], 3, 3, 3, 4),
            ("decode tail", [[0, 1, 2, 3, 4, 5]], 1, 2, 2, 4),
            ("no complete groups", [[0, 1]], 1, 0, 4, 4),
            ("zero budget", [[0, 1, 2, 3]], 3, 1, 2, 0),
            ("static prefix", [-2, -1, 0, 1, 2, 3, 3], 3, 2, 2, 3),
        )
        for name, counts, queries, groups, group_size, budget in scenarios:
            with self.subTest(name=name):
                counts = torch.tensor(counts)
                batch = torch.atleast_2d(counts).shape[0]
                scores = torch.arange(batch * queries * groups, dtype=torch.float32).reshape(batch, queries, groups)
                result = select_qsa_tokens(scores, counts, budget, group_size)
                torch.testing.assert_close(result, oracle(scores, counts, budget, group_size))

    def test_qsa_ids_feed_existing_additive_mask(self):
        counts = torch.tensor([[0, 0, 1, 2, 2, 3, 4, 5]])
        ids = select_qsa_tokens(torch.tensor([[[1.0, 2.0]]]), counts, 2, 2)
        torch.testing.assert_close(ids, torch.tensor([[[4, 5, 6]]], dtype=torch.int32))
        mask = topk_additive_mask(ids, 7, torch.float32)
        self.assertEqual(mask.isfinite().flatten().tolist(), [False, False, False, False, True, True, True])

    def test_eager_padding_query_uses_finite_upstream_mask(self):
        ids = torch.full((1, 1, 3), -1, dtype=torch.int32)
        mask = qsa_eager_mask(ids, 7, torch.float32)
        torch.testing.assert_close(mask.softmax(-1), torch.full((1, 1, 1, 7), 1 / 7))

    def test_qsa_forward_matches_pinned_source_across_dynamic_cache_updates(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                self.check_qsa_forward((3, 2, 1, 1), packed=False, dtype=dtype)

    def test_qsa_forward_matches_pinned_source_for_cache_free_packed_prefill(self):
        self.check_qsa_forward((6,), packed=True)
        model = Qwen4QSAAttention(8, 2, 1, 4, 3, 4, 2, 4)
        x = torch.randn(1, 6, 8)
        rope = torch.ones(1, 6, 2)
        counts = torch.tensor([-2, -1, 0, 1, 2, 3, 5, 6, 7])
        with self.assertRaisesRegex(ValueError, "cache-free prefill"):
            model(x, rope, rope, counts)
        with self.assertRaisesRegex(ValueError, "advance by zero or one"):
            model(x, rope, rope, counts[-7:].unsqueeze(0))
        with self.assertRaisesRegex(ValueError, "whole prefill"):
            model(x[:, -1:], rope[:, -1:], rope[:, -1:], counts, use_cache=False)

    def check_qsa_forward(self, chunks, *, packed, dtype=None):
        dtype = torch.float32 if dtype is None else dtype
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(713)
            model = Qwen4QSAAttention(8, 2, 1, 4, 3, 4, 2, 4, bias=True, dtype=dtype).eval()
            with torch.no_grad():
                for name, weight in model.named_parameters():
                    if "norm" in name:
                        weight.uniform_(-.4, .4)
            oracle, update_index, upstream, observed = qsa_source(copy.deepcopy(model))
            source_state = None if packed else DynamicSourceCache(update_index)
            if packed:
                counts = torch.tensor([-2, -1, 0, 1, 2, 3, 5, 6, 7])
                batch = 1
            else:
                counts = torch.tensor([[0, 0, 1, 2, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5, 5, 5]])
                batch = 2
            tokens = sum(chunks)
            hidden = torch.randn(batch, tokens, 8, dtype=dtype)
            phase = (torch.arange(tokens)[None, :, None] * .31).expand(batch, -1, 2)
            start, state = 0, None
            with torch.no_grad():
                for size in chunks:
                    end = start + size
                    x = hidden[:, start:end]
                    angles = phase[:, start:end]
                    factors = angles.cos().to(dtype), angles.sin().to(dtype)
                    mask = counts if packed else counts[:, :end + 1]
                    expected, expected_weights = oracle["attention_forward"](
                        upstream, x, factors, mask, source_state)
                    out, weights, ids, state = model(x, *factors, mask, state, use_cache=not packed)
                    torch.testing.assert_close(ids, observed.ids)
                    torch.testing.assert_close(out, expected, atol=2e-5, rtol=3e-5)
                    torch.testing.assert_close(weights, expected_weights, atol=2e-5, rtol=3e-5)
                    if source_state is not None:
                        for actual, expected_state in zip(state, (
                            source_state.key, source_state.value,
                            source_state.compressed_states["indexer"], source_state.compression_tails["indexer"],
                        )):
                            torch.testing.assert_close(actual, expected_state)
                    start = end

    def test_v41_attention_slice_matches_original_layers_with_live_caches(self):
        for ratio, prefill in ((1, 1), (1, 5), (2, 1), (2, 5)):
            with self.subTest(ratio=ratio, prefill=prefill):
                self.check_v41_slice(ratio, prefill)

    def check_v41_slice(self, ratio, prefill):
        methods = [
            (("Attention", name), f"attention_{name}")
            for name in ("forward", "_window_kv", "_compress_kv", "_compress_topk_idxs")
        ] + [(("Compressor", "forward"), "compressor"), (("Indexer", "forward"), "indexer"),
             (("RMSNorm", "forward"), "rms")]
        source = checked_extract(V41, ["apply_rotary_emb", "get_window_topk_idxs", "select_candidate_blocks"],
                                 methods)
        shared = SimpleNamespace(candidates=None)
        source.update(shared_attn=shared, fp4_act_quant=lambda *a, **kw: None,
                      act_quant=lambda *a: None, fp4_block_size=32, fp8_block_size=128,
                      scale_fmt=None, scale_dtype=None, world_size=1)

        def kernel(q, kv, sink, ids, scale):
            outputs = []
            for row in range(q.shape[0]):
                for token in range(q.shape[1]):
                    selected = kv[row, ids[row, token][ids[row, token] >= 0].long()]
                    logits = (q[row, token] @ selected.t()) * scale
                    probabilities = torch.cat((logits, sink[:, None]), dim=-1).softmax(-1)[..., :-1]
                    outputs.append(probabilities @ selected)
            return torch.stack(outputs).reshape_as(q)

        source["sparse_attn"] = kernel
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(812)
            model = V41AttentionSlice(12, 4, 8, 6, 2, 5, 3, ratio, 3, 8, 1, 1, 1).eval()
            original = copy.deepcopy(model)
            x = torch.randn(2, 10, 12)
        angles = torch.arange(x.shape[1]).float()[:, None] * torch.tensor([.2, .43])
        freqs = torch.polar(torch.ones_like(angles), angles)
        factors = torch.cat((angles, angles), dim=-1).unsqueeze(0).expand(2, -1, -1)

        def norm(module):
            view = SimpleNamespace(weight=module.weight, eps=module.eps)
            return lambda value: source["rms"](view, value)

        compressor = SimpleNamespace(compress_ratio=ratio, norm=norm(original.compressor.norm),
                                     wkv=original.compressor.wkv, wgate=original.compressor.wgate,
                                     kv_state=torch.zeros(2, ratio, 8), score_state=torch.zeros(2, ratio, 8))
        seen = {}

        def bind(method, obj):
            return lambda *args: source[method](obj, *args)

        def make_view(layer, main):
            idx = None
            if layer < 2:
                scorer = original.indexers[layer]
                index_view = SimpleNamespace(
                    freqs_cis=None, owns_k=layer == 0, compress_ratio=ratio, rope_head_dim=4,
                    n_local_heads=3, n_heads=3, index_head_dim=8, softmax_scale=8**-.5,
                    index_topk=1, is_candidate_source=layer == 0, uses_candidates=layer == 1,
                    candidate_topk_blocks=1, candidate_block_size=1, wq_b=scorer.q_proj,
                    weights_proj=scorer.weights_proj, wk=original.index_key.wk,
                    k_norm=norm(original.index_key.norm), k_cache=torch.zeros(2, x.shape[1] // ratio, 8),
                )

                def idx(*args):
                    result = source["indexer"](index_view, *args)
                    offset = args[-1]
                    seen[layer] = torch.where(result >= 0, result - offset, result)
                    return result

                idx.freqs_cis = freqs
                index_view.freqs_cis = freqs
            view = SimpleNamespace(
                wq_a=main.wq_a, q_norm=norm(main.q_norm), wq_b=main.wq_b,
                wkv=main.wkv, kv_norm=norm(main.kv_norm), wo_b=main.output.wo_b,
                wo_a=SimpleNamespace(weight=main.output.wo_a.reshape(10, 16)),
                n_local_heads=4, n_local_groups=2, o_lora_rank=5, head_dim=8,
                rope_head_dim=4, window_size=3, compress_ratio=ratio, freqs_cis=freqs,
                softmax_scale=8**-.5, attn_sink=main.core.sink, window_kv_cache=torch.zeros(2, 3, 8),
                compress_kv_cache=torch.zeros(2, x.shape[1] // ratio, 8), is_kv_source=layer == 0,
                is_index_source=layer < 2, compressor=bind("compressor", compressor), indexer=idx,
            )
            for method in ("_window_kv", "_compress_kv", "_compress_topk_idxs"):
                setattr(view, method, bind(f"attention_{method}", view))
            return view

        views = [make_view(layer, main) for layer, main in enumerate(original.attention)]
        from unittest.mock import patch
        state, has_filtered = None, False
        with torch.no_grad():
            for pos in (0, *range(prefill, x.shape[1])):
                end = prefill if pos == 0 else pos + 1
                prior = state
                actual, state, selected = model(x[:, pos:end], factors.cos(), factors.sin(), state)
                expected = x[:, pos:end]
                for view in views:
                    expected = source["attention_forward"](view, expected, pos)
                torch.testing.assert_close(actual, expected, atol=2e-5, rtol=3e-5)
                groups, remainder = divmod(end, ratio)
                if state.compressor is not None:
                    torch.testing.assert_close(state.compressor.tail_value, compressor.kv_state[:, :remainder])
                    torch.testing.assert_close(state.compressor.tail_score, compressor.score_state[:, :remainder])
                if not groups:
                    self.assertIsNone(selected.candidates)
                    self.assertEqual(selected.reindex_ids.shape[-1], 0)
                    continue
                torch.testing.assert_close(state.global_kv, shared.compress_kv[:, :groups])
                torch.testing.assert_close(state.index_key, shared.index_k[:, :groups])
                torch.testing.assert_close(selected.candidates, shared.candidates)
                torch.testing.assert_close(selected.full_ids, seen[0])
                torch.testing.assert_close(selected.reindex_ids, seen[1])
                # Recover chronological order from the source ring.
                length = min(end, 3)
                ring_ids = torch.arange(end - length, end) % 3
                for window, view in zip(state.windows, views):
                    torch.testing.assert_close(window, view.window_kv_cache[:, ring_ids])
                if groups > 1:
                    selected_mask = selected.candidates
                    self.assertTrue((~selected_mask).any())
                    with patch("llm_architecture_diagrams.reference.deepseek_v41_attention.select_candidate_blocks",
                               return_value=torch.ones_like(selected_mask)):
                        _, _, control = model(x[:, pos:end], factors.cos(), factors.sin(), prior)
                    has_filtered |= not torch.equal(selected.reindex_ids, control.reindex_ids)
        self.assertTrue(has_filtered)

    def test_v41_rejects_a_truncated_backbone_schedule(self):
        path = ROOT / "data/models/deepseek_v4_1_flash/config.json"
        config = json.loads(path.read_text())["text_config"]
        config["compress_ratios"] = config["compress_ratios"][:25]
        with self.assertRaisesRegex(ValueError, "cover the text backbone"):
            compressed_attention_plan(config)

    def test_v41_shared_plan_matches_source_forward(self):
        config_path = ROOT / "data/models/deepseek_v4_1_flash/config.json"
        config = json.loads(config_path.read_text())["text_config"]
        methods = [(("Attention", name), name) for name in ("_compress_kv", "_compress_topk_idxs")]
        source = checked_extract(V41, methods=methods)
        source["apply_rotary_emb"] = lambda *args: None
        source["fp4_act_quant"] = lambda *args, **kwargs: None
        source["shared_attn"] = SimpleNamespace()
        config_sources = set(config["kv_source_layer_ids"])
        index_sources = set(config["index_source_layer_ids"])

        for phase, start_pos in (("prefill", 0), ("decode", 1)):
            with self.subTest(phase=phase):
                x = torch.zeros(1, 2 if phase == "prefill" else 1, 1)
                plan = compressed_attention_plan(config, phase)
                self.assertEqual((plan.parameter_layers, plan.execution_layers), (40, 40))
                self.assertEqual(len([s for s in plan.slots if s.lifetime == "sequence"]), 8)
                self.assertEqual(len([s for s in plan.slots if s.lifetime == "step"]), 9)

                for layer, step in enumerate(plan.steps):
                    ratio = config["compress_ratios"][layer]
                    if not ratio:
                        self.assertEqual((step.reads, step.writes), ((), ()))
                        continue
                    bank = torch.full((1, 2, 1), -1.0)
                    old_groups = start_pos // ratio
                    new_groups = (start_pos + x.shape[1]) // ratio - old_groups
                    bank[:, :old_groups] = layer
                    owner = SimpleNamespace(
                        compress_ratio=ratio, compress_kv_cache=bank,
                        is_kv_source=layer in config_sources, is_index_source=layer in index_sources,
                        freqs_cis=torch.zeros(2, 1), rope_head_dim=1,
                        compressor=lambda *_: torch.full((1, new_groups, 1), float(layer)),
                    )

                    # The indexer fixture identifies the layer which produced its IDs.
                    def indexer(*_):
                        return torch.tensor([[[layer]]], dtype=torch.int32)

                    indexer.freqs_cis = None
                    owner.indexer = indexer
                    owner._compress_topk_idxs = lambda *args: source["_compress_topk_idxs"](owner, *args)
                    kv, ids = source["_compress_kv"](owner, x, x, start_pos, 0)

                    reads_and_writes = step.reads + step.writes
                    kv_name, = {slot for slot in reads_and_writes if slot.endswith(".global_kv")}
                    ids_name, = {slot for slot in reads_and_writes if slot.endswith(".topk_ids")}
                    self.assertTrue((kv == int(kv_name.split(".")[0].removeprefix("layer_"))).all())
                    self.assertEqual(ids.item(), int(ids_name.split(".")[0].removeprefix("layer_")))

                self.assertIn("layer_20.candidate_mask", plan.steps[24].reads)
                self.assertIn("layer_20.index_k", plan.steps[24].reads)
                self.assertNotIn("layer_20.candidate_mask", plan.steps[25].reads)
                self.assertIn("layer_24.topk_ids", plan.steps[25].reads)
