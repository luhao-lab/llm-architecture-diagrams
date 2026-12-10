"""Source parity for QSA token selection and V4.1 inter-layer state ownership."""

import json
from types import SimpleNamespace
import unittest

from test_reference_attention_extended import HAS_TORCH, ROOT, V41, checked_extract

if HAS_TORCH:
    import torch

    from llm_architecture_diagrams.reference.deepseek_v41_state import compressed_attention_plan
    from llm_architecture_diagrams.reference.qsa import select_qsa_tokens
    from llm_architecture_diagrams.reference.sparse_attention import topk_additive_mask


QWEN4 = (
    "data/upstream/sources/c9631783e2a1ed97/modeling_qwen4_moe.py",
    "c9631783e2a1ed9719a325a7a681f19b4e53b3763eaf943bc18d40e5ee0ed164",
)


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
