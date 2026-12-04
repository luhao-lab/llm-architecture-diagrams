# Frozen-image reconstruction · v0.6

Six independent writers received only a rendered mechanism image and its tensor interface. The frozen protocol specifies seeds, shapes, source bindings, image digests and the oracle digest. Candidates are compared with extracted pinned source methods on CPU, using synthetic weights and reduced tensor sizes. The interface deliberately supplies normalized/rotated tensors where the target is a cache or index-selection subgraph.

| Mechanism | Round 1 | Round 2 | Contract |
| --- | ---: | ---: | --- |
| Gemma PLE | 0/3 | 3/3 | Packed embedding preparation and per-layer gated residual |
| Gemma KV sharing | 3/3 | 3/3 | Q-only consumer with shared K/V |
| MiMo attention sink | 3/3 | 3/3 | Asymmetric QK/V, sink denominator and outputs |
| Mistral indexer | 3/3 | 3/3 | Packed/padded rank masking and physical ID mapping |
| Mistral latent reuse | 3/3 | 3/3 | Independent projections and per-head position scaling |
| MiniMax block indexer | 3/3 | 3/3 | Physical block selection and causal token IDs |
| **Total** | **15/18** | **18/18** | |

Round 1 PLE reconstruction used exact GELU. The pinned configuration specifies `gelu_pytorch_tanh`. The second round changed the PLE graph and its figure explanation to identify tanh GELU, then used a new isolated writer. A redundant edge label in the Mistral MLA figure was also removed to clear a text overlap, and a separate isolated writer reconstructed that revised image. The other four frozen images and candidates have identical hashes across rounds. All cases and the source oracle stayed unchanged; the corresponding architecture bindings reflect the revisions. The tests check output tensors, discrete selection IDs and applicable input gradients. They do not run a full-size checkpoint or measure hardware latency.

- [Round 1 frozen evidence](round1/results_round1.json) · [Protocol](round1/protocol.json)
- [Final results](results_round2.json) · [Frozen protocol](protocol.json) · [Candidate implementations](candidates/)

```bash
python -m pip install -e '.[numerical]'
llm-diagrams benchmark --suite sharing
```
