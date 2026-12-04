# DeepSeek V4.1-Flash-1017 frozen-image reconstruction

Five independently isolated writers received only a PNG and tensor interface. The initial fixture protocol and runner were frozen before candidates were written. Comparisons execute pinned forward methods on synthetic CPU tensors, with the mHC GPU kernel replaced by its documented scalar arithmetic. Hashing receives precomputed parameters; indexer and compressor receive preprojected floating tensors; Engram receives predequantized table rows. This exercises the mathematical contract, excluding hardware kernels and model weights.

| Mechanism | First | Revised | Coverage |
| --- | ---: | ---: | --- |
| Engram n-gram lookup | 1/3 | 3/3 | Multi-layer prime buckets, prefix and autoregressive continuation, masked boundary |
| Engram gated write | 2/3 | 3/3 | Per-stream RMS dot, signed square root, shared value, input gradients |
| Single-Pass mHC | 3/3 | 3/3 | Prior pre-gate, attention→FFN→next pre, Sinkhorn, input gradients |
| Hierarchical indexer | 3/3 | 3/3 | Source candidate blocks, decoder Reindex, causal ratio-two encoder |
| Compressor | 3/3 | 3/3 | Ratio 2 disjoint pairs, incomplete prefix, ratio 1, normalized outputs and continuation |
| Total | 12/15 | 15/15 | |

Both initial Engram writers interpreted `mask=True` as a dead/image token because the initial figure did not specify Boolean polarity. After comparing the three failing scenarios to the pinned source, the figure explicitly defines `True` as text, `False` as image, `DEAD=-1`, padding at a boundary and zero gate. Two fresh image-only writers reconstructed the revised Engram figure. Original images, candidates and protocol remain under [round1](round1/), with both [first-round](round1/results_round1.json) and [final](results_round2.json) reports. Other mechanism images and candidates remained unchanged; the architecture binding was refreshed for the new Engram contract.

The index fixtures exercise the source checkpoint's regime in which the candidate pool can hold at least Top-K reachable positions. They do not establish behavior for arbitrary underfilled candidate budgets or tie order. Source arithmetic uses dense scores before masking. Reproduce with `llm-diagrams benchmark --suite v41`.
