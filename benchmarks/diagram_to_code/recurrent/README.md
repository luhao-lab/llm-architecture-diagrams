# Frozen-image reconstruction · v0.7

Six independent writers received only a frozen mechanism image and its tensor interface. The protocol binds the image, reduced tensor cases, seeds, source, configuration, architecture and oracle. The source oracle extracts pinned forward functions and excludes hardware-specific decorators. All fixtures use small CPU tensors and synthetic weights. The loop fixture supplies deterministic layer and message callbacks to isolate scheduling, bank resets and cache-slot allocation. The mHC fixture similarly supplies a deterministic core function.

| Mechanism | Round 1 | Round 2 | Checked outputs |
| --- | ---: | ---: | --- |
| Inkling message gate | 3/3 | 3/3 | Output and input gradients |
| Inkling Block Attention Residual | 3/3 | 3/3 | Empty bank, 1/3 queries and input gradients across both variants |
| Inkling loop schedule | 3/3 | 3/3 | Two/three/four passes, reset, output, input gradients and cache slots |
| GLM KDA | 3/3 | 3/3 | Forget gate, recurrent state, output, gradients and split continuation |
| GLM mHC | 3/3 | 3/3 | Collapse, post gates, residual matrix, update and gradients |
| GLM compressed DSA indexer | 1/3 | 3/3 | Padding, packed sequence, continuation, selected IDs, complete pooled keys and raw tail |
| **Total** | **16/18** | **18/18** | |

The first indexer reconstruction misinterpreted one-dimensional packed cumulative masks as sequence boundaries and retained previous-query visibility at padding positions. The revised mechanism image spells out the cumulative count increment, packed start, integer group bounds, Top-K expansion and tail rank mapping. A fresh isolated writer reconstructed the revised image and all three cases passed. The other five images and candidates retained identical hashes. The final overview groups compact the presentation while leaving the frozen full mechanism images unchanged.

Scope: reduced FP32 forward/reference tests, conditional gradient checks and logical cache behavior. Checkpoint inference, low-precision equivalence and hardware kernels require further measurements. Tests for the indexer compare physical IDs, complete pooled groups and raw tail; inactive pooled slots can differ without changing the logical selection.

- [First round](round1/results_round1.json) · [Frozen first-round protocol](round1/protocol.json)
- [Final results](results_round2.json) · [Final protocol](protocol.json) · [Independent candidate implementations](candidates/)

```bash
python -m pip install -e '.[numerical]'
llm-diagrams benchmark --suite recurrent
```
