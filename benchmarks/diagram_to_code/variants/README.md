# Frozen-image reconstruction · v0.8

Five independent writers received only the frozen mechanism image and a tensor interface. The reduced CPU oracle extracts pinned reference methods with optional hardware decorators removed. The MLA fixture supplies the source's rotary callback to isolate the projected Q/K/V, head gate and expanded cache contract. The iHC fixture supplies a deterministic core callback to isolate the residual and final head. Each protocol binds the source, configuration, architecture, image, oracle and candidate hashes.

| Mechanism | Round 1 | Round 2 | Checked outputs |
| --- | ---: | ---: | --- |
| Hy4 Independent Hyper-Connection | 3/3 | 3/3 | Collapsed streams, post gates, residual update, final hyper-head and gradients |
| Ling group-limited clipped SwiGLU MoE | 3/3 | 3/3 | Routing IDs, weights, routed/shared clipping, Top-1 and gradients |
| Ling head-gated MLA | 3/3 | 3/3 | Low-rank/direct Q, expanded K/V, cached decode and gradients |
| Bolt heterogeneous latent MoE | 3/3 | 3/3 | Different expert numbers/widths, latent input/output, ReLU², shared branch and gradients |
| Phi partial LongRoPE | 3/3 | 3/3 | Short/long threshold, explicit length, frequency/amplitude output, unchanged tail and gradients |
| **Total** | **15/15** | **15/15** | |

The first round passed. Writers identified an ambiguity about contiguous expert grouping, so the Ling MoE image specifies the partition and FP32 router. Visual review also clarified Phi's fused projection slices and added exact FFN tensor edges. Two fresh isolated writers reconstructed the revised images. The other three images and candidates retained identical hashes, and all fixtures were rebound to the current model identities.

The test suite also verifies Bolt's exact per-layer weight count and per-token active arithmetic against each checkpoint block, cache placement and dtype declarations, exact schedules and complete mechanism geometry. These are reduced mathematical reference tests. Checkpoint execution, low-precision rounding, optimized kernels and visual/audio paths require separate validation. The Ling KDA layer calls an external FLA kernel whose installed revision is unspecified. The MLA oracle supplies each variant's own rotary function because the two pinned source implementations differ in output layout.

- [First-round archive](round1/) · [Final protocol](protocol.json) · [Final results](results_round2.json) · [Candidates](candidates/)

```bash
python -m pip install -e '.[numerical]'
llm-diagrams benchmark --suite variants
```
