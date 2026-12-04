# Frontier mechanisms · v0.9

Five separate reconstruction threads received a frozen PNG and its tensor interface only. They wrote PyTorch CPU implementations before receiving any source or test output. Each image, candidate, source bundle, runner and fixture protocol is bound to its digest in the [protocol](protocol.json) and [result](results_round1.json).

| Image | Scope | Cases |
| --- | --- | --- |
| Kimi Linear router | Corrected-score Top-K, normalization and top-1 exception | 3/3 |
| Kimi Linear NoPE MLA | Direct query, shared unrotated key tail, latent gain, expanded cache, prefill/decode, input gradients | 3/3 |
| SenseNova Loop mHC | FP32 normalization, pre/post gates, row-then-column log Sinkhorn, stream orientation and input gradients | 3/3 |
| DeepSeek V4 KV compressor | Overlap and non-overlap, first group, partial prefill, continuation, completed-slot and live-state parity | 3/3 |
| DeepSeek V4 MoE | Hash versus learned Top-K, clipping, original-score weights and shared expert | 3/3 |

**15/15** in the first round. DeepSeek Flash and Pro cases use their own pinned sources. All fixtures use small synthetic tensors. The compressor receives preprojected values and logits and isolates pooling and cache continuation before RMSNorm, RoPE and quantization. Router and dispatch paths are inference-only. These checks do not validate full-layer execution with checkpoint weights, distributed collectives, QAT kernels, training or performance. The reconstruction writers noted the supplied MLA mask must encode causality, the mHC branch return is the core input, and tied Top-K ordering is unspecified; none of the tested comparisons require a particular tie-breaking rule.

Reproduce with `llm-diagrams benchmark --suite frontier`.
