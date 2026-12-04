# Changelog

## 0.11.0 — 2026-12-05

- Promote ERNIE 5.5 Flash-Base: 69 full atlases, seven overviews, and 1,273 matched configuration facts. Pin the official Baidu NVIDIA forward and its declared vLLM 0.32.0 dependency.
- Model 37 C128 HCA and six DSA target layers, Q-latent output gate and VHA, per-layer latent/index cache, 86 mHC wrappers, double-router latent MoE and SiTU-GLU.
- Verify cache ownership and boundaries at lengths 127/128/129/256, logical arithmetic, mechanism geometry, exact source-extracted CPU router/SiTU and a reduced MLA/VHA equivalence.
- Recover model-specific Apache-2.0 vLLM snapshots for Hy4 Flash, Kimi K3/K3.1 and Step 5. Keep overview status until their inherited forward paths are reviewed.

## 0.10.0 — 2026-12-05

- Promote DeepSeek V4.1 Flash-1017; 68 full source-backed atlases, eight overviews, and 1,232 matched configuration facts.
- Resolve 40 independent local KV rings, four Full-mode global KV/index K owners, four additional Reindex sources, 30 Reuse layers, and the hierarchical candidate mask. Include distinct ratio-one and ratio-two compressor costs.
- Model Single-Pass mHC's previous-sublayer pre-gate and final collapse, Engram's boundary-aware compressed-token history, prime-bucket hash and gated residual write, and all-layer learned MoE routing.
- Separate the pinned 40-layer inference reference from the reported CED optimized prefill and bounded replay policy. Keep logical slot counts separate from packed FP4 storage.
- Independently reconstruct five mechanism contracts: 12/15 first-round cases, 15/15 after explicitly adding Engram mask polarity and dead-token semantics to the diagram.
- Pin eight official Baidu vLLM-ERNIE Python snapshots and the Apache-2.0 notice for the following ERNIE 5.5 Flash coverage work.

## 0.9.0 — 2026-12-05

- Promote Kimi Linear, SenseNova Loop 9B and DeepSeek V4 Flash/Pro; 67 full atlases, nine overviews, and 1,194 matched configuration facts.
- Pin MIT and Apache-2.0 upstream license evidence, additional configuration and kernel source, and bind supplemental source identities to the architecture and numerical reports.
- Distinguish expanded NoPE MLA cache, corrected-score Kimi routing, shared-loop execution versus parameter depth, mHC core-only scope, shared K=V vectors, overlapping featurewise KV compression, sparse compressed-slot indexing, groupwise output projection, and hash versus learned routing.
- Count logical complete compressed slots, independent indexer banks and fixed FP32 pooling tails; document inference-only forward and last-token logits for DeepSeek V4.
- Independently reconstruct five mechanism diagrams; all 15 reduced cases pass. Retain DeepSeek V4.1 Flash as an overview while its source-specific forward remains under review.

## 0.8.0 — 2026-12-04

- Promote Hy4, Ling-3.1-flash, Ling-3.2-air, Nemotron-3.5-Bolt and Phi-4-multimodal-instruct text backbones. Coverage reaches 63 full atlases and 13 overviews with 1,082 matched configuration facts.
- Distinguish latent versus expanded K/V cache placement, head-wise and elementwise attention gating, shared DSA selection versus independent index banks, direct KDA gate projections and independent Hyper-Connection stream reads and writes.
- Represent grouped routed/shared SwiGLU clipping, exact heterogeneous latent expert geometry and source-specific SSM cache precision. Derive aggregate parameters and active per-token linear arithmetic from every block configuration.
- Correct fused QKV slice labels and partial LongRoPE frequency selection; specify fused gate/up tensor geometry.
- Freeze five new mechanism images and independently reconstruct 15 reduced CPU cases. Two iterations retain 15/15 passing cases while clarifying router grouping and projection labels.

## 0.7.0 — 2026-12-04

- Promote Inkling 2 Mini, Inkling 2 Small and GLM-5.3-Flash with exact checkpoint configuration, pinned model, configuration and cache source. Coverage reaches 58 full atlases and 18 overviews.
- Describe the 24-weight-layer / 48-visit Inkling Mini, including Prelude reset, depth-wise message retrieval, four independent message gates per core layer and independent cache slots for every execution visit.
- Model block Attention Residual with normalized keys and values, input-dependent relative bias and sink logits, static/dynamic short convolutions, softcapped SwiGLU and unpadded output vocabulary.
- Model GLM-5.3-Flash's vector-decay KDA, mHC stream mixing, NoPE MLA and learned featurewise compressed DSA. Account for incomplete pooled slots and raw tails in both Python and browser state calculations.
- Distinguish independent weight sets, actual execution depth and persistent cache slots in the canonical schedule and cost model. Add 18 frozen-image reconstruction fixtures with outputs, state, gradients and discrete indices.

## 0.6.0 — 2026-12-04

- Promote Gemma 4 E4B, MiMo V2.6 Pro and Flash, Mistral Large 4, MiniMax M3 and M3.1 Flash. Coverage reaches 55 full atlases and 21 overviews; 862 configuration facts match.
- Model Gemma PLE and full-K/V reuse, compressed MLA latent reuse with independent K/V expansion, asymmetric QK/V dimensions and the MiMo sliding attention sink, and group-specific block-max sparse indexing.
- Account for producer-only cache and projection weights, position-dependent query scaling, block-sparse causal pair counts and distinct key/value storage shapes.
- Compare six frozen mechanism images against pinned forward methods in 18 reduced CPU fixtures. First-round PLE failures identify the missing tanh GELU variant; independently reconstructed revised figures pass all 18 cases.
- Aggregate current version-bound reconstruction results across multiple modules per model.

## 0.5.0 — 2026-12-04

- Promote seven exact-config text backbones: Mistral Small 4, Llama 4 Maverick, Gemma 4 26B-A4B, Amazon Ergo, and Nemotron 3.5 Lightning, 3 Ultra and 3.5 Super-VL. Coverage is now 49 complete atlases and 27 overviews.
- Model compressed MLA history and position-dependent query scaling, input-gated MoE, parallel GeGLU/MoE, stable learned residual mixing and low-dimensional routed experts.
- Extend logical cost accounting for chunked causal attention and shared latent expert projections, and verify 737 configuration facts.
- Freeze five new mechanism images and independently reconstruct their computation. A second round resolves input-gating labels, latent-branch wiring and Ergo's saturation-sensitive residual gain, passing all 16 reduced cases.
- Publish model-specific and explicitly related-variant reconstruction evidence, with supplemental pinned configuration-source references.

## 0.4.0 — 2026-12-04

- Bind all 42 full atlases to exact normalized configuration, source and architecture identities. Rebuild 38 adapter-backed architecture specifications and pin four explicitly reviewed source specifications.
- Verify 599 matching configuration facts (485 exact-config, 114 adapted-snapshot), including direct operator dimensions and derived hybrid layer counts; fail publication on mismatches.
- Reject unsupported activation and structural variant changes before registration.
- Bind reduced source-parity and runtime reports to the tested model contract and runner. Label older reconstruction evidence as historical.
- Add six independently reconstructed CPU cases for scaled residual blocks and biased MoE routing, including output and gradient parity. Check all miniature runtime fixtures in CI.
- Select centered single-module and higher-density module-grid compositions using rendered geometry.

## 0.3.0 — 2026-12-04

- Promote nine source-reviewed text backbones, with exact configurations, fixed forward snapshots and operator-level claims.
- Audit the original 43-model overview cohort and store 31 model-specific source snapshots under their content identities.
- Extend CPU source-parity and image-only reconstruction evidence, plus pinned miniature Transformer runtime checks.
- Add batch visual-review CLI and interactive logical state capacity exploration in full model pages.

## 0.2.0 — 2026-12-04

- Package the engine under `src/llm_architecture_diagrams` with an installable `llm-diagrams` CLI.
- Organize all 76 model records, configurations, evidence and architecture specifications by model; store shared source snapshots by content identity.
- Unify single-model rendering and website publication, including configuration hashes and reviewed source claims.
- Retain exact raw configurations for compatible variant registration and validate the exported model before catalog changes.
- Separate independent numerical benchmarks, engine tests, website assets and documentation.
- Build site artifacts in `dist/` and deploy them through the verified GitHub Actions workflow.
- Add bilingual entry documentation, a contribution guide and data format reference.

## 0.1

Initial public architecture atlas with source-backed semantic graphs, progressive mechanism diagrams, vector PDF export, execution estimates, bilingual browsing, geometry checks and reduced reference benchmarks. See [historical roadmap](docs/history/ROADMAP-2026-12-04.md).
