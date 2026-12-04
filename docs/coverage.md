# Source-backed coverage

The December 4, 2026 overview cohort is recorded in [coverage_audit.json](../data/coverage_audit.json). Of the original 43 overviews, 39 fixed source references were retrieved and parsed. 31 model records now specify a checked-in Apache-licensed implementation snapshot. Eight additional implementations have fixed URLs and observed digests and remain reference-only pending license confirmation. Four have no located model-specific forward in the reviewed material.

## Upgraded text backbones

| Model | Reviewed architecture distinction |
| --- | --- |
| Olmicro 2.7B | Separate Q/K/V convolution histories, beta = 2 sigmoid(b), per-head GQA gate and no RoPE |
| Granite 4.1 30B | Configured attention scale, embedding/residual/logit multipliers |
| Seed-OSS 36B | 80 query and 8 KV heads, SwiGLU and training-only residual dropout |
| Trinity Large | Local RoPE/global NoPE, independent attention gate, bias-corrected expert selection |
| Muse Glimmer | Q/K normalization and scale, layer-specific RoPE, separate attention gate, centered RMSNorm |
| LFM3 1.7B | Exact conv/local/global schedule, per-head attention gate, gated causal convolution |
| Gemma4 31B and 12B | Distinct local/global head geometry, shared raw global K/V projection, independent normalized K/V cache, GeGLU |
| Command A+ | Parallel attention and MoE on a normalized input, selected-logit sigmoid routing and averaged shared output |

All nine have real reduced source-parity tests. Three also have independent diagram-only code reconstruction from frozen mechanism images. See [source parity](../benchmarks/expanded/report.json) and [image-only protocol](../benchmarks/diagram_to_code/expanded/protocol.json). The source-parity tests read pinned forward code; the clean-room candidate writers received only rendered diagrams and a tensor interface. These scope differences are recorded in the results.

## Second coverage cohort · v0.5

| Model | Reviewed architecture distinction |
| --- | --- |
| Mistral Small 4 | Cache normalized KV latent and rotated shared K; expand K/V after cache and scale Q by position |
| Llama 4 Maverick | 36 chunked RoPE layers and 12 global NoPE layers; 24 dense and 24 input-gated MoE layers |
| Gemma 4 26B-A4B | Separate dense GeGLU and routed GeGLU pre/post norms; per-expert learned routing gain |
| Amazon Ergo | Learned feature gains with unit squared sum, fused QKV, local/global GQA, squared-ReLU experts |
| Nemotron 3.5 Lightning | Exact 52-block sequence with non-latent ReLU² MoE |
| Nemotron 3 Ultra | 108 blocks, shared full-width expert and routed 2,048-dimensional latent experts |
| Nemotron 3.5 Super-VL | 88 text blocks, nested exact LLM config and 1,024-dimensional routed expert space |

The five frozen mechanism images are evaluated against pinned forward methods.
The [second round](../benchmarks/diagram_to_code/advanced/results_round2.json) passes 16/16 reduced cases, and the first-round evidence is retained in the [evaluation directory](../benchmarks/diagram_to_code/advanced/README.md).
Supplemental pinned configuration classes establish derived layer schedules and
config aliases. The reviewed cache implementation is linked with its observed digest.

## Third coverage cohort · v0.6

| Model | Reviewed architecture distinction |
| --- | --- |
| Gemma 4 E4B | 24 KV-producing layers, 18 Q-only consumers; packed per-layer token and context embeddings, tanh-GELU residual injection |
| MiMo V2.6 Pro / Flash | 192-dimensional Q/K and 128-dimensional V, value scaling before cache, sliding attention sink; Flash uses different local and global KV group counts |
| Mistral Large 4 | 54 RoPE and 9 NoPE latent producers; 9 NoPE latent consumers with their own K/V expansion; 44 index producers, 28 index consumers |
| MiniMax M3 / M3.1 Flash | Per-KV-group block-max indexing, prioritized local block, padding-aware physical token IDs; 57 / 60 indexed layers, clipped SwiGLU MoE |

The [frozen-image reconstruction](../benchmarks/diagram_to_code/sharing/README.md) improved from 15/18 to 18/18 after making the PLE GELU approximation explicit. Pinned forward methods are evaluated on reduced tensors, with input gradients where differentiable. The MiMo router in the pinned implementation rejects training mode, so its training page describes logical forward estimates. The scope excludes multimodal encoders, auxiliary prediction heads and hardware kernels.

## Fourth coverage cohort · v0.7

| Model | Reviewed architecture distinction |
| --- | --- |
| Inkling 2 Mini | 6 Prelude + 12 shared core × 3 passes + 6 Coda; reset each pass, four learned depth messages per core layer, 48 independent KV/short-convolution slots |
| Inkling 2 Small | 48 independent decoder layers; six-layer Attention Residual blocks, learned relative position profiles and input-projected sinks, dynamic K/V convolution in global layers |
| GLM-5.3-Flash | 34 KDA layers, 11 compressed DSA NoPE MLA layers; 90 independent mHC wrappers, per-coordinate forgetting, 4-token learned index groups with unfinished-tail selection |

The [frozen reconstruction](../benchmarks/diagram_to_code/recurrent/README.md) evaluates source-extracted mechanisms on reduced CPU tensors with independent writers. Model execution schedules now distinguish the parameter layer order and actual visits; separate execution slots handle the loop's persistent cache and convolution state. Pinned configuration and cache classes establish the legacy layer type mapping, fixed convolution storage and incomplete compressed index candidates. The GLM indexer is explicitly no-grad in the reviewed forward. The source scope is the text backbone and excludes multimodal encoders and auxiliary training heads.

The remaining 18 overview models retain their declared coverage. Five have both an exact configuration and a checked-in source snapshot, one has a snapshot but lacks the exact configuration, eleven have an exact configuration without a checked-in source, and one lacks both. A downloaded file establishes source identity; an upgrade requires review of the architecture and operator contracts.

## Visual review

```bash
llm-diagrams review --models olmicro_2_7b gemma4_31b lfm3_1_7b
```

The command writes candidate images, geometry and raster metrics, plus a reproducible report. An independently configured visual model can be supplied through the existing provider interface with `--review-command` and `--require-vision`. Example with an installed Ollama vision model:

```bash
llm-diagrams review --models olmicro_2_7b \
  --review-command '["python","-m","llm_architecture_diagrams.analysis.provider","review","--backend","ollama","--model","YOUR_VISION_MODEL"]' \
  --require-vision
```

The checked-in visual report records geometry and raster review. A separate [independent image-only critique](../benchmarks/visual/expanded_review/README.md) guided two revisions and a final Command A+ residual correction. External provider evaluation requires a configured model endpoint; strict mode reports failure if that reviewer cannot return a valid judgment.

## Logical state scenario

Full atlas pages expose an interactive state calculation. Vary prompt length, batch and activation precision. The values reproduce the declared decode calculations in the Python execution model; fixed, windowed and growing states follow their respective shape contracts. The browser arithmetic is tested against the Python implementation across hybrid, recurrent, GQA and sparse attention fixtures. This estimate includes declared logical state, not physical allocator overhead or measured device memory.
