# Source-backed coverage

The December 4, 2026 overview cohort is recorded in [coverage_audit.json](../data/coverage_audit.json). Of the original 43 overviews, 41 model records have fixed MIT or Apache-2.0 implementations. Two still lack a matched model-specific forward. One snapshotted implementation has an unavailable official config (Muse Spark Open).

## What a full source-backed atlas covers

A full source-backed atlas is a reviewed representation of the **text-backbone forward pass** at a fixed checkpoint and source revision. It has five parts.

| Part | Acceptance |
| --- | --- |
| Main dataflow | Token IDs to logits, actual layer order and repetition, normalization, residual paths, parameter sharing |
| Key mechanisms | Architecture-defining operations, projections, gates, branches and their tensor contracts |
| Execution | Training, prefill and decode boundaries; persistent KV/recurrent/conv state and modeled logical arithmetic |
| Evidence | Exact configuration or explicitly identified adapted snapshot, fixed forward source and source-linked claims |
| Validation | Reproducible graph and configuration checks; independently reconstructed or reduced numerical results wherever those checks have actually been run |

The atlas excludes checkpoint weights, multimodal encoders outside the declared text scope, auxiliary prediction heads, hardware-specific kernels and unmeasured serving performance. Architecture coverage and numerical/runtime validation are distinct. A full atlas may have untested mechanisms and unknown costs. An overview has limited evidence or an incomplete forward contract. Promotion requires a verified source-specific architecture, reproducible artifacts and successful structural validation.

**完整源码图册**指针对固定模型配置和源码版本审阅过的文本主干 Forward 图册，包含模型主干、关键机制的张量数据流、训练及推理的状态契约、逻辑计算量和源码证据。数值测试单独记录实际通过的场景。硬件优化、端到端实测性能和明确排除的多模态或辅助分支在声明的覆盖范围之外。架构概览在证据和 Forward 契约通过验收后才升级。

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

The v0.8 cohort completed the five remaining exact-config candidates with checked-in forward snapshots at that release. The v0.9 cohort subsequently recovered five additional source snapshots. A downloaded file establishes source identity; an upgrade requires review of the architecture and operator contracts.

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

## Fifth coverage cohort · v0.8

Five exact-config text backbones have been promoted after adapter replay, source review, geometry evaluation and independent numerical reconstruction.

| Model | Source-specific finding to preserve |
| --- | --- |
| [Ling-3.1-flash](https://huggingface.co/inclusionAI/Ling-3.1-flash/blob/c252f7838ab7192c982ec503f3a32b32bad0bd1f/modeling_bailing_moe_v3.py) | 63 KDA / 9 MLA layers. Reference attention expands K/V before its cache update. Head-wise sigmoid gate; direct KDA gate projections; group-limited sigmoid router; optional clipping after SiLU. |
| [Ling-3.2-air](https://huggingface.co/inclusionAI/Ling-3.2-air/blob/ff099487f6f57165e6fa9386ad61fddfafc78b76/modeling_bailing_moe_v3_vl.py) | 35 KDA / 7 MLA layers. Direct Q projection, unlike Flash's low-rank Q. Routed and shared clipping schedules differ. Both wrappers delegate KDA to FLA; its installed kernel revision remains unspecified. |
| [Hy4](https://github.com/huggingface/transformers/blob/a8007138aa16822b56ed839c3dfbc0e578250328/src/transformers/models/hy_v4_vl/modeling_hy_v4_vl.py) | Independent Hyper-Connection uses independent pre/post gates and adds original residual streams; separate learned final collapse. Sparse MLA stores normalized latent plus rotary K. The [configuration class](https://github.com/huggingface/transformers/blob/a8007138aa16822b56ed839c3dfbc0e578250328/src/transformers/models/hy_v4_vl/configuration_hy_v4_vl.py) sets effective expanded KV heads equal to Q heads, overriding the raw checkpoint field. Index token IDs can be shared across layers. |
| [Nemotron 3.5 Bolt](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB/blob/e0590ed2f3a564fd99725d9d891cb09deb7cc201/modeling_nemotron_h_puzzle.py) | 88 blocks with heterogeneous routed expert counts (240–496) and widths (1,536–2,560); top-9 routed experts per token. The pinned base reference cache passes the model dtype for SSM allocation despite the requested FP32 config field. |
| [Phi-4-multimodal](https://huggingface.co/microsoft/Phi-4-multimodal-instruct/blob/93f923e1a7727d1c4f446756212d9d3e8fcc5d81/modeling_phi4mm.py) | Text path: fused QKV and gate/up projections, 96 of 128 rotary dimensions, per-frequency short/long LongRoPE factors selected at 4,096 positions. Existing cached keys have their original applied rotary transform. Vision/speech adapters require a separate scope. |

The [frozen-image reconstruction](../benchmarks/diagram_to_code/variants/README.md) passes 15/15 reduced CPU cases in both rounds. The second round makes contiguous expert grouping explicit and clarifies the fused QKV slice labels. All five overview images and 18 mechanism views pass the [geometry review](../benchmarks/visual/variants_2026-12-04.json). Bolt expert arithmetic is derived from the exact block configuration. The base forward files and Apache-licensed configuration classes are checked in; additional source references with other or unconfirmed redistribution terms retain fixed URLs and observed digests.


## Sixth coverage cohort · v0.9

| Model | Reviewed architecture distinction |
| --- | --- |
| Kimi Linear | 20 KDA / 7 NoPE MLA layers and 26 MoE layers. Direct Q, expanded K/V cache with a shared unrotated K tail; the pinned router adds selection bias in place and gathers the corrected scores as weights. |
| SenseNova Loop 9B | 32 independent weight layers, 56 execution visits; 4 Prelude / 24 shared core × 2 / 4 Coda. The core has two mHC wrappers per physical layer, with separate cache slots per visit. |
| DeepSeek V4 Flash | 43 layers: 2 sliding-only, 21 CSA (ratio 4), 20 HCA (ratio 128). One shared K/V vector per raw or compressed slot; independent compressed index key bank. |
| DeepSeek V4 Pro | 61 layers: 30 CSA, 31 HCA. First three FFNs use token-ID hash routing, later layers use learned Top-K; independent grouped output projections and clipped SwiGLU. |

The [frozen-image reconstruction](../benchmarks/diagram_to_code/frontier/README.md) passes 15/15 CPU cases on five mechanisms, covering gate correction, expanded cache and gradient parity, mHC stream orientation and gradients, incremental compressed-slot state, and hash/learned routing. The [geometry report](../benchmarks/visual/frontier_2026-12-05.json) records the rendered-view checks. Kimi and DeepSeek's reviewed inference forwards do not establish a training implementation. DeepSeek logical storage counts completed slots and fixed pooling tails, excluding physical preallocation and quantization overhead.

## Seventh coverage cohort · v0.10

[DeepSeek V4.1 Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/inference/model.py) is promoted with exact text configuration and four pinned source files. Its architecture is reviewed against the reference, with the [official V4.1 model overview](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/db668511de6a0c67975fcb9e07787b8d9a2ada63/README.md) for the production context.

| Mechanism | Reviewed distinction |
| --- | --- |
| CED and CSA2 | 20 encoder + 20 decoder; 2 SWA / 4 Full / 4 Reindex / 30 Reuse. Four global KV and index K owners (zero-based L2,8,14,20). Every layer owns its local ring. |
| Global compression | Ratio 2 pools disjoint token pairs; ratio 1 uses a single projection; index K comes from the unrotated latent before main global KV RoPE. |
| Hierarchical index | Eight index sources; decoder L20 publishes block candidates and later Reindex sources use them. Pinned reference forms dense scores before masking. |
| Single-Pass mHC | One-hot initial pre-gate; current sublayer consumes prior pre and supplies the next. Final collapse uses last FFN pre. |
| Engram | Two tables (196.61385B row elements) at L1 and L14; 24 row IDs per token per memory layer, independent stream keys, shared value. Image/dead history prevents n-grams crossing masked positions. |
| MoE | All 40 layers use learned √softplus Top-6 with correction bias for expert selection only, clipped SwiGLU, one shared expert. |

The official overview reports 8B/16B active prefill/decode and 890 bytes global KV per token. The pinned simple reference executes all 40 layers for both stages. The reported packed global footprint follows from 3 ratio-2 plus 1 ratio-1 bank: `(3/2 + 1) × [(512/2 + 512/16) + (128/2 + 128/32)] = 890` bytes/token, using packed FP4 values with one-byte scales. The atlas's activation-width logical storage is separate, as are local SWA rings, runtime preallocation, Engram ID history and actual device memory. The released reference simulates quantization and does not establish the production CED replay throughput.

The [five clean-room reconstruction tasks](../benchmarks/diagram_to_code/v41/README.md) pass 15/15 after clarifying Engram mask polarity (first-round 12/15). The [geometry report](../benchmarks/visual/v41_2026-12-05.json) covers the revised overview. The scope excludes the training implementation, vision and DSpark drafting path.

## Eighth coverage cohort · v0.11

[ERNIE 5.5 Flash-Base](../data/models/ernie_5_5_flash/) is promoted using the official [Baidu vLLM-ERNIE plugin](https://github.com/baidu/vLLM-ERNIE/tree/ba322a5634f91d3e6f96ae711df72ddaf3c38b6e) and its declared vLLM 0.32.0 dependency, pinned at `5df63a7203cdb9328d824a27b682e77c7b9928be`. The checkpoint config is exact; the [official model page](https://ernie.baidu.com/release/ernie-5-5-flash-base/) reports 128K training context and 1M inference context. The 43-layer NVIDIA text target runs 37 C128 HCA and six DSA layers (zero-based 7,14,21,28,35,42). The trailing MTP ratio is excluded. Distinct KV and index caches are owned by each DSA layer; two reusable Top-K work buffers are not shared attention information. HCA has no learned indexer. The absorbed sparse MLA cache stores 512 normalized latent dimensions plus 64 RoPE dimensions per token. Virtual Head Attention (VHA) and a sigmoid output gate follow both attention branches. Each of 42 MoE layers uses two full-hidden sigmoid routers, original-score normalized Top-10 weights with expert-specific scale, routed 2048-dimensional experts, one full-hidden shared expert, and SiTU-GLU. A learned final HC head follows 86 independent mHC wrappers.

The [six targeted regression checks](../tests/test_ernie55.py) passed locally, including CPU extraction of the exact router and SiTU methods and a reduced mathematical MLA/VHA equivalence. These are source/semantic checks, not independently reconstructed image-only tests or GPU benchmarks. The [render review](../benchmarks/visual/ernie55_2026-12-05.json) passed geometry checks. Training backward, MTP, concrete serving allocations and actual throughput remain unverified.

Remaining original overviews (7):

| Evidence gap | Models |
| --- | --- |
| Exact config, Apache-2.0 model-specific forward now pinned; inherited forward review pending | [HY4 Flash](https://github.com/vllm-project/vllm/blob/c1c04896c1aa7db80c5c6d6872fdcedfa1b3a7f2/vllm/models/hy_v4_flash/nvidia/model.py), [Kimi K3](https://github.com/vllm-project/vllm/blob/c1c04896c1aa7db80c5c6d6872fdcedfa1b3a7f2/vllm/models/kimi_k3/nvidia/model.py), [Kimi K3.1](https://github.com/vllm-project/vllm/blob/c1c04896c1aa7db80c5c6d6872fdcedfa1b3a7f2/vllm/models/kimi_k3/nvidia/dsa.py), [Step 5 Preview](https://github.com/vllm-project/vllm/blob/c1c04896c1aa7db80c5c6d6872fdcedfa1b3a7f2/vllm/models/step5/nvidia/model.py) |
| Source available, exact official config gated; third-party MLX export is not an exact official snapshot | Muse Spark Open |
| Both model-specific config and forward unavailable in reviewed official sources | MiniMax M4 |
| Exact config, no confirmed matching forward; SGLang has related LongCat Flash source and config alias | LongCat 2.5 |

The candidate vLLM sources are independently licensed Apache-2.0 files. This resolves the source retrieval and redistribution bottlenecks for four model records. Original K3 and StepFun model-specific reference identities remain in the intake audit. The [SGLang LongCat parser](https://github.com/sgl-project/sglang/blob/a75edb3f140162849602fef387507b17949d0264/python/sglang/srt/hf_transformers/config.py) recognizes `LongcatCausalLM`, but exact LongCat 2.5 operator compatibility remains unconfirmed. [MLX Muse Spark export](https://huggingface.co/mlx-community/Muse-Spark-Open-816B-A42B-3bit/blob/main/config.json) is a related third-party reference only. Continue the source-specific review before promoting those four overviews.
