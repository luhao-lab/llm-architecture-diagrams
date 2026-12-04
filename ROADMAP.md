# Roadmap

## Public release — v0.1

- Source-backed semantic IR, repeated layer schedules, reusable mechanism builders, three abstraction levels, deterministic SVG, uniform vector atlas PDF.
- Curated mainstream model catalog with 28 configurations over 10 families, offline rebuildable GitHub Pages gallery and model comparison.
- Source snapshot identity, geometry inspection, reduced numerical reconstruction, and miniature installed-model runtime evidence. Five additional variants serve as adapter reuse checks; genuinely novel architecture families require separate evaluation.

## Next

1. **Independent execution evidence.** Expand real operator captures to attention, expert routing and recurrent-state updates, reconcile exact pinned source revision with installed runtime, and add cross-phase/cache/gradient equivalence fixtures. Record unavailable sources and unsupported export cases.
2. **Held-out architecture generalization.** Freeze the engine and evaluation cases before reading unseen model families. Score semantic coverage separately for main, module and operator levels and compare against a manually reviewed source-backed reference.
3. **Information hierarchy.** Evaluate visual density and reader reconstruction quality jointly; improve adaptive module layouts, typography, branch routing and source navigation; keep the main path readable on mobile and in print.
4. **Mechanism reuse.** Define canonical operation contracts and versioned variants for attention, MoE, recurrence, memory, parallel streams, positional encoding and multidimensional state. Distinguish real difference from implementation fusion.
5. **Interactive exploration.** Leverage reliable tensor examples and runtime evidence for step-through calculations, parameter changes and state inspection. Preserve offline vector publication and the stable source contract.
6. **Coverage expansion.** Follow open model releases that have reviewable source and configuration. More recent family variants, multimodal encoders and MTP need source-specific evidence before claiming coverage.

## Quality review implementation (2026-12-04)

- Staged full-site publication, content fingerprints, artifact digests, catalog/directory consistency gates and automated CI checks.
- Immutable raw configuration snapshots for the admitted public configs where the reviewed digest or revision could be reconciled. Adapted snapshots and unavailable configs remain explicit. Canonical IR records configuration field matches, module evidence scope and reviewed node-level claims.
- Main-focused composition candidates and explicit MiniMax M4 lookahead and DeepSeek V4.1 encoder-derived shared K/V paths, preserving separate mechanism pages.
- An independent four-family image-to-code benchmark with a second round of GLM MoE numerical correction. See `validation/blind_multifamily*.json` for the reduced contracts and actual scores.
- Mechanism index, repository-date ordering, in-page SVG zoom and separate modeled-cost coverage labels.

Remaining work includes source-specific operator contracts for the 43 overview entries, broader node-level evidence, independently reconstructed full backbones, pinned-runtime equivalence and independent visual-model review across held-out architectures.

## Model coverage backlog (2026-12-04)

**Implementation update:** All 47 P0/P1/P2 candidates have been admitted as full atlases or explicitly scoped architecture overviews, plus a report-grounded MiniMax M4 overview. The site now contains 76 models across 27 families (33 full atlases, 43 overviews). GLM-5.4 and Qwen4-Max remain on release watch. Further work is to complete source-specific operator and execution contracts for the overview cohort.

**Initial status:** 28 published configurations from 10 catalog families. The largest concentration is Qwen (8), followed by Z.ai (4). DeepSeek, Mistral, Meta, Google, NVIDIA and MiniMax are missing important recent generations. Moonshot AI, Thinking Machines, Tencent, Xiaomi, Amazon FMR, Baidu, StepFun, SenseTime, Ai2, Meituan and inclusionAI currently have no published model pages.

The backlog prioritizes current open-weight language models and major changes to the language backbone, including multimodal backbones. The [Raschka gallery](https://sebastianraschka.com/llm-architecture-gallery/) is a discovery index. Model facts will be established with upstream cards, pinned configuration, reports and readable implementations. Repository and documentation links below are entry points, and every candidate still needs model-specific source review before a full atlas is published. Model aliases, post-training-only differences and quantization formats should share a model architecture page when the forward graph and execution contracts agree.

### P0 — current-generation coverage (20 model candidates)

The first wave targets the novel attention, recurrence and state mechanisms, followed by the remaining mainstream flagships and compact research models. If all 20 are admitted, the catalog will reach 48 configurations across 21 families. This is a target, not a claim of current coverage.

| Developer | Model | Architecture learning focus | Evidence found | Upstream entry |
| --- | --- | --- | --- | --- |
| DeepSeek | DeepSeek-V4.1-Flash-1017 | Causal encoder–decoder, encoder-derived global KV, bounded SWA replay, multimodal path and Engram where present | Implementation | [Model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) · [reference inference](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/inference/model.py) |
| DeepSeek | DeepSeek-V4-Pro | CSA/HCA, mHC, MoE; essential predecessor comparison for V4.1 | Implementation + report | [Model / report](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) · [reference inference](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/tree/main/inference) |
| Moonshot AI | Kimi-K3.1-Pro | KDA + gated DSA, Attention Residuals lineage, latent MoE, native vision | Weights + implementation lead | [Model / overview](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) · [K3 architecture](https://huggingface.co/moonshotai/Kimi-K3) · [vLLM support](https://github.com/vllm-project/vllm/blob/main/docs/models/supported_models.md) |
| Z.ai | GLM-5.3-Flash | Hybrid sparse/linear attention, mHC, native multimodal path | Implementation | [Model](https://huggingface.co/zai-org/GLM-5.3-Flash) · [Transformers](https://huggingface.co/docs/transformers/model_doc/glm5_next) |
| MiniMax | MiniMax-M3.1-Flash | MSA sparse attention throughout, MoE and DSpark draft path | Weights + implementation lead | [Model / overview](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash) · [config](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/blob/main/config.json) · [vLLM MSA](https://github.com/vllm-project/vllm/blob/main/vllm/models/minimax_m3/common/sparse_attention.py) |
| Thinking Machines | Inkling-2-Mini | Looped compute, parameter reuse and distinct execution depth | Implementation | [Model](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [config](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/config.json) · [Transformers](https://huggingface.co/docs/transformers/model_doc/inkling2_loop) |
| SenseTime | SenseNova-Loop-9B | Looped shared layers with two-stream mHC | Implementation | [Model](https://huggingface.co/sensenova/SenseNova-Loop-9B) · [official code](https://github.com/OpenSenseNova/SenseNova-Loop) |
| Tencent | Hy4 | Gated DSA and cross-layer index reuse, multimodal MoE | Implementation lead | [Model](https://huggingface.co/tencent/Hy4) · [Transformers Hy4 preview](https://huggingface.co/docs/transformers/model_doc/hy_v4) |
| Xiaomi | MiMo-V2.6-Pro-RL | Hybrid sliding/global attention, multi-modal encoders, multi-step MTP | Weights + architecture | [Model](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL) · [family](https://huggingface.co/collections/XiaomiMiMo/mimo-v26) |
| NVIDIA | Nemotron-3.5-Super-VL-120B-A12B-BF16 | Mamba-2/attention/MoE, C-RADIO vision, MTP | Weights + architecture | [Model / overview](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16) |
| Meta | Muse-Spark-Open-816B-A42B | Multimodal MoE, perception encoder, residual gating | Implementation | [Model](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B) · [Transformers](https://huggingface.co/docs/transformers/model_doc/muse_spark) |
| Mistral | Mistral-Large-4-1T-A52B | DSA, index reuse, selective NoPE, cross-layer KV reuse | Implementation | [Model](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B) · [Transformers](https://huggingface.co/docs/transformers/model_doc/mistral_large4) |
| Google | Gemma-4-26B-A4B | Gemma 4 sparse MoE and multimodal decoder | Implementation + report | [Model / report](https://huggingface.co/google/gemma-4-26B-A4B) · [Transformers](https://huggingface.co/docs/transformers/model_doc/gemma4) |
| Amazon FMR | Ergo | Alternating local RoPE/global NoPE GQA, squared-ReLU experts, gated residuals | Implementation | [Model](https://huggingface.co/Amazon-FMR/Ergo) · [Transformers](https://huggingface.co/docs/transformers/model_doc/ergo) |
| Baidu | ERNIE-5.5-Flash-Base | HCA + MLA/DSA, multi-router latent MoE | Weights + architecture | [Model / architecture](https://huggingface.co/baidu/ERNIE-5.5-Flash-Base) |
| StepFun | Step-5-Preview | Sparse multimodal MoE, new family; verify exact layer and attention contracts | Weights + implementation lead | [Model](https://huggingface.co/stepfun-ai/Step-5-Preview) · [files](https://huggingface.co/stepfun-ai/Step-5-Preview/tree/main) |
| Ai2 | Olmicro-2.7B-Base | Small GDN/GQA hybrid, accessible fully open training evidence | Implementation + report | [Model](https://huggingface.co/allenai/olmicro-2.7b-base) · [report and code links](https://huggingface.co/blog/allenai/olmicro) |
| Meituan | LongCat-2.5 | Native multimodal sparse MoE; verify routing and layer graph from code | Weights + architecture | [Model](https://huggingface.co/meituan-longcat/LongCat-2.5) |
| Ant / inclusionAI | Ling-3.2-air | Latest native multimodal family variant; compare with Ling-3.1-flash | Weights + architecture | [Model](https://huggingface.co/inclusionAI/Ling-3.2-air) |
| Qwen | Qwen3.8-27B | Dense GDN/gated-attention hybrid as comparison to Qwen3.8-Max and Qwen4 | Weights + architecture | [Model overview](https://huggingface.co/Qwen/Qwen3.8-27B) |

Evidence labels describe discovery status. **Implementation** means a public reference implementation or upstream Transformers model entry was located. **Implementation lead** means an implementation path remains to be pinned and matched to the checkpoint. **Weights + architecture** means the official release and overview are accessible, while the forward implementation still needs locating or qualification. A report can support a report-grounded overview; a full source-backed atlas requires the exact model's forward contracts. No row is marked as a completed diagram or runtime test.

Suggested execution batches:

- **Batch 1 (10):** DeepSeek V4.1-Flash-1017, DeepSeek V4-Pro, Kimi K3.1-Pro, GLM-5.3-Flash, MiniMax M3.1-Flash, Inkling 2 Mini, SenseNova-Loop-9B, ERNIE 5.5 Flash, Amazon Ergo and Olmicro. These expose new graph shapes, cross-layer state, sparse indexing and recurrence, with actionable report/model or code entry points.
- **Batch 2 (10):** Hy4, MiMo V2.6 Pro-RL, Nemotron 3.5 Super VL, Muse Spark Open, Mistral Large 4, Gemma 4 MoE, Step 5 Preview, LongCat 2.5, Ling 3.2 Air and Qwen3.8-27B. Use the first batch's reusable mechanisms where the actual implementations match.

### P1 — architecture variants and generation comparisons (20 candidates)

| Developer | Model | Upstream entry | Reason |
| --- | --- | --- | --- |
| Qwen | Qwen3.5-397B-A17B | [Model](https://huggingface.co/Qwen/Qwen3.5-397B-A17B) | Hybrid MoE family baseline |
| Qwen | Qwen3.6-35B-A3B | [Model](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | Popular compact MoE |
| DeepSeek | DeepSeek-V4-Flash | [Model](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) | V4 Flash/Pro comparison |
| Moonshot AI | Kimi-K3 | [Model](https://huggingface.co/moonshotai/Kimi-K3) | KDA/AttnRes before gated DSA |
| Moonshot AI | Kimi-Linear-48B-A3B-Base | [Model / paper](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Base) | Focused KDA/MLA reference |
| Z.ai | GLM-5.3 | [Model](https://huggingface.co/zai-org/GLM-5.3) · [GLM-5.2 config](https://huggingface.co/zai-org/GLM-5.2/blob/main/config.json) | Flagship lineage, shared base with 5.2 |
| MiniMax | MiniMax-M3 | [Model](https://huggingface.co/MiniMaxAI/MiniMax-M3) | MSA introduction, dense/sparse schedule |
| NVIDIA | Nemotron-3-Ultra-550B-A55B | [Model](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4) | Large hybrid LatentMoE |
| NVIDIA | Nemotron-3.5-Lightning-30B-A3B | [Model](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16) | Smaller hybrid with MTP |
| NVIDIA | Nemotron-3.5-Bolt-74B-A9B | [Model / report](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB) | Architecture-search compression of Super VL |
| Meta | Muse-Glimmer-30B | [Model](https://huggingface.co/meta-models/Muse-Glimmer-30B) · [Transformers](https://huggingface.co/docs/transformers/model_doc/muse_glimmer) | Local multimodal agent model |
| Meta | Llama-4-Maverick-17B-128E | [Model](https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E) | Llama 4 architectural bridge |
| Google | Gemma-4-12B | [Model](https://huggingface.co/google/gemma-4-12B) | Unified multimodal variant |
| Google | Gemma-4-31B | [Gemma 4 family](https://huggingface.co/google/gemma-4-26B-A4B) | Dense large variant |
| Google | Gemma-4-E4B | [Model](https://huggingface.co/google/gemma-4-E4B) | Edge model with audio |
| Mistral | Mistral-Small-4 | [Transformers](https://huggingface.co/docs/transformers/model_doc/mistral4) | Small multimodal MoE |
| Tencent | Hy4-flash | [Model](https://huggingface.co/tencent/Hy4-flash) | Smaller flagship family variant |
| Xiaomi | MiMo-V2.6-Flash-RL | [Family](https://huggingface.co/collections/XiaomiMiMo/mimo-v26) | Smaller hybrid attention model |
| Thinking Machines | Inkling-2-Small | [Model](https://huggingface.co/thinkingmachines/Inkling-2-Small) | Contrast with Mini; confirm architectural differences |
| Ant / inclusionAI | Ling-3.1-flash | [Model](https://huggingface.co/inclusionAI/Ling-3.1-flash) | Large hybrid reasoning model |

### P2 — additional families and smaller reference models (7 candidates)

| Developer | Model | Upstream entry | Reason |
| --- | --- | --- | --- |
| Liquid AI | LFM3-1.7B | [Transformers](https://huggingface.co/docs/transformers/model_doc/lfm3) | Short convolution + full/sliding GQA |
| Cohere | Command A+ | [Model](https://huggingface.co/CohereLabs/command-a-plus-05-2026-w4a4) | Sparse MoE with RoPE/NoPE alternating attention |
| IBM | Granite-4.1-30B-Base | [Model](https://huggingface.co/ibm-granite/granite-4.1-30b-base) | Enterprise model family |
| Arcee | Trinity-Large-Preview | [Model](https://huggingface.co/arcee-ai/Trinity-Large-Preview) | Sparse expert architecture |
| OpenBMB | MiniCPM5-2B | [Model](https://huggingface.co/openbmb/MiniCPM5-2B) | On-device dense model |
| ByteDance | Seed-OSS-36B-Instruct | [Model](https://huggingface.co/ByteDance-Seed/Seed-OSS-36B-Instruct) | Open text model, established reference |
| Microsoft | Phi-4-multimodal-instruct | [Model](https://huggingface.co/microsoft/Phi-4-multimodal-instruct) | Vision/audio integration |

### Flagship release watch

| Model | Evidence on 2026-12-04 | Admission condition |
| --- | --- | --- |
| MiniMax M4 | [Official technical report repository](https://github.com/MiniMax-AI/MiniMax-M4) confirms MSA2 and reports 2.74T total / 66B active; it says weights will be released soon. | Report-grounded architecture overview can be prepared now, explicitly scoped to disclosed mechanisms. Complete atlas after weights/config and forward source can be reconciled. |
| GLM-5.4 | [Official announcement](https://z.ai/blog/glm-5.4) confirms looped computation and planned open weights; no public model-specific source or full report located in this survey. | Track publication of technical report or reviewable source, then validate exact loop schedule and state reuse. |
| Qwen4-Max | [Official announcement](https://qwen.ai/blog/qwen4-max) describes the 2.4T flagship and its 1M context. Qwen4-35B-A3B is already represented by a separate published atlas. | Wait for a model-specific report or public source/config before making the Max-tier atlas. |

OpenAI's [gpt-oss-120b and 20b](https://help.openai.com/en/articles/11870455-openai-open-weight-models-gpt-oss) are already included. In this survey no newer official open-weight OpenAI language backbone was found. Closed API-only releases without an adequate technical report or implementation remain outside the source-backed catalog.

### Admission and maintenance

1. Review the official Model Overview and pin the config, report and implementation revisions. Prefer a clean mathematical forward reference when optimized serving kernels obscure the semantics; preserve evidence links and actual tensor/state contracts.
2. Determine architectural equivalence from the graph, layer schedule, dimensions, states and execution phases. Add distinct mechanisms or variants with material differences; document training/checkpoint-only changes with comparisons where useful.
3. Render the overview and atlas, verify source and geometry, and run miniature reference/round-trip comparisons appropriate to the mechanisms. Publish evidence scope and known unknowns with the diagram.
4. Update the catalog and this backlog as each candidate is admitted. Revisit flagship release watch when official sources are published. Report-only diagrams should retain their evidence level until source claims can be independently checked.

The candidate list is an initial prioritized snapshot, checked using official release sources on 2026-12-04. It will change as new public sources appear.
