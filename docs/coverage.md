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

The remaining 27 overview models retain their declared coverage. Fourteen have both an exact configuration and a checked-in source snapshot, one has a snapshot but lacks the exact configuration, eleven have an exact configuration without a checked-in source, and one lacks both. A downloaded file is source identity evidence, not automatic verification of each operator. Models with more complex auxiliary streams, cross-layer KV reuse, multimodal paths or incomplete public forwards need further source-specific review before promotion.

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
