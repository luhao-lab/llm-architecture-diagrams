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

The remaining 34 overview models retain their declared coverage. A downloaded file is source identity evidence, not automatic verification of each operator. Models with more complex auxiliary streams, cross-layer KV reuse, multimodal paths or incomplete public forwards need further source-specific review before promotion.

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
