# LLM Architecture Diagrams

**[Browse the public model atlas](https://luhao-lab.github.io/llm-architecture-diagrams/)** · [中文网站](https://luhao-lab.github.io/llm-architecture-diagrams/?lang=zh) · [中文说明](README.zh-CN.md) · [Roadmap](ROADMAP.md)

An open-source, source-backed architecture learning tool. Start with a single diagram of the model from input tokens to vocabulary logits. Explore a mechanism's mathematical computation, state and cache contracts, and the differences between training, prefill, and decode. Download the complete vector PDF or compare two models online.

## Model coverage

The atlas now covers 76 model configurations across 27 families: 33 full source-backed atlases and 43 architecture overviews, including MiniMax M4 from its technical report. The overviews show the main dataflow and disclosed mechanisms with pinned evidence; operator-level execution and cost validation remain pending. Each catalog entry carries its scope and links to available checkpoint configuration, reports and source code. The source snapshot is recorded by SHA-256; newly added models have full commit-pinned source links. Some gated model configurations use explicitly labeled public mirrors.

| Family | Recent representative models | Mechanisms |
| --- | --- | --- |
| Qwen | Qwen4-35B-A3B, Qwen3.8-Max, Qwen3.8-27B, Qwen3.5/3.6 | GDN, QSA, PLE, gated residual, MoE |
| DeepSeek | V4.1-Flash-1017, V4-Pro / Flash, V3.2 | CED, CSA/HCA, mHC, DSA, MoE |
| Moonshot AI | Kimi K3.1 Pro, K3, Kimi Linear | KDA, gated DSA, AttnRes, Latent MoE |
| Z.ai | GLM-5.3-Flash, GLM-5.3, GLM-5 | KDA, DSA, mHC |
| MiniMax | M4 (report), M3.1-Flash, M3, M2.5 | MSA2, MSA, MoE |
| Thinking Machines | Inkling 2 Mini / Small | Loop Transformer, message gates, AttnRes |
| SenseTime | SenseNova-Loop-9B | Shared loop layers, mHC |
| NVIDIA | Nemotron 3.5 Super VL / Lightning / Bolt, Nemotron 3 Ultra | Mamba-2, heterogeneous blocks, LatentMoE |
| Tencent | Hy4, Hy4-flash | Gated DSA, index reuse, Engram |
| Xiaomi | MiMo-V2.6-Pro / Flash | Local/global GQA, MoE |
| Meta | Muse Spark Open, Muse Glimmer, Llama 4 Maverick | Local/global attention, gated residual, MoE |
| Google | Gemma 4 26B-A4B / 12B / 31B / E4B | Local/global attention, GeGLU, per-layer inputs |
| Mistral | Large 4, Small 4 | MLA, DSA, cross-layer KV reuse |
| OpenAI | gpt-oss-120b / 20b | Sliding GQA, attention sinks, MoE |
| Amazon FMR | Ergo | Gated residual, local/global attention, ReLU² experts |
| Baidu | ERNIE 5.5 Flash | HCA, MLA/DSA, Multi-Router LatentMoE |
| StepFun | Step 5 Preview | Sliding-window and compressed sparse GQA |
| Ai2 | Olmicro 2.7B | Gated DeltaNet, GQA, peri-norm |
| Meituan | LongCat 2.5 | MLA, sparse MoE |
| Ant / inclusionAI | Ling 3.2 Air, Ling 3.1 Flash | KDA, gated MLA |
| Additional families | Liquid AI, Cohere, IBM, Arcee, ByteDance, OpenBMB, Microsoft | Short convolution, dense and sparse decoders, multimodal adapters |

The full-atlas catalog is [`examples/catalog.json`](examples/catalog.json), and the overview intake is [`examples/overview_catalog.json`](examples/overview_catalog.json). The combined website catalog is [`docs/catalog.json`](docs/catalog.json). The site contains only the public model configurations, original diagrams, and reference-source evidence. Model weights are not distributed. Full multimodal training, auxiliary MTP, distributed runtime and other unverified paths are explicitly scoped out where applicable.

## Run locally

Python 3.10+ and PyMuPDF are sufficient for the diagram generator and site build.

```bash
python -m pip install -r requirements.txt
python learning_views.py --spec examples/specs/qwen4_35b_a3b.json \
  --reference-spec examples/specs/qwen3_8_flash_next.json \
  --output output/qwen4 --pdf
python build_site.py --output docs
python verify_site.py
python -m http.server 8000 --directory docs
```

Open `http://localhost:8000` for the site. The build is deterministic with respect to the reviewed specs and checked-in source/config snapshots, and can operate without model downloads or LLM credentials. Each model contains SVG diagrams, a uniform-page-size vector PDF and canonical IR. Full atlases additionally contain machine-readable execution reports. GitHub Pages publishes the generated `docs/` tree.

Use `python build_site.py --incremental` to reuse only verified, unchanged atlas artifacts. `--only MODEL_ID` renders the selected model while preserving a complete catalog, and requires reusable artifacts for all other models. `--web-only` refreshes the web presentation from verified artifacts. A changed renderer, spec, reference model or build environment invalidates reuse. The site is staged and checked before replacing the published directory.

## How it works

1. **Evidence** — use the official model overview, configuration and source forward; pin revisions and record unresolved scope.
2. **Canonical IR** — dataflow edges, tensor contracts, module composition, repetition, parameter sharing, source references and state.
3. **Abstraction** — contract contiguous connected computation groups; validate preservation of real data dependencies. The whole-model view keeps a continuous main path, expanding architecture-defining mechanisms once.
4. **Rendering** — deterministic vector graphics and composition candidates; evaluate bounds, overlaps, rail ambiguity and wire/node intersections. Mechanism pages show precise operation order and mathematical examples. Training, prefill, decode and cost pages share the same graph.
5. **Evidence checks** — config/source identity, graph and shape validation, geometry checks, miniature model execution, and independent diagram-to-code reconstruction experiments.

New supported family adapters live in `adapters.py` and `catalog_adapters.py`. `source_analyzer.py` supports a source-analysis plan for previously unseen architectures; see its command help and [`analysis_prompt.md`](analysis_prompt.md). The renderer does not infer an unsupported model from its name alone.

```bash
python archdiag.py --help
python source_analyzer.py --help
python -m unittest discover -v
python benchmark_learning.py --spec-dir examples/specs --output output/benchmark
```

### Verification

- [`validation/runtime_report.json`](validation/runtime_report.json) records actual random-weight miniature Transformers execution, projection tensor contracts, cached decode vs full forward, finite input embedding gradients, and a real `torch.export` projection graph. Installed-version and unavailability status are explicit.
- [`validation/blind_scores_round1.json`](validation/blind_scores_round1.json) and [`validation/blind_scores_round2.json`](validation/blind_scores_round2.json) document an independent image-to-code experiment for five Qwen4 mechanisms. The first round passed 18/21 reduced cases; a fresh GDN implementation passed after adding the exact L2 normalization formula, resulting in 21/21. Candidate implementations and numerical reference are included.
- [`validation/blind_multifamily.json`](validation/blind_multifamily.json) and [`validation/blind_multifamily_round2.json`](validation/blind_multifamily_round2.json) extend the independent experiment to GPT-OSS attention sinks, DeepSeek-V3.2 DSA indexing, GLM-5 MoE and Nemotron-3-Nano Mamba-2. The first round passed 15/16 reduced cases; the GLM router failed at extreme small scores. Adding the source denominator epsilon to the mechanism diagram and requesting a fresh independent reconstruction yielded 16/16. The benchmark executes pure PyTorch math from the checked-in upstream snapshots. The tested contracts and candidate files are included.
- [`validation/blind_backbone.json`](validation/blind_backbone.json) records separate image-only reconstructions of the GPT-OSS and Nemotron 3 Nano backbone control flow. Both exact layer schedules and all four synthetic output/gradient/trace scenarios passed (6/6 checks). Operators are supplied callables, so this assesses architecture composition and residual order rather than their mathematical internals.
- [`docs/quality.json`](docs/quality.json) records render geometry results for every published view. A geometry pass does not imply mathematical or aesthetic perfection.

Optional runtime dependencies: `torch>=2.6` and `transformers>=5.3`. Reproduce the verification with:

```bash
python runtime_evidence.py --output validation/runtime_report.json
python atlas_reference_check.py --candidate-dir validation/blind_round2 --output output/blind_scores.json
python benchmark_blind.py
python benchmark_blind.py --router-candidate validation/blind_vnext_round2/router.py --output validation/blind_multifamily_round2.json
python benchmark_backbone.py
```

The canonical IR now includes the identity of configuration snapshots, per-field configuration matches, the granularity of module evidence, and explicit source-verified node-level claims where reviewed. A context citation is not a module-level or node-level verification. Architecture overviews declare their highest available graph level as L2. Repository creation dates are sourced from Hugging Face metadata and are labeled separately from official model release dates. The [mechanism index](https://luhao-lab.github.io/llm-architecture-diagrams/mechanisms.html) groups models by their disclosed mechanism tags.

Analytical cost estimates count declared logical buffers and modeled arithmetic; measured GPU latency, throughput, actual memory allocation, communication and complete training FLOPs require separate profiling. The website labels these estimates accordingly.

## Contributing a model

For a compatible new checkpoint variant, `python add_model.py --help` shows the reproducible registration command. Supply an immutable Hugging Face revision and a reviewed template; use `--dry-run` to validate the resulting atlas before registering it. For a new architecture, add its public checkpoint config and reference source, a validated spec or reusable family adapter, and a catalog record. Include source links, exact layer pattern, tensor and state contracts, and any unknown scope. Run the tests and site generation before submitting. Variants of an existing architecture should reuse the adapter with their actual configuration. Please include a small reproduction for novel mechanisms.

The repository's Atlas quality workflow checks tests, published artifact digests, expected model IDs and source-derived specifications, then rebuilds the complete site in a clean directory. Artifacts from an unsupported or incomplete graph should retain an explicit overview scope.

See [the roadmap](ROADMAP.md) for further work, including held-out architecture families, stronger execution coverage, and interactive numeric learning.

## License

Apache-2.0. Upstream Transformers source snapshots retain their copyright and license notices in [`examples/sources/`](examples/sources/). Original diagrams and code use this project's license; third-party models are subject to their own terms. This project is independent of all model providers and Sebastian Raschka's gallery.
