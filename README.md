# LLM Architecture Diagrams

**[Browse the public model atlas](https://luhao-lab.github.io/llm-architecture-diagrams/)** · [中文网站](https://luhao-lab.github.io/llm-architecture-diagrams/?lang=zh) · [中文说明](README.zh-CN.md) · [Roadmap](ROADMAP.md)

An open-source, source-backed architecture learning tool. Start with a single diagram of the model from input tokens to vocabulary logits. Explore a mechanism's mathematical computation, state and cache contracts, and the differences between training, prefill, and decode. Download the complete vector PDF or compare two models online.

## Model coverage

The first public release covers 28 reviewed model configurations across 10 families. Each catalog entry carries its scope and links to checkpoint configuration and source code. The source snapshot is recorded by SHA-256; newly added models have full commit-pinned source links. Some gated model configurations use explicitly labeled public mirrors.

| Family | Representative models | Mechanisms |
| --- | --- | --- |
| Qwen | Qwen3-4B/8B/14B, 30B-A3B, 235B-A22B, Qwen3.8, Qwen4-35B-A3B | GQA, GDN, QSA, PLE, gated residual, MoE |
| DeepSeek | V3, V3.1, V3.2 | MLA, grouped MoE, DSA |
| OpenAI | gpt-oss-20b/120b | Alternating sliding/global GQA, attention sinks, clipped SwiGLU MoE |
| Z.ai | GLM-4.5, GLM-4.5-Air, GLM-4.7, GLM-5 | Partial RoPE, sigmoid routing, MLA/DSA |
| MiniMax | M2, M2.5 | Cross-feature Q/K normalization, sparse MoE |
| NVIDIA | Nemotron 3 Nano | Mamba-2, GQA, MoE |
| Meta | Llama 3.1 8B, Llama 3.2 3B | Dense GQA |
| Google | Gemma 2 9B, Gemma 3 4B (text) | Local/global attention, GeGLU, pre/post normalization |
| Mistral | Mistral 7B, Mixtral 8×7B/8×22B | GQA and token-choice MoE |
| Microsoft | Phi-4 | Fused QKV, fused FFN |

The machine-readable catalog is [`examples/catalog.json`](examples/catalog.json). The site contains only the public model configurations, original diagrams, and reference-source evidence. Model weights are not distributed. Full multimodal training, auxiliary MTP, distributed runtime and other unverified paths are explicitly scoped out where applicable.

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

Open `http://localhost:8000` for the site. The build is deterministic with respect to the reviewed specs and checked-in source/config snapshots, and can operate without model downloads or LLM credentials. Each model contains SVG diagrams, a uniform-page-size vector PDF, canonical IR and machine-readable execution reports. GitHub Pages publishes the generated `docs/` tree.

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
- [`docs/quality.json`](docs/quality.json) records render geometry results for every published view. A geometry pass does not imply mathematical or aesthetic perfection.

Optional runtime dependencies: `torch>=2.6` and `transformers>=5.3`. Reproduce the verification with:

```bash
python runtime_evidence.py --output validation/runtime_report.json
python atlas_reference_check.py --candidate-dir validation/blind_round2 --output output/blind_scores.json
```

Analytical cost estimates count declared logical buffers and modeled arithmetic; measured GPU latency, throughput, actual memory allocation, communication and complete training FLOPs require separate profiling. The website labels these estimates accordingly.

## Contributing a model

For a compatible new checkpoint variant, `python add_model.py --help` shows the reproducible registration command. Supply an immutable Hugging Face revision and a reviewed template; use `--dry-run` to validate the resulting atlas before registering it. For a new architecture, add its public checkpoint config and reference source, a validated spec or reusable family adapter, and a catalog record. Include source links, exact layer pattern, tensor and state contracts, and any unknown scope. Run the tests and site generation before submitting. Variants of an existing architecture should reuse the adapter with their actual configuration. Please include a small reproduction for novel mechanisms.

See [the roadmap](ROADMAP.md) for further work, including held-out architecture families, stronger execution coverage, and interactive numeric learning.

## License

Apache-2.0. Upstream Transformers source snapshots retain their copyright and license notices in [`examples/sources/`](examples/sources/). Original diagrams and code use this project's license; third-party models are subject to their own terms. This project is independent of all model providers and Sebastian Raschka's gallery.
