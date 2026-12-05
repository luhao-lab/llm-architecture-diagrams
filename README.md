# LLM Architecture Diagrams

**[Explore the live atlas](https://luhao-lab.github.io/llm-architecture-diagrams/)** · [中文说明](README.zh-CN.md) · [中文网站](https://luhao-lab.github.io/llm-architecture-diagrams/?lang=zh) · [Contributing](CONTRIBUTING.md)

Understand large language models through source-backed architecture diagrams, from the complete token-to-logits dataflow to the computation inside key mechanisms.

[![Qwen4-35B-A3B architecture](https://luhao-lab.github.io/llm-architecture-diagrams/models/qwen4_35b_a3b/architecture.svg)](https://luhao-lab.github.io/llm-architecture-diagrams/models/qwen4_35b_a3b/)

## What you can learn

- **Architecture** — exact layer patterns, tensor dimensions, residual paths and architecture-defining modules in a single overview.
- **Mechanisms** — progressively detailed dataflows with mathematical operators, state and cache contracts, and source references.
- **Execution** — training, prefill and decode, logical state capacity, modeled arithmetic and comparisons with a related model.

Each model has original SVG diagrams, a uniform-page-size vector PDF and a machine-readable canonical IR. The bilingual website includes model search, mechanism navigation and comparison. The atlas covers **76 models across 27 families**, with 69 full source-backed atlases and seven architecture overviews. Overviews have explicitly limited mechanism detail and execution evidence. See the [full-atlas coverage contract](docs/coverage.md#what-a-full-source-backed-atlas-covers).

| Representative families | Mechanisms |
| --- | --- |
| Qwen4, Qwen3.8 | QSA, Gated DeltaNet, Gated Residual, PLE, MoE |
| DeepSeek V3.2 / V4 / V4.1, ERNIE 5.5 | DSA, compressed attention, CSA2, mHC, VHA, latent MoE |
| GLM, Kimi | Sparse attention, index reuse, recurrent attention, MoE |
| MiniMax M4 / M3 / M2.5 | MSA2, MSA, MoE |
| Nemotron, Inkling, SenseNova | Mamba-2, heterogeneous layers, loop architectures |
| Gemma, Llama, Mistral, GPT-OSS | GQA, local/global attention, attention sinks, MoE |

[Browse all models](https://luhao-lab.github.io/llm-architecture-diagrams/) · [Mechanism index](https://luhao-lab.github.io/llm-architecture-diagrams/mechanisms.html) · [Model dataset](data/catalog.json)

## Executable PyTorch reference library

The standard reference layer is distinct from the legacy atlas coverage. It shares mathematical operators and mechanisms, assembles reviewed text model definitions, and generates genuine FX/Meta graphs and explicitly bounded runtime contracts. See the [reference model coverage matrix](data/reference/coverage.json), [design and evidence contract](docs/reference-architecture.md) and [mechanism index](https://luhao-lab.github.io/llm-architecture-diagrams/mechanisms.html). Unregistered models are not silently substituted by similar architectures.

```python
import torch
from llm_architecture_diagrams.reference.models import build_model, registered_models

print(sorted(registered_models()))
# Original dimensions without allocating checkpoint-sized weights.
meta_model = build_model("mistral_7b_v03")  # defaults to device="meta"

# Deliberately reduced synthetic CPU experiment, not a real checkpoint.
model = build_model("mistral_7b_v03", device="cpu", config_overrides={
    "hidden_size": 24, "num_attention_heads": 4, "num_key_value_heads": 2,
    "head_dim": 8, "intermediate_size": 32, "num_hidden_layers": 2,
    "vocab_size": 64, "pad_token_id": None,
}).eval()
logits, cache = model.forward_tokens(torch.tensor([[1, 2, 3]]))
next_logits, updated = model.forward_tokens(torch.tensor([[4]]), cache)
```

The numerical suite runs pinned source methods on separate synthetic parameters and inputs. Real-configuration Meta checks, reduced FP32/BF16 execution, and production-checkpoint/kernel validation are distinct evidence levels. Mechanism pages display executable source, graph scope, reusable parameterizations, state I/O and validation limits. A dynamic boundary graph is never advertised as a fully expanded operator graph.

```bash
python -m pip install -e '.[numerical]'
python -m unittest discover -s tests -p 'test_reference*.py' -v
python -m llm_architecture_diagrams.reference.coverage
python -m llm_architecture_diagrams.reference.unified_compile
llm-diagrams build-site
llm-diagrams verify
```

## Quick start

Python 3.10+ is supported. Clone the repository to obtain the versioned model dataset and source evidence.

```bash
git clone https://github.com/luhao-lab/llm-architecture-diagrams.git
cd llm-architecture-diagrams
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .

llm-diagrams list
llm-diagrams render qwen4_35b_a3b --output output/qwen4
llm-diagrams build-site
llm-diagrams verify
python -m http.server 8000 --directory dist
```

Open http://localhost:8000 to browse the local atlas. Rendering works offline once dependencies and the repository are available. It needs neither model weights nor LLM credentials. Single-model rendering and the website share the same evidence and artifact generation pipeline.

| Command | Purpose |
| --- | --- |
| `llm-diagrams list --json` | Inspect the model registry |
| `llm-diagrams render MODEL` | Export a model atlas |
| `llm-diagrams build-site --incremental` | Reuse valid, unchanged artifacts |
| `llm-diagrams verify` | Check site coverage, links, provenance and digests |
| `llm-diagrams register --help` | Register a compatible public checkpoint variant |
| `llm-diagrams benchmark --suite all` | Reproduce reduced numerical checks |
| `llm-diagrams review --models MODEL` | Evaluate rendered composition candidates |

The default website output is `dist/`. Use `--repo /path/to/checkout` before a subcommand to select another dataset checkout. Partial builds require existing valid artifacts for other models.

The model execution section includes a live logical state calculator. [Coverage and verification details](docs/coverage.md) · [Visual review](benchmarks/visual/expanded_review/README.md) · [v0.4 layout evaluation](benchmarks/visual/v04/README.md).

## Architecture and evidence

```
src/llm_architecture_diagrams/   Python engine and CLI
data/models/                    Per-model architecture, configuration, evidence
data/upstream/                  Deduplicated source snapshots
benchmarks/                     Independent reconstructions and recorded results
site/static/                    Website styles and interactions
tests/                          Semantic, geometry and publication regressions
docs/                           Developer documentation
```

All 69 full atlases carry version-bound architecture contracts, including 65 adapter replays and four explicit source specifications, with 1,273 matched configuration facts (1,159 exact-config and 114 adapted-snapshot facts). Reduced benchmark status is published only for matching model and runner identities. The engine validates reviewed configuration and source links, compiles a canonical dataflow graph, contracts connected subgraphs into readable modules, renders vector diagrams and checks geometry before publication. [Engine design](docs/architecture.md) · [Data format](docs/data-format.md)

| Evidence | Recorded result |
| --- | --- |
| Qwen4 five-mechanism diagram-to-code benchmark | [21/21 reduced cases](benchmarks/diagram_to_code/qwen4/results_round2.json) |
| Cross-family mechanism reconstruction | [16/16 reduced cases](benchmarks/diagram_to_code/cross_family/results_round2.json) |
| GPT-OSS and Nemotron backbone reconstruction | [6/6 checks](benchmarks/diagram_to_code/cross_family/backbone.json) |
| New mechanism image-only reconstruction | [9/9 reduced cases](benchmarks/diagram_to_code/expanded/results_round1.json) |
| Version-bound frozen-image residual and router reconstruction | [6/6 reduced cases](benchmarks/diagram_to_code/contracts/results_round1.json) |
| Five advanced mechanisms, independent image-to-code | [16/16 reduced cases](benchmarks/diagram_to_code/advanced/results_round2.json) |
| Cross-layer KV, PLE and sparse-index image-to-code | [18/18 reduced cases](benchmarks/diagram_to_code/sharing/results_round2.json) |
| Loop Transformer, AttnRes, KDA, mHC and compressed DSA image-to-code | [18/18 reduced cases](benchmarks/diagram_to_code/recurrent/results_round2.json) |
| iHC, head-gated MLA, grouped clipping MoE, heterogeneous latent MoE and LongRoPE image-to-code | [15/15 reduced cases](benchmarks/diagram_to_code/variants/results_round2.json) |
| Kimi Linear routing/NoPE MLA, shared-loop mHC, DeepSeek V4 compression and Hash MoE | [15/15 reduced cases](benchmarks/diagram_to_code/frontier/results_round1.json) |
| DeepSeek V4.1 CSA2, Single-Pass mHC and Engram image-to-code | [12/15 → 15/15 reduced cases](benchmarks/diagram_to_code/v41/results_round2.json) |
| New mechanism source parity | [9/9 checks](benchmarks/expanded/report.json) |
| Miniature Transformers execution | [11 passed, 1 unavailable](benchmarks/runtime/report.json) |

To reproduce the numerical benchmarks:

```bash
python -m pip install -e '.[numerical]'
llm-diagrams benchmark --suite all
```

Optional installed-model execution requires `python -m pip install -e '.[runtime]'` and `llm-diagrams benchmark --suite runtime`. The reduced tests use synthetic weights and mathematical references. Evidence scopes distinguish exact, adapted and unavailable configurations, module-level references and reviewed node-level claims. Runtime results identify the installed implementation version. Earlier image-only results remain historical evidence for their frozen diagrams. Logical cost estimates are bounded by modeled operations and declared state. Refer to the model's scope before interpreting any result.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for adding models, fixed source snapshots, evidence and tests. See the [roadmap](ROADMAP.md) and [changelog](CHANGELOG.md) for current priorities and releases.

## License

Apache-2.0. Pinned upstream source retains its original Apache-2.0 or MIT license and copyright notices in [data/upstream](data/upstream/) and [NOTICE](NOTICE). Model weights are excluded. This project is independent of model providers and Sebastian Raschka's architecture gallery, whose educational diagrams inspired its information hierarchy.
