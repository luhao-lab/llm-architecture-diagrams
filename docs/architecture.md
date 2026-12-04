# Engine architecture

The publication pipeline accepts a reviewed model record and architecture specification. It verifies fixed evidence, resolves graph and tensor contracts, and renders the model's appropriate learning scope.

```mermaid
flowchart TD
    A["Model record and config"] --> C["Validated architecture"]
    B["Pinned source and claims"] --> C
    C --> D["Canonical IR"]
    D --> E["Overview and mechanisms"]
    D --> F["Execution estimates"]
    E --> G["SVG and vector PDF"]
    F --> G
    G --> H["Geometry and manifest checks"]
    H --> I["CLI export or static site"]
```

| Package | Responsibility |
| --- | --- |
| `core` | Schema, tensor and graph semantics, abstraction, execution schedules |
| `adapters` | Reusable family-specific graph construction |
| `analysis` | Source/AST and model-card analysis; optional LLM providers |
| `evidence` | Configuration identity, reference scopes and reviewed claims |
| `registry` | Versioned model dataset and compatible-variant registration |
| `rendering` | Layout, semantic views, SVG, geometry and PDF |
| `execution` | Phase-specific logical state and arithmetic estimates |
| `site` | Shared publication pipeline, HTML, internationalization, artifact verification |
| `benchmarks` | Reduced reference execution and independent reconstruction grading |

Both `llm-diagrams render` and `llm-diagrams build-site` call the same registry and `site.build.publish_model`. Full-atlas and overview scopes have different artifact contracts. The entire site is generated and verified in temporary staging before the previous output tree is replaced. Fingerprints include the model, comparison reference, scenario and renderer build environment. Incremental builds reuse only artifacts whose manifest and fingerprint match.

GitHub Actions rebuilds the website from versioned inputs. The numerical reference job independently reproduces the reduced checks. Published URLs and model IDs remain stable. Generated output is kept under `dist/`, outside the versioned data and documentation.
