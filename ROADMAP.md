# Roadmap

The current release supports 76 models across 27 families, including 68 full source-backed atlases and eight architecture overviews. The [coverage audit](docs/coverage.md) documents 35 upgraded backbones. Version 0.10 adds DeepSeek V4.1 Flash-1017: CSA2 bank/index reuse, Single-Pass mHC and Engram, with independent image reconstruction improving from 12/15 to 15/15. The official Apache-2.0 Baidu vLLM-ERNIE implementation is now pinned for ERNIE 5.5 Flash; review its inherited attention/serving paths and source-specific routing next. The remaining seven overviews await exact configuration, model-specific forward or redistribution evidence.

| Priority | Work | Acceptance |
| --- | --- | --- |
| P0 | Deepen overview models | Source-specific forward contracts, exact schedules and reviewed module graphs; upgrade coverage only after verification |
| P0 | Expand evidence completeness | More node-level claims, reproducible source and config identity, training/prefill/decode boundaries |
| P1 | Held-out diagram-to-code evaluation | Freeze architecture and module test cases; independently reconstruct and score unseen families across abstraction levels |
| P1 | Visual quality | Independent rendered-image review, high-density module composition, straight primary dataflow and readable text |
| P1 | Runtime equivalence | Pin implementation versions; extend forward, gradient and state/cache parity on small CPU fixtures |
| P2 | Interactive learning | Step through tensor calculations, state updates, shape changes and cost scenarios |
| P2 | New releases | Continuously admit publicly reviewable mainstream architectures and distinguish model release dates from repository dates |

## Model coverage backlog (2026-12-04)

The [December 4, 2026 model coverage backlog](docs/history/ROADMAP-2026-12-04.md#model-coverage-backlog-2026-12-04) records the original intake and its evidence boundaries. GLM-5.4 and Qwen4-Max remain on release watch based on that review.
