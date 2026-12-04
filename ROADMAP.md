# Roadmap

The current release supports 76 models across 27 families, including 49 full source-backed atlases and 27 architecture overviews. The [coverage audit](docs/coverage.md) documents the nine upgraded backbones, 39 retrieved fixed-source references, and the independent frozen-image evaluation. Version 0.4 adds version-bound architecture contracts, 599 matching configuration facts, six new independent reconstruction cases and adaptive single-module/grid layouts. Version 0.5 upgrades seven additional source-reviewed backbones, adds 16 new frozen-image reconstruction cases and extends the cost model for chunked attention and LatentMoE. The upcoming work focuses on correctness, reading quality and sustainable model onboarding.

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
