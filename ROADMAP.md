# Roadmap

The current release supports 76 models across 27 families, including 63 full source-backed atlases and 13 architecture overviews. The [coverage audit](docs/coverage.md) documents the 30 upgraded backbones and remaining source readiness. Version 0.8 completes the five remaining exact-config models with checked-in forward snapshots, representing expanded versus compact MLA caches, independent Hyper-Connections, heterogeneous MoE geometry and partial LongRoPE. The release verifies 1,082 configuration facts and adds 15 independent reconstruction fixtures. Next work prioritizes evidence acquisition for the remaining reference-only models and a sustainable source admission workflow.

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
