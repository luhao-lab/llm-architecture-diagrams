# Roadmap

The current release supports 76 models across 27 families, including 69 full source-backed atlases and seven architecture overviews. The [coverage audit](docs/coverage.md) documents 36 upgraded backbones. Version 0.11 adds ERNIE 5.5 Flash with the official Baidu vLLM-ERNIE implementation and pinned vLLM 0.32.0 dependencies. The next cohort has four model-specific Apache-2.0 vLLM implementations ready for forward review: Hy4 Flash, Kimi K3, Kimi K3.1 Pro and Step 5 Preview. LongCat 2.5 still needs an exact forward match; Muse Spark Open and MiniMax M4 need verified official checkpoint evidence.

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

## Composed PyTorch diagrams

The project goal is a single executable PyTorch source for operator, mechanism,
block and model graphs. Repeated calls to the same versioned operator with the
same input contract should link to one diagram asset. Parameter-only variants
reuse the same topology and local layout, while structural changes compose or
replace the affected child. Rendering controls layout and presentation.
Calculation dependencies and explicit state ports come from execution.

The first tracked milestone is the [Llama and Qwen Dense Attention path](docs/dense-composed-diagrams.md).
Follow it with QSA and DeepSeek V4.1, then a frozen ten-model onboarding sample
and an independent diagram-to-code comparison.
