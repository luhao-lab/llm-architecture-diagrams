# Upstream source snapshots

The unchanged Apache-licensed Transformers and model-provider implementation files are stored under `sources/<sha256-prefix>/`. Their original copyright notices and [Apache 2.0 license](LICENSE.transformers) are preserved. The [snapshot index](index.json) records paths, full SHA-256 checksums and immutable historical references. The per-model evidence record identifies the exact snapshot used for a graph.

The engine analyzes these files as source and AST data. Reduced mathematical reference tests extract reviewed fallback functions; optional runtime tests use installed Transformers classes and identify their version in the report. See [historical source provenance](../../docs/history/upstream-snapshots.md) for the original source intake.
