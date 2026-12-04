# Model dataset

`data/catalog.json` is the ordered registry for schema version 1. Each ID identifies exactly one directory in `data/models/`.

| File | Contents |
| --- | --- |
| `model.json` | Identity, family, scope, architecture description, mechanisms, comparison reference |
| `architecture.json` | Reviewed model graph, module dataflows, execution and tensor facts |
| `config.raw.json` | Exact public checkpoint config bytes when available |
| `config.json` | Reviewed adapter configuration, if needed |
| `evidence.json` | Configuration status and digest, source snapshot identity, architecture review, module scopes and reviewed claims |
| `analysis.json`, `overview.md` | Optional source analysis and architecture notes |

Use **full** coverage when the reviewed backbone and detailed mechanism contracts are available. Use **overview** when available evidence supports the main dataflow and disclosed mechanisms but not the full operator or execution contract.

Configuration evidence has three states: `exact` preserves the raw bytes at the pinned revision, `adapted` identifies the reviewed configuration used by the diagram and may separately cite public upstream identity, and `unavailable` explicitly records missing configuration evidence. Supplemental implementation snapshots are hashed individually. The source index accepts multiple revisions of a filename, resolved by SHA-256. The overview intake audit records retrieved and unresolved public references. Module evidence is `module`, `context` or `missing`. A node claim names actual graph targets, source references and its review status.

`data/upstream/index.json` locates the checked-in snapshots under content-addressed directories. Model evidence records the precise path, SHA-256 digest and immutable link. Unmodified source snapshots preserve upstream notices. The canonical IR and published artifact manifest are generated from these inputs.

See the [Qwen4 model record](../data/models/qwen4_35b_a3b/) for a full atlas and [MiniMax M4](../data/models/minimax_m4/) for an overview.

## Architecture review

A full atlas requires an `architecture_review` in `evidence.json`. Its mode is
`adapter-replay` when the normalized checkpoint config reproduces the main and
module specification, or `reviewed-spec` for an explicitly source-reviewed
specification. The review records hashes for the normalized config, semantic
main/module payload, raw config snapshot and pinned forward source. Changing any
of these inputs requires review of the architecture contract. The normalized
config preserves the original logical fields, with presentation metadata and
quantization settings handled separately.

The published configuration facts include declared operator dimensions and
explicit derived values, such as GDN and GQA layer counts and grouped index
budget. A mismatch blocks full-atlas publication. The review mode and fact count
are exposed in Model Preview. A reduced runtime or source-parity report also
binds the input contract and benchmark runner. Independent reconstructions
record the frozen image, candidate implementation and oracle identities.
