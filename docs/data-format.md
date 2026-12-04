# Model dataset

`data/catalog.json` is the ordered registry for schema version 1. Each ID identifies exactly one directory in `data/models/`.

| File | Contents |
| --- | --- |
| `model.json` | Identity, family, scope, architecture description, mechanisms, comparison reference |
| `architecture.json` | Reviewed model graph, module dataflows, execution and tensor facts |
| `config.raw.json` | Exact public checkpoint config bytes when available |
| `config.json` | Reviewed adapter configuration, if needed |
| `evidence.json` | Configuration status and digest, source snapshot identity, module scopes and reviewed claims |
| `analysis.json`, `overview.md` | Optional source analysis and architecture notes |

Use **full** coverage when the reviewed backbone and detailed mechanism contracts are available. Use **overview** when available evidence supports the main dataflow and disclosed mechanisms but not the full operator or execution contract.

Configuration evidence has three states: `exact` preserves the raw bytes at the pinned revision, `adapted` identifies the reviewed configuration used by the diagram and may separately cite public upstream identity, and `unavailable` explicitly records missing configuration evidence. Supplemental implementation snapshots are hashed individually. The source index accepts multiple revisions of a filename, resolved by SHA-256. The overview intake audit records retrieved and unresolved public references. Module evidence is `module`, `context` or `missing`. A node claim names actual graph targets, source references and its review status.

`data/upstream/index.json` locates the checked-in snapshots under content-addressed directories. Model evidence records the precise path, SHA-256 digest and immutable link. Unmodified source snapshots preserve upstream notices. The canonical IR and published artifact manifest are generated from these inputs.

See the [Qwen4 model record](../data/models/qwen4_35b_a3b/) for a full atlas and [MiniMax M4](../data/models/minimax_m4/) for an overview.
