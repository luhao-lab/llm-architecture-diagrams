"""Embed the verified Dense reader in the standard model-page diagram section."""

import json

# Shared code pages are indexed by implementation, independent of a model's call path.
LIBRARY_ANCHORS = {
    "model": "standard-token-to-logits",
    "stack": "standard-token-to-logits",
    "block": "standard-decoder-layer",
    "gqa": "standard-full-gqa",
    "core": "standard-gqa",
    "swiglu": "standard-swiglu",
    "rmsnorm": "standard-primitives",
    "rope": "standard-primitives",
    "rope_factors": "standard-primitives",
}


def model_reader(data, slug):
    """Publish the selected model's reachable forward calls and shared code links."""
    model = data["models"][slug]
    root = model["phases"]["prefill"]
    programs = {}
    pending = [root]
    while pending:
        id = pending.pop()
        if id in programs:
            continue
        program = data["programs"][id]
        programs[id] = program
        pending.extend(op["child"] for op in program["operations"].values() if "child" in op)
    definitions = {p["definition"]: data["definitions"][p["definition"]] for p in programs.values()}
    graphs = {p["image"]: data["graphs"][p["image"]] for p in programs.values() if p["image"]}
    paths = {d["source"]["path"] for d in definitions.values()}
    paths.update(op["source"]["path"] for p in programs.values()
                 for op in p["operations"].values() if "source" in op)
    overview = data["overviews"][slug]
    payload = {
        "model": slug, "root": root, "programs": programs, "definitions": definitions,
        "graphs": graphs, "files": {p: data["files"][p] for p in sorted(paths)},
        "overviews": {slug: overview}, "library": LIBRARY_ANCHORS,
    }
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return f'''<div id="architecture-reader">
  <link rel="stylesheet" href="../../architecture-reader.css">
  <script type="application/json" id="reader-data">{serialized}</script>
  <div class="reader-toolbar">
    <button id="browse-layers" type="button" data-text="browseLayers" hidden>Explore decoder layer</button>
    <a class="action" id="reader-model-code" href="../../mechanisms.html?model={slug}#standard-token-to-logits" data-page-link><span data-zh="整机 PyTorch 实现">Model PyTorch implementation</span></a>
  </div>
  <div id="detail-nav" class="detail-nav" hidden>
    <nav id="breadcrumbs" aria-label="Architecture navigation"></nav>
    <label id="layer-control" hidden><span data-text="chooseLayerIndex">Layer index</span>
      <select id="layer-index" aria-label="Decoder layer index / Decoder 层索引"></select>
    </label>
  </div>
  <div id="diagram-parts" class="diagram-parts" role="group" aria-label="Diagram region" hidden>
    <button type="button" data-region="backbone" data-text="flowLabel" aria-pressed="true">Model dataflow</button>
    <button type="button" data-region="attention" aria-pressed="false">GQA</button>
    <button type="button" data-region="full" data-text="fullDiagram" aria-pressed="false">Full figure</button>
  </div>
  <div class="reader-layout">
    <div class="reader-diagram">
      <div id="layer-summary" class="layer-summary" hidden></div>
      <figure id="diagram" class="overview-figure">{overview["svg"]}</figure>
      <div id="calls" hidden></div>
    </div>
    <aside id="inspector" hidden>
      <h4 id="component"></h4>
      <p id="source-name"></p>
      <p id="reader-links"></p>
      <pre><code id="source-code"></code></pre>
      <details><summary data-text="ports">Tensor ports and configuration</summary><div id="ports"></div></details>
      <details id="binding-details" hidden><summary data-text="bindings">Parent call bindings</summary><div id="bindings"></div></details>
    </aside>
  </div>
  <script defer src="../../architecture-reader.js"></script>
</div>'''
