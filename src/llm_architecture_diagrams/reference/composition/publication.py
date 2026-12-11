"""Publish and verify the same linked Dense graph artifacts without PyTorch."""

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

from llm_architecture_diagrams.paths import ROOT
from ..publication import digest
from .ports import key, verify_expansion

DIRECTORY = "reference/composition"
CATALOG = "dense_composition.json"
ACCEPTANCE = "composition_acceptance.json"
LABELS = {
    "model": ("Token to logits", "Token 到 Logits"),
    "stack": ("Decoder stack", "Decoder 层序列"),
    "block": ("Decoder block", "Decoder Block"),
    "gqa": ("Grouped-query attention", "分组查询注意力"),
    "core": ("Attention core", "Attention 核心"),
    "swiglu": ("SwiGLU", "SwiGLU"),
    "rmsnorm": ("RMSNorm", "RMSNorm"),
    "rope_factors": ("RoPE factors", "RoPE 频率因子"),
    "rope": ("RoPE rotation", "RoPE 旋转"),
}
PHASE_LABELS = {"prefill": ("Prefill", "预填充"), "decode": ("Decode", "逐 token 解码")}


def load(root=ROOT):
    catalog = json.loads((root / "data/reference" / CATALOG).read_text())
    if catalog["version"] != 2:
        raise ValueError("Unknown Dense composition manifest")
    for name, sha in catalog["source"].items():
        if digest(root / "src/llm_architecture_diagrams/reference" / name) != sha:
            raise ValueError(f"Dense composed graphs are stale: {name}")
    for model, item in catalog["models"].items():
        if digest(root / "data/models" / model / "config.json") != item["config_sha256"]:
            raise ValueError(f"Dense model binding is stale: {model}")
    programs, assets = catalog["programs"], catalog["assets"]
    definitions = catalog["definitions"]
    for definition_id, definition in definitions.items():
        source = definition["source"]
        if key(definition) != definition_id or digest(root / source["path"]) != source["sha256"]:
            raise ValueError("Component source binding differs from its definition")
    for program_id, program in programs.items():
        if key(program["invocation"]) != program_id:
            raise ValueError("Dense composition call identity is invalid")
        definition = definitions[program["definition"]]
        if definition["level"] != program["level"] or program["definition"] != program["invocation"]["definition"]:
            raise ValueError("Invocation does not match its component definition")
        verify_expansion(program, programs, program["dependencies"])
        if program["asset"] is not None and program["asset"] not in assets:
            raise ValueError("Dense composition call has no published asset")
    return catalog


def load_acceptance(root=ROOT):
    report = json.loads((root / "data/reference" / ACCEPTANCE).read_text())
    if report["version"] != 1 or len({row["model"] for row in report["models"]}) != 10:
        raise ValueError("Invalid composition acceptance report")
    for path, sha in report["sources"].items():
        if digest(root / path) != sha:
            raise ValueError(f"Composition acceptance is stale: {path}")
    for row in report["models"]:
        if digest(root / "data/models" / row["model"] / "config.json") != row["config_sha256"]:
            raise ValueError(f"Composition acceptance config is stale: {row['model']}")
    return report


def target(program_id):
    return f"calls/{program_id}.html"


def image(asset_id):
    return f"assets/{asset_id}.svg"


def children(program):
    return [op for op in program["operations"] if "child" in op]


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def render_asset(asset_id, asset, source, *, template=False):
    from copy import deepcopy
    from llm_architecture_diagrams.rendering.atlas import render_mechanism

    graph = deepcopy(asset["graph"])
    if template:
        for node in graph["nodes"]:
            node.pop("sub", None)
    spec = {"title": "Standard PyTorch · composed Dense reference",
            "sources": [{"label": source["symbol"], "sha256": source["sha256"]}]}
    module = {"id": asset_id, "title": LABELS[asset["level"]][0],
              "kind": "attention" if asset["level"] in {"core", "gqa", "rope", "rope_factors"} else "dense",
              "graph": graph}
    svg, audit, _ = render_mechanism(spec, module)
    return svg, audit


def _render(asset_id, asset, program, source, folder):
    from llm_architecture_diagrams.rendering.atlas import save_view
    from llm_architecture_diagrams.site.pages import h

    svg, audit = render_asset(asset_id, asset, source)
    boxes = {item["id"]: item["box"] for item in audit["nodes"]}
    links = []
    for op in children(program):
        if op["id"] not in boxes:
            raise ValueError(f"Rendered graph is missing child call {op['id']}")
        x, y, w, height = boxes[op["id"]]
        links.append(f'<a href="../{target(op["child"])}" target="_top" aria-label="{h(op["target"])}">'
                     f'<rect x="{x}" y="{y}" width="{w}" height="{height}" fill="transparent" pointer-events="all"/></a>')
    svg = svg.replace("</svg>", "".join(links) + "</svg>")
    with TemporaryDirectory() as scratch:
        quality = save_view(svg, Path(scratch) / "view.svg", audit)
    if quality["quality"] != "passed":
        raise ValueError(f"Dense composition geometry failed for {asset['level']}: {quality['defects']}")
    _write(folder / image(asset_id), svg)


def _calls_page(program, catalog):
    from llm_architecture_diagrams.site.pages import h, page, translated

    en, chinese = LABELS[program["level"]]
    title = translated(en, chinese)
    links = []
    child_ids = Counter(item["child"] for item in children(program))
    for child_id, count in child_ids.items():
        child = catalog["programs"][child_id]
        label = translated(*LABELS[child["level"]])
        count_label = f" × {count}" if count > 1 else ""
        links.append(f'<li><a data-page-link href="{child_id}.html">{label}</a>{count_label}</li>')
    asset = ""
    if program["asset"]:
        uri = "../" + image(program["asset"])
        asset = (f'<object type="image/svg+xml" data="{uri}" aria-label="{h(en)}" '
                 f'style="width:100%;display:block"><img src="{uri}" alt="{h(en)}"></object>'
                 f'<p><a href="{uri}">SVG</a></p>')
    rows = []
    for index, op in enumerate(children(program)):
        inputs = "".join(f"<li><code>{h(p)}</code> ← <code>{h(origin)}</code></li>"
                         for p, origin in op["inputs"].items())
        outputs = "".join(f"<li><code>{h(p)}</code> · {h(v['shape'])} · {h(v['dtype'])}</li>"
                          for p, v in op["outputs"].items())
        rows.append(f"<details><summary>{index + 1}. {h(op['target'])}</summary>"
                    f"<ul>{inputs}{outputs}</ul></details>")
    phase = translated(*PHASE_LABELS[program["invocation"]["phase"]])
    body = (f'<p><a data-page-link href="../index.html">{translated("Dense composition", "Dense 图组件")}</a></p>'
            f'<h1>{title}</h1><p>{phase} · {translated("Logical Meta Tensor trace", "Meta Tensor 逻辑执行图")}</p>'
            f'{asset}<ul>{"".join(links)}</ul>{"".join(rows)}')
    return page(en, body, relative="../../../")


def _index(catalog, models):
    from llm_architecture_diagrams.site.pages import h, page, translated

    picks = []
    for model, record in catalog["models"].items():
        links = " · ".join(f'<a data-page-link href="{target(program)}">{translated(*PHASE_LABELS[phase])}</a>'
                           for phase, program in record["phases"].items())
        picks.append(f"<li><strong>{h(models.get(model, model))}</strong> · {links}</li>")
    variants = "".join(f'<li><a href="{image(asset)}">{h(label)}</a></li>'
                       for label, asset in catalog["comparison"].items())
    entry = translated("Open model and code workbench", "打开架构与代码工作台")
    body = (f'<h1>{translated("Dense Attention composition", "Dense Attention 图组件")}</h1>'
            f'<p><a href="workbench.html">{entry}</a></p>' 
            f'<ul>{"".join(picks)}</ul><h2>{translated("Same layout, different head counts", "相同布局，不同头数")}</h2>'
            f'<ul>{variants}</ul><p><a href="{CATALOG}">{translated("Download typed call graph", "下载带端口的调用图")}</a></p>')
    return page("Dense Attention composition", body, relative="../../")


def expected_pages(root, catalog):
    folder = root / DIRECTORY
    return {folder / "index.html", folder / "workbench.html", *(folder / target(p) for p in catalog["programs"])}


def publish(output, models, catalog):
    from .workbench import render

    folder = output / DIRECTORY
    programs = catalog["programs"]
    owners = {program["asset"]: program for program in programs.values() if program["asset"]}
    for asset_id, asset in catalog["assets"].items():
        owner = owners[asset_id]
        _render(asset_id, asset, owner, catalog["definitions"][owner["definition"]]["source"], folder)
    for program_id, program in programs.items():
        _write(folder / target(program_id), _calls_page(program, catalog))
    _write(folder / "index.html", _index(catalog, {model["id"]: model["name"] for model in models}))
    _write(folder / "workbench.html", render(catalog, ROOT))
    _write(folder / CATALOG, (ROOT / "data/reference" / CATALOG).read_text())
    _write(folder / ACCEPTANCE, (ROOT / "data/reference" / ACCEPTANCE).read_text())


def verify(root, catalog):
    directory = root / DIRECTORY
    if digest(directory / CATALOG) != digest(ROOT / "data/reference" / CATALOG):
        raise AssertionError("Published Dense call graph differs from reviewed input")
    if digest(directory / ACCEPTANCE) != digest(ROOT / "data/reference" / ACCEPTANCE):
        raise AssertionError("Published acceptance report differs from its reviewed snapshot")
    from .workbench import render

    if (directory / "workbench.html").read_text() != render(catalog, ROOT):
        raise AssertionError("Workbench differs from the traced component catalog")
    for program_id, program in catalog["programs"].items():
        path = directory / target(program_id)
        if not path.is_file():
            raise AssertionError(f"Dense call page missing: {program_id}")
        if program["asset"]:
            svg = ET.parse(directory / image(program["asset"]))
            uris = [a.get("href") for a in svg.iter("{http://www.w3.org/2000/svg}a")]
            expected = ["../" + target(op["child"]) for op in children(program)]
            if uris != expected:
                raise AssertionError("Published SVG links differ from the traced child calls")
    from .embedded import LIBRARY_ANCHORS

    mechanism_page = (root / "mechanisms.html").read_text()
    for anchor in set(LIBRARY_ANCHORS.values()):
        if f'id="{anchor}"' not in mechanism_page:
            raise AssertionError(f"Shared-library section missing: {anchor}")
    for model in catalog["models"]:
        html = (root / "models" / model / "index.html").read_text()
        marker = '<script type="application/json" id="reader-data">'
        if marker not in html:
            raise AssertionError(f"{model} has no in-page composed graph entry")
        payload = json.loads(html.split(marker, 1)[1].split("</script>", 1)[0])
        if payload["model"] != model or payload["library"] != LIBRARY_ANCHORS:
            raise AssertionError(f"{model} has incorrect reader bindings")
        for path, lines in payload["files"].items():
            published = root / "reference" / Path(path).name
            if published.read_text().splitlines() != lines:
                raise AssertionError(f"{model} reader and shared library source differ: {path}")
