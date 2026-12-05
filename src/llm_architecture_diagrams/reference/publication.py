"""Publish the compiled reference library without an installed PyTorch runtime."""
from __future__ import annotations

import ast
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from llm_architecture_diagrams.paths import ROOT

PACKAGE = Path(__file__).parent
CODE_ASSETS = ("__init__.py", "attention.py", "primitives.py", "decoder.py")
DATA_ASSETS = ("attention.json", "attention_validation.json", "decoder.json", "decoder_validation.json")
VIEW_LABELS = {
    "gqa": ("Full GQA", "完整 GQA"),
    "swiglu": ("SwiGLU", "SwiGLU"),
    "decoder_layer": ("Pre-Norm DecoderLayer", "Pre-Norm DecoderLayer"),
    "model": ("Token-to-logits", "Token 到 Logits"),
}


def asset_names(catalog, dense):
    return (*CODE_ASSETS, *DATA_ASSETS, *(v["name"] + ".svg" for v in catalog["variants"]),
            *(record["model"] + "-" + kind + ".svg" for record in dense["models"] for kind in record["views"]))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(root=ROOT):
    folder = root / "data/reference"
    catalog = json.loads((folder / "attention.json").read_text())
    report = json.loads((folder / "attention_validation.json").read_text())
    if catalog["source_sha256"] != digest(PACKAGE / "attention.py"):
        raise ValueError("Reference graph is stale: attention.py changed")
    if catalog["primitives_sha256"] != digest(PACKAGE / "primitives.py") or report["primitives_sha256"] != catalog["primitives_sha256"]:
        raise ValueError("Reference primitive source changed")
    if catalog["compiler_sha256"] != digest(PACKAGE / "compile.py"):
        raise ValueError("Reference graph is stale: compiler changed")
    if catalog["fx_compiler_sha256"] != digest(PACKAGE / "fx_ir.py"):
        raise ValueError("Reference graph is stale: shared FX compiler changed")
    if report["source_sha256"] != catalog["source_sha256"] or report["validator_sha256"] != digest(PACKAGE / "validation.py"):
        raise ValueError("Reference source-parity report is stale")
    if report["oracle_helper_sha256"] != digest(root / "src/llm_architecture_diagrams/benchmarks/blind.py"):
        raise ValueError("Reference source extraction helper changed")
    if not report["cases"] or not all(case["passed"] for case in report["cases"]):
        raise ValueError("Reference source parity did not pass")
    for binding in report["bindings"]:
        folder = root / "data/models" / binding["model"]
        record = json.loads((folder / "model.json").read_text())
        if (digest(folder / "config.json") != binding["config_sha256"] or
                digest(root / record["source_file"]) != binding["source_sha256"]):
            raise ValueError(f'{binding["model"]}: reference binding is stale')
    return catalog, report


def load_decoder(root=ROOT):
    folder = root / "data/reference"
    catalog = json.loads((folder / "decoder.json").read_text())
    report = json.loads((folder / "decoder_validation.json").read_text())
    for files in (catalog["source_files"], report["source_files"]):
        for name, sha in files.items():
            if digest(PACKAGE / name) != sha:
                raise ValueError(f"Dense reference source is stale: {name}")
    if catalog["compiler_sha256"] != digest(PACKAGE / "decoder_compile.py"):
        raise ValueError("Dense reference compiler changed")
    if report["validator_sha256"] != digest(PACKAGE / "decoder_validation.py"):
        raise ValueError("Dense decoder validator changed")
    if report["oracle_helper_sha256"] != digest(root / "src/llm_architecture_diagrams/benchmarks/blind.py"):
        raise ValueError("Dense reference source extraction helper changed")
    evidence = report["rope_evidence"]
    if digest(root / evidence["path"]) != evidence["sha256"]:
        raise ValueError("Pinned RoPE evidence changed")
    if not report["cases"] or not all(case["passed"] for case in report["cases"]):
        raise ValueError("Dense reference validation did not pass")
    bindings = {binding["model"]: binding for binding in report["bindings"]}
    if set(bindings) != {m["model"] for m in catalog["models"]}:
        raise ValueError("Dense reference model coverage is inconsistent")
    for model in catalog["models"]:
        binding = bindings[model["model"]]
        folder = root / "data/models" / model["model"]
        record = json.loads((folder / "model.json").read_text())
        if (model["config_sha256"] != binding["config_sha256"] or
                digest(folder / "config.json") != binding["config_sha256"] or
                digest(root / record["source_file"]) != binding["source_sha256"]):
            raise ValueError(f'{model["model"]}: dense reference binding is stale')
    return catalog, report


def selected_code(source, names):
    lines = source.splitlines()
    return "\n\n".join("\n".join(lines[node.lineno - 1:node.end_lineno])
                        for node in ast.parse(source).body if getattr(node, "name", "") in names)


def core_code(source):
    """Display real implementation code, extracted by AST instead of copying it."""
    names = {"repeat_kv", "qk_scores", "apply_mask", "attention_probabilities", "weighted_values", "AttentionCore"}
    return selected_code(source, names)


def publish(output, models):
    from llm_architecture_diagrams.rendering.atlas import render_mechanism, save_view

    catalog, report = load()
    dense, dense_report = load_decoder()
    from . import sparse_publication as sparse
    sparse_catalog, sparse_report = sparse.load_sparse()
    destination = output / "reference"
    destination.mkdir(parents=True, exist_ok=True)
    for name in (*CODE_ASSETS, *sparse.CODE):
        shutil.copy2(PACKAGE / name, destination / name)
    for name in (*DATA_ASSETS, *sparse.DATA):
        shutil.copy2(ROOT / "data/reference" / name, destination / name)

    names = {m["id"]: m["name"] for m in models}
    diagrams = [
        (variant["name"], variant["name"] + " attention core", "attention", variant["graph"],
         [{"label": "attention.py", "sha256": catalog["source_sha256"]}])
        for variant in catalog["variants"]
    ]
    diagrams.extend(
        (record["model"] + "-" + kind, names[record["model"]] + " · " + VIEW_LABELS[kind][0],
         "attention" if kind == "gqa" else "dense", view["display_graph"],
         [{"label": name, "sha256": dense["source_files"][name]} for name in ("attention.py", "primitives.py", "decoder.py")])
        for record in dense["models"] for kind, view in record["views"].items()
    )
    diagrams.extend(sparse.diagrams(sparse_catalog))
    with tempfile.TemporaryDirectory() as temporary:
        for name, title, kind, graph, sources in diagrams:
            spec = {"title": "Standard PyTorch · FX traced reference",
                    "sources": sources}
            module = {"id": name.lower(), "title": title, "kind": kind, "graph": graph}
            svg, geometry, _ = render_mechanism(spec, module)
            path = Path(temporary) / (name + ".svg")
            quality = save_view(svg, path, geometry)
            if quality["quality"] != "passed":
                raise ValueError(f"Reference diagram geometry failed: {name}")
            shutil.copy2(path, destination / path.name)
    manifest = {name: digest(destination / name) for name in (*asset_names(catalog, dense), *sparse.asset_names(sparse_catalog))}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return render_panel(catalog, report, models) + render_dense_panel(dense, dense_report, models) + sparse.render_panel(sparse_catalog, sparse_report, models)


def render_panel(catalog, report, models):
    from llm_architecture_diagrams.site.pages import h, translated as tr

    source = (PACKAGE / "attention.py").read_text()
    names = {m["id"]: m["name"] for m in models}
    variants = []
    rows = []
    for variant in catalog["variants"]:
        name = variant["name"]
        file = f"reference/{name}.svg"
        variants.append(f'<article class="reference-variant"><h3>{name}</h3><a href="{file}"><img loading="lazy" src="{file}" alt="{name} FX calculation graph"></a></article>')
        rows.append(f'<tr><th>{name}</th><td>{variant["heads"]}</td><td>{variant["kv_heads"]}</td><td>{variant["group_size"]}:1</td><td>{variant["state_bytes_per_token"]:,} B</td></tr>')
    bindings = []
    for binding in report["bindings"]:
        model = binding["model"]
        args = f'{binding["hidden_size"]}, {binding["num_attention_heads"]}, {binding["num_key_value_heads"]}, {binding["head_dim"]}'
        constructor = f'GQA({args},\n    bias={binding["bias"]},\n    qk_norm_eps={binding["qk_norm_eps"]},\n    dropout={binding["dropout"]})'
        bindings.append(f'<article class="reference-binding"><h3><a data-page-link href="models/{h(model)}/#mechanisms-gqa">{h(names[model])}</a></h3><pre><code>{h(constructor)}</code></pre><a href="{h(binding["source_url"])}">{tr("Pinned source", "固定版本原始源码")}</a></article>')
    count = len(report["cases"])
    return f'''<section id="standard-gqa" class="reference-library">
<h2>{tr("Standard PyTorch mechanism library", "标准 PyTorch 机制库")}</h2>
<h3>{tr("Grouped-query attention · MHA / GQA / MQA", "分组查询注意力 · MHA / GQA / MQA")}</h3>
<p>{tr("One executable attention core, three parameterizations. Diagrams are compiled from its FX data dependencies; shape propagation uses meta tensors.", "三种变体共用一个可执行 Attention Core。图中的数据依赖来自 FX 追踪，张量形状由 Meta Tensor 推导。")}</p>
<p class="reference-verified">{tr(f"{count}/{count} reduced source-parity checks passed", f"{count}/{count} 个缩小张量的源码数值对照通过")}</p>
<div class="reference-table-scroll"><table class="reference-table"><thead><tr><th>{tr("Variant","变体")}</th><th>Q heads</th><th>KV heads</th><th>{tr("Group ratio","分组比例")}</th><th>{tr("KV bytes/token/layer","每 Token 每层 KV 字节数")}</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<p class="reference-note">{tr("Example: B=1, T=2, S=5, head_dim=64. KV state is logical BF16/FP16 storage before head broadcast; the trace displays float32 arithmetic dependencies.", "示例 B=1、T=2、S=5、head_dim=64。KV 为广播前 BF16/FP16 逻辑存储。计算图展示 Float32 张量的运算依赖。")}</p>
<div class="reference-variants">{''.join(variants)}</div>
<h3>{tr("Shared executable implementation", "共享的可执行代码")}</h3>
<pre class="reference-code"><code>{h(core_code(source))}</code></pre>
<details><summary>{tr("Full GQA reference: projections, Q/K RMSNorm, RoPE and logical KV cache", "完整 GQA 实现：投影、Q/K RMSNorm、RoPE、逻辑 KV Cache")}</summary><pre class="reference-code"><code>{h(source)}</code></pre></details>
<h3>{tr("Model-specific composition", "模型参数与机制组合对比")}</h3>
<p>{tr("Both models use the same GQA class. Qwen3 additionally enables per-head Q/K RMSNorm. Position factors and additive masks are provided by the caller.", "两个模型使用同一个 GQA 类。Qwen3 额外启用每头 Q/K RMSNorm。位置编码因子和 Additive Mask 由调用方提供。")}</p>
<div class="reference-bindings">{''.join(bindings)}</div>
<p class="reference-note">{tr("Validation scope: reduced FP32 CPU inputs, pinned eager forward methods, caller-supplied RoPE and mask, logical cache append; compared outputs, cache and gradients. The graphs above show the shared core. Full GQA, decoder blocks and model graphs are below.", "数值验证范围：缩小的 FP32 CPU 张量、固定版本 Eager Forward、调用方提供 RoPE 因子和 Mask、逻辑 Cache 追加。对比输出、Cache 与梯度。上面的图展示共享 Attention Core；完整 GQA、Decoder Block 和整机图见下方。")}</p>
<div class="actions"><a class="action" href="reference/attention.py">{tr("Download PyTorch", "下载 PyTorch 代码")}</a><a class="action" href="reference/attention.json">{tr("FX graph JSON", "FX 计算图 JSON")}</a><a class="action" href="reference/attention_validation.json">{tr("Source-parity report", "源码数值对照报告")}</a></div>
</section>'''



def render_dense_panel(catalog, report, models):
    from llm_architecture_diagrams.site.pages import h, translated as tr

    names = {m["id"]: m["name"] for m in models}
    source = {name: (PACKAGE / name).read_text() for name in ("attention.py", "primitives.py", "decoder.py")}
    bindings = {binding["model"]: binding for binding in report["bindings"]}
    rows = []
    for record in catalog["models"]:
        model = record["model"]
        b, dimensions = bindings[model], record["dimensions"]
        rope = f'{b["rope_type"]} · θ={b["rope_theta"]:,g}'
        tied = tr("Shared", "共享") if b["tie_word_embeddings"] else tr("Independent", "独立")
        qk_norm = tr("Per-head", "每头") if b["qk_norm"] else "—"
        rows.append(f'<tr><th><a href="models/{h(model)}/">{h(names[model])}</a></th><td>{record["parameter_layers"]}</td><td>{dimensions["hidden"]:,}</td><td>{dimensions["heads"]}/{dimensions["kv_heads"]}</td><td>{dimensions["intermediate"]:,}</td><td>{qk_norm}</td><td>{h(rope)}</td><td>{tied}</td></tr>')

    code_sections = {
        "gqa": selected_code(source["attention.py"], {"GQA"}),
        "swiglu": selected_code(source["decoder.py"], {"SwiGLU"}),
        "decoder_layer": selected_code(source["decoder.py"], {"DecoderLayer"}),
        "model": selected_code(source["decoder.py"], {"DecoderStack", "DecoderLM", "build_dense_decoder"}),
    }
    def invocation(kind, record):
        b = bindings[record["model"]]
        d = record["dimensions"]
        eps = b["rms_norm_eps"] if b["qk_norm"] else None
        gqa = (f'GQA({d["hidden"]}, {d["heads"]}, {d["kv_heads"]}, {d["head_dim"]}, '
               f'bias={b["attention_bias"]}, qk_norm_eps={eps}, dropout={b["attention_dropout"]})')
        ffn = f'SwiGLU({d["hidden"]}, {d["intermediate"]}, bias={b["mlp_bias"]})'
        norm = f'RMSNorm({d["hidden"]}, {b["rms_norm_eps"]})'
        if kind == "gqa":
            return gqa
        if kind == "swiglu":
            return ffn
        if kind == "decoder_layer":
            return (f'DecoderLayer(\n    attention={gqa},\n    ffn={ffn},\n'
                    f'    attention_norm={norm},\n    ffn_norm={norm},\n)')
        return (f'# layers={b["layers"]}, vocab={b["vocab_size"]}, tied={b["tie_word_embeddings"]}\n'
                'build_dense_decoder(config)')

    sections = []
    default_models = ("llama_3_1_8b", "qwen3_4b")
    options = []
    for default in default_models:
        options.append("".join(
            f'<option value="{h(record["model"])}"{" selected" if record["model"] == default else ""}>{h(names[record["model"]])}</option>'
            for record in catalog["models"]))
    selectors = f'<div class="reference-selectors"><label>{tr("Left model", "左侧模型")}<select id="reference-left">{"".join(options[0])}</select></label><label>{tr("Right model", "右侧模型")}<select id="reference-right">{"".join(options[1])}</select></label></div>'
    anchors = {"gqa": "standard-full-gqa", "swiglu": "standard-swiglu",
               "decoder_layer": "standard-decoder-layer", "model": "standard-token-to-logits"}
    for kind, (english, chinese) in VIEW_LABELS.items():
        views = []
        for record in catalog["models"]:
            model = record["model"]
            file = f'reference/{model}-{kind}.svg'
            views.append(f'<article class="reference-variant" data-reference-variant="{h(model)}"{" hidden" if model not in default_models else ""}><h4>{h(names[model])}</h4><a href="{h(file)}"><img loading="lazy" src="{h(file)}" alt="{h(names[model] + " " + english)}"></a><pre><code>{h(invocation(kind, record))}</code></pre></article>')
        sections.append(f'<section id="{anchors[kind]}" class="reference-mechanism"><h3>{tr(english, chinese)}</h3><div class="reference-bindings" data-reference-comparison>{"".join(views)}</div><details{" open" if kind in ("swiglu", "decoder_layer") else ""}><summary>{tr("Shared PyTorch implementation", "查看共享 PyTorch 实现")}</summary><pre class="reference-code"><code>{h(code_sections[kind])}</code></pre></details></section>')
    count = len(report["cases"])
    primitives_code = selected_code(source["primitives.py"], {"RMSNorm", "inverse_frequencies", "llama3_scale_frequencies", "RotaryEmbedding", "apply_rotary", "apply_rotary_pair"})
    return f'''<section id="standard-decoder" class="reference-library">
<h2>{tr("Composable dense decoder", "可组合的标准 Decoder")}</h2>
<p>{tr("All five source-reviewed models use the same GQA, SwiGLU, DecoderLayer and DecoderLM classes. All graphs are generated by the same FX compiler using the actual model configuration on the meta device.", "五个已核对源码的模型共用 GQA、SwiGLU、DecoderLayer 与 DecoderLM。所有图均由同一 FX 编译器使用实际模型配置在 Meta Device 上生成。")}</p>
<p class="reference-verified">{tr(f"{count}/{count} reduced decoder checks passed", f"{count}/{count} 个缩小模型数值对照通过")}</p>
<div class="reference-table-scroll"><table class="reference-table"><thead><tr><th>{tr("Model","模型")}</th><th>{tr("Layers","层数")}</th><th>Hidden</th><th>Q/KV</th><th>FFN</th><th>QK Norm</th><th>RoPE</th><th>{tr("Embedding / head","词嵌入与输出头")}</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>
<p class="reference-note">{tr("Shape scenario B=1, T=2, past=3. Diagrams focus on the primary output; the downloadable FX IR also includes the complete attention weights and per-layer KV outputs.", "形状场景 B=1、T=2、历史 3 Token。图展示主输出路径，下载的 FX IR 还包含完整 Attention Weights 与逐层 KV 输出。")}</p>
<div class="actions"><a class="action" href="#standard-full-gqa">GQA</a><a class="action" href="#standard-swiglu">SwiGLU</a><a class="action" href="#standard-decoder-layer">DecoderLayer</a><a class="action" href="#standard-token-to-logits">Token → Logits</a></div>
{selectors}
{"".join(sections)}
<details id="standard-primitives"><summary>{tr("Shared RMSNorm and RoPE implementation", "共享 RMSNorm 与 RoPE 实现")}</summary><pre class="reference-code"><code>{h(primitives_code)}</code></pre></details>
<p class="reference-note">{tr("Source parity uses reduced synthetic CPU weights and an explicit causal mask/cache fixture, with pinned forward methods. It verifies logits, state, gradients, BF16 forward and incremental consistency. Actual checkpoint weights and serving kernels have not been loaded.", "数值对照使用缩小的 CPU 合成权重、显式因果 Mask／Cache 测试件及固定源码 Forward。验证 Logits、状态、梯度、BF16 Forward 和增量一致性。尚未加载真实 checkpoint 权重和推理 Kernel。")}</p>
<div class="actions"><a class="action" href="reference/decoder.py">decoder.py</a><a class="action" href="reference/primitives.py">primitives.py</a><a class="action" href="reference/attention.py">attention.py</a><a class="action" href="reference/decoder.json">{tr("Complete FX IR", "完整 FX IR")}</a><a class="action" href="reference/decoder_validation.json">{tr("Source-parity report", "源码数值报告")}</a><a class="action" href="{h(report["rope_evidence"]["source_url"])}">{tr("Pinned RoPE source", "固定 RoPE 原始源码")}</a></div>
</section>'''


def verify(output):
    catalog, _ = load()
    dense, _ = load_decoder()
    from . import sparse_publication as sparse
    sparse_catalog, _ = sparse.load_sparse()
    folder = output / "reference"
    manifest = json.loads((folder / "manifest.json").read_text())
    assets = (*asset_names(catalog, dense), *sparse.asset_names(sparse_catalog))
    if set(manifest) != set(assets) or manifest != {name: digest(folder / name) for name in assets}:
        raise AssertionError("Reference publication manifest differs from emitted artifacts")
    for name in (*CODE_ASSETS, *sparse.CODE):
        if manifest[name] != digest(PACKAGE / name):
            raise AssertionError("Published PyTorch code differs from the compiled source")
    for name in (*DATA_ASSETS, *sparse.DATA):
        if manifest[name] != digest(ROOT / "data/reference" / name):
            raise AssertionError("Published reference metadata differs from the reviewed input")
