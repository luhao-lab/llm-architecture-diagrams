"""Publish source-bound sparse mechanism comparisons without importing torch."""
from __future__ import annotations

import json
from pathlib import Path

from llm_architecture_diagrams.paths import ROOT

PACKAGE = Path(__file__).parent
CODE = ("moe.py", "mla.py")
DATA = ("sparse.json", "sparse_validation.json")


def load_sparse(root=ROOT):
    from .publication import digest

    catalog = json.loads((root / "data/reference/sparse.json").read_text())
    report = json.loads((root / "data/reference/sparse_validation.json").read_text())
    for hashes in (catalog["source_files"], report["source_files"]):
        for file, sha in hashes.items():
            if digest(PACKAGE / file) != sha:
                raise ValueError(f"Sparse reference source changed: {file}")
    if catalog["compiler_sha256"] != digest(PACKAGE / "sparse_compile.py"):
        raise ValueError("Sparse reference compiler changed")
    if report["validator_sha256"] != digest(PACKAGE / "sparse_validation.py"):
        raise ValueError("Sparse reference validator changed")
    if report["oracle_helper_sha256"] != digest(root / "src/llm_architecture_diagrams/benchmarks/blind.py"):
        raise ValueError("Sparse reference oracle helper changed")
    for evidence in report["evidence"]:
        if digest(root / evidence["path"]) != evidence["sha256"]:
            raise ValueError("Pinned reference evidence changed")
    if not report["cases"] or not all(case["passed"] for case in report["cases"]):
        raise ValueError("Sparse reference validation did not pass")
    for family, catalog_bindings in (("moe", catalog["moe_bindings"]), ("mla", catalog["mla_models"])):
        expected = {b["model"]: b for b in report["bindings"][family]}
        if set(expected) != {b["model"] for b in catalog_bindings}:
            raise ValueError("Sparse reference binding coverage is inconsistent")
        for binding in catalog_bindings:
            model = binding["model"]
            directory = root / "data/models" / model
            record = json.loads((directory / "model.json").read_text())
            evidence = expected[model]
            if (evidence["config_sha256"] != binding["config_sha256"] or
                    digest(directory / "config.json") != binding["config_sha256"] or
                    digest(root / record["source_file"]) != evidence["source_sha256"]):
                raise ValueError(f"{model}: sparse reference binding is stale")
    variant_ids = {v["id"] for v in catalog["moe_variants"]}
    if any(b["variant"] not in variant_ids for b in catalog["moe_bindings"]):
        raise ValueError("A MoE binding points to a missing variant")
    return catalog, report


def asset_names(catalog):
    return (*CODE, *DATA,
            *(f'moe-{v["id"]}-{kind}.svg' for v in catalog["moe_variants"] for kind in v["views"]),
            *(f'{m["model"]}-{kind}.svg' for m in catalog["mla_models"] for kind in m["views"]))


def diagrams(catalog):
    source = catalog["source_files"]
    for v in catalog["moe_variants"]:
        d = v["dimensions"]
        title = f'{d["policy"]} · D={d["hidden"]} · E={d["experts"]} · K={d["top_k"]}'
        refs = [{"label": name, "sha256": source[name]} for name in ("moe.py", "decoder.py")]
        for kind, view in v["views"].items():
            yield f'moe-{v["id"]}-{kind}', title + (" · Router" if kind == "router" else " · MoE"), "moe", view["display_graph"], refs
    for m in catalog["mla_models"]:
        refs = [{"label": name, "sha256": source[name]} for name in ("mla.py", "attention.py", "primitives.py")]
        titles = {"mla": "MLA compressed-cache dataflow", "expanded": "MLA expanded K/V", "absorbed": "MLA absorbed projections"}
        for kind, view in m["views"].items():
            yield m["model"] + "-" + kind, titles[kind], "attention", view["display_graph"], refs


def render_panel(catalog, report, models):
    from .publication import selected_code
    from llm_architecture_diagrams.site.pages import h, translated as tr

    model_names = {m["id"]: m["name"] for m in models}
    variants = {v["id"]: v["dimensions"] for v in catalog["moe_variants"]}
    by_model = {b["model"]: b["variant"] for b in catalog["moe_bindings"]}
    by_variant = {key: [model_names[b["model"]] for b in catalog["moe_bindings"] if b["variant"] == key]
                  for key in variants}
    evidence = {b["model"]: b for b in report["bindings"]["moe"]}
    defaults = (by_model["qwen3_30b_a3b"], by_model["deepseek_v3_1"])
    rows = []
    for model, key in by_model.items():
        d = variants[key]
        groups = f'{d["selected_groups"]}/{d["groups"]}' if d["policy"] == "grouped-sigmoid" else "—"
        rows.append(f'<tr><th><a href="models/{h(model)}/">{h(model_names[model])}</a></th><td>{h(d["policy"])}</td><td>{d["hidden"]:,}</td><td>{d["experts"]}</td><td>{d["top_k"]}</td><td>{d["width"]:,}</td><td>{groups}</td><td>{d["shared"]}</td><td>{d["scaling"]:g}</td><td>{h(evidence[model]["configuration_status"])}</td></tr>')
    options = []
    for default in defaults:
        options.append("".join(f'<option value="{key}"{" selected" if key == default else ""}>{h(" / ".join(by_variant[key]))}</option>'
                               for key in variants))
    sections = []
    text = (PACKAGE / "moe.py").read_text()
    for kind, label in (("router", ("Router score and selection", "路由打分与选取")),
                        ("moe", ("Expert dispatch and aggregation", "专家分发与加权聚合"))):
        cards = []
        for key, d in variants.items():
            file = f"reference/moe-{key}-{kind}.svg"
            if kind == "router":
                if d["policy"] == "softmax":
                    call = f'SoftmaxRouter({d["hidden"]}, {d["experts"]}, {d["top_k"]}, normalize={d["normalize"]})'
                else:
                    call = (f'GroupedSigmoidRouter({d["hidden"]}, {d["experts"]}, {d["top_k"]},\n'
                            f'    groups={d["groups"]}, selected_groups={d["selected_groups"]},\n'
                            f'    normalize={d["normalize"]}, scaling={d["scaling"]})')
            else:
                shared = f'SwiGLU({d["hidden"]}, {d["width"] * d["shared"]})' if d["shared"] else "None"
                call = (f'SparseMoE(router,\n    ExpertBank({d["hidden"]}, {d["width"]}, {d["experts"]}),\n'
                        f'    shared={shared})')
            cards.append(f'<article class="reference-variant" data-sparse-variant="{key}"{" hidden" if key not in defaults else ""}><h4>{h(" / ".join(by_variant[key]))}</h4><a href="{file}"><img loading="lazy" src="{file}" alt="{h(label[0])}"></a><pre><code>{h(call)}</code></pre></article>')
        code_names = ({"SoftmaxRouter", "GroupedSigmoidRouter", "fp32_router_projection", "normalize_selected",
                       "cast_weights", "select_indices", "grouped_choice"} if kind == "router"
                      else {"ExpertBank", "SparseMoE"})
        sections.append(f'<section class="reference-mechanism"><h3>{tr(*label)}</h3><div class="reference-bindings" data-sparse-comparison>{"".join(cards)}</div><details open><summary>{tr("Shared executable code", "共享可执行代码")}</summary><pre class="reference-code"><code>{h(selected_code(text, code_names))}</code></pre></details></section>')

    count_moe = sum(c["mechanism"] == "moe" for c in report["cases"])
    panel = f'''<section id="standard-moe" class="reference-library">
<h2>{tr("Standard sparse MoE", "标准稀疏 MoE")}</h2>
<p>{tr("Eight reviewed model bindings share one ExpertBank and SparseMoE; identical parameter sets reuse the same compiled diagrams. The only router choices here are Softmax and grouped Sigmoid.", "八个模型绑定共用 ExpertBank 和 SparseMoE；参数一致的模型直接引用同一份图。当前路由策略为 Softmax 与分组 Sigmoid。")}</p>
<p class="reference-verified">{tr(f"{count_moe}/{count_moe} reduced source checks passed", f"{count_moe}/{count_moe} 个缩小张量源码对照通过")}</p>
<div class="reference-table-scroll"><table class="reference-table"><thead><tr><th>{tr("Model","模型")}</th><th>Router</th><th>Hidden</th><th>Experts</th><th>Top-K</th><th>{tr("Expert width","专家宽度")}</th><th>{tr("Selected groups","分组选择")}</th><th>{tr("Shared","共享专家")}</th><th>Scale</th><th>{tr("Config evidence","配置证据")}</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>
<p>{tr("Grouped Sigmoid uses corrected scores for group/expert selection, gathers weights from the original sigmoid scores, and scales after optional normalization. Shared experts execute on every token.", "Grouped Sigmoid 使用加 correction bias 的分数选择组和专家，从原始 sigmoid 分数 gather 权重，可选归一化后再乘 scale；共享专家对所有 Token 执行。")}</p>
<div class="reference-selectors"><label>{tr("Left model group","左侧模型组")}<select id="sparse-left">{options[0]}</select></label><label>{tr("Right model group","右侧模型组")}<select id="sparse-right">{options[1]}</select></label></div>
{"".join(sections)}
<p class="reference-note">{tr("The data-dependent expert dispatch is a reviewed semantic leaf during FX Meta compilation. The executable PyTorch code performs real selected-token dispatch and weighted index_add.", "FX Meta 编译将数据依赖的专家分发作为已核对的语义叶模块；实际 PyTorch 代码执行选中 Token 分发及加权 index_add。")}</p>
<div class="actions"><a class="action" href="reference/moe.py">moe.py</a><a class="action" href="#standard-swiglu">SwiGLU</a><a class="action" href="reference/sparse.json">{tr("Full IR","完整计算图 IR")}</a><a class="action" href="reference/sparse_validation.json">{tr("Source parity","源码数值报告")}</a></div>
</section>'''

    mla_record = catalog["mla_models"][0]
    d = mla_record["dimensions"]
    model = mla_record["model"]
    text = (PACKAGE / "mla.py").read_text()
    count_mla = sum(c["mechanism"] == "mla" for c in report["cases"])
    cards = []
    for mode, label in (("expanded", ("Expanded K/V", "展开 K/V")), ("absorbed", ("Projection absorption", "投影吸收"))):
        file = f"reference/{model}-{mode}.svg"
        cards.append(f'<article class="reference-variant"><h4>{tr(*label)}</h4><a href="{file}"><img loading="lazy" src="{file}" alt="{label[0]}"></a><pre><code>build_mla(config, mode="{mode}")</code></pre></article>')
    full = f"reference/{model}-mla.svg"
    cache = d["cache_elements_per_token"]
    expanded = d["expanded_kv_elements_per_token"]
    panel += f'''<section id="standard-mla" class="reference-library">
<h2>{tr("Standard MLA · DeepSeek V3.1", "标准 MLA · DeepSeek V3.1")}</h2>
<p class="reference-verified">{tr(f"{count_mla}/{count_mla} reduced source checks passed", f"{count_mla}/{count_mla} 个缩小张量数值对照通过")}</p>
<p>{tr("Both paths cache the same normalized KV latent and shared rotated key. Expansion creates per-head K/V after reading the compressed state; absorption moves W_K to the query and W_V after the weighted latent sum.", "两条路径使用相同的归一化 KV latent 和共享旋转 Key。展开版本读压缩状态后生成每头 K/V；吸收版本将 W_K 移至 Query，将 W_V 移至 latent 加权求和之后。")}</p>
<div class="reference-table-scroll"><table class="reference-table"><thead><tr><th>Q Rank</th><th>KV Rank</th><th>QK NoPE</th><th>RoPE</th><th>Value</th><th>Heads</th></tr></thead><tbody><tr><td>{d["q_rank"]}</td><td>{d["kv_rank"]}</td><td>{d["nope_dim"]}</td><td>{d["rope_dim"]}</td><td>{d["value_dim"]}</td><td>{d["heads"]}</td></tr></tbody></table></div>
<p>{tr(f"Logical compressed cache per token/layer at 2 bytes per element: {cache:,} elements = {2*cache:,} bytes. Expanded K/V payload if materialized: {expanded:,} elements = {2*expanded:,} bytes.", f"每 Token 每层逻辑压缩 Cache（每元素 2 字节）：{cache:,} 元素 = {2*cache:,} 字节。若展开 K/V，物化张量为 {expanded:,} 元素 = {2*expanded:,} 字节。")}</p>
<article class="reference-variant"><h3>{tr("Compressed state dataflow","压缩状态数据流")}</h3><a href="{full}"><img loading="lazy" src="{full}" alt="MLA compressed cache"></a></article>
<h3>{tr("Two arithmetic paths","两条数学计算路径")}</h3><div class="reference-bindings">{"".join(cards)}</div>
<details open><summary>{tr("Shared latent attention implementation","共享 Latent Attention 实现")}</summary><pre class="reference-code"><code>{h(selected_code(text, {"expand_latent_kv", "split_kv_weights", "absorb_query", "project_latent_context", "LatentKVAttention"}))}</code></pre></details>
<details><summary>{tr("Full projection / cache reference","完整投影与缓存实现")}</summary><pre class="reference-code"><code>{h(text)}</code></pre></details>
<p class="reference-note">{tr("Source parity covers reduced synthetic FP32 parameters, gradients, prepared RoPE inputs and logical cache updates; expanded BF16 forward was checked. Absorbed arithmetic equivalence is evaluated against the expanded pinned source in FP32. Actual serving kernels and DeepSeek V3.2 sparse indexing are outside this binding.", "数值对照覆盖缩小的 FP32 合成权重、梯度、调用方提供的 RoPE 因子、逻辑缓存更新，以及展开路径 BF16 Forward。吸收式与固定源码展开路径在 FP32 下对照。此绑定未覆盖真实服务 Kernel 或 DeepSeek V3.2 的稀疏索引。")}</p>
<div class="actions"><a class="action" href="reference/mla.py">mla.py</a><a class="action" href="reference/sparse.json">{tr("Complete FX IR","完整 FX IR")}</a><a class="action" href="reference/sparse_validation.json">{tr("Numerical report","数值报告")}</a></div>
</section>'''
    return panel
