"""Build source-bound, browsable mechanism pages from the frozen unified IR.

Publication is torch-free. The numerical CI regenerates the catalog from
executable reference modules; this module only renders dependency-preserving
views and publishes reviewed source/validation metadata.
"""
from __future__ import annotations

import ast
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import re
import shutil
import tempfile

from llm_architecture_diagrams.paths import ROOT
from .publication import digest, selected_code

PACKAGE = Path(__file__).parent
INPUT = "extended_ir.json"
DEST = "reference/extended"

FAMILY_LABELS = {
    "ffn": ("Feed-forward networks", "前馈网络 FFN"),
    "router": ("Expert routing", "专家路由"),
    "moe": ("Mixture of experts", "混合专家 MoE"),
    "full_attention_decoder": ("Full-attention text decoders", "全注意力文本 Decoder"),
    "delta-rule-step": ("Delta Rule state update", "Delta Rule 状态更新"),
    "GQA variants": ("GQA variants", "GQA 变体"),
    "Gemma4 GQA": ("Gemma4 GQA", "Gemma4 GQA"),
    "KV compression pooling": ("KV compression pooling", "KV 压缩池化"),
    "Compressed index selection": ("Compressed index selection", "压缩索引选择"),
    "Compressed sparse attention": ("Compressed sparse attention", "压缩稀疏注意力"),
    "Composed DSA decoder": ("Composed DSA decoder", "组合式 DSA Decoder"),
    "Composed MoE decoder": ("Composed MoE decoder", "组合式 MoE Decoder"),
    "Hybrid Qwen decoder": ("Hybrid Qwen decoder", "Qwen 混合 Decoder"),
    "gpt_oss_decoder": ("GPT-OSS decoder", "GPT-OSS Decoder"),
    "Attention residual": ("Attention residual", "注意力残差"),
    "Loop transformer": ("Loop transformer", "循环 Transformer"),
    "Hyper-connections": ("Hyper-connections", "超连接"),
    "Per-layer embedding": ("Per-layer embedding", "逐层 Embedding"),
    "causal-conv": ("Causal convolution", "因果卷积"),
    "gdn": ("Gated DeltaNet", "Gated DeltaNet"),
    "kda": ("Key-wise Delta Attention", "Key-wise Delta Attention"),
    "mamba2": ("Mamba-2 state-space model", "Mamba-2 状态空间模型"),
}

# Short mathematical explanations of the corresponding implemented forwards.
# They are presentation text only (never used as the graph / numerical oracle).
MATH_SUMMARIES = {
    "geglu_tanh": "g = GELU_tanh(W_g x); u = W_u x\ny = W_d (g ⊙ u)",
    "relu2_ffn": "h = max(W_up x, 0)²\ny = W_down h",
    "clipped_swiglu_hy": "g = min(W_g x, L); u = clamp(W_u x, −L, L)\ny = W_d (SiLU(g) ⊙ u)",
    "gpt_oss_affine_swiglu": "g = min(W_g x + b_g, L); u = clamp(W_u x + b_u, −L, L)\ny = W_d ((g ⊙ σ(αg)) ⊙ (u + c)) + b_d",
    "logit_topk_router": "z = Wx + b; I = TopK(z)\nw = softmax(z[I])",
    "sigmoid_correction_router": "s = σ(float(z)); I = TopK(s + correction_bias)\nw = scale × normalize(s[I])",
    "fp32_softmax_router": "p = softmax(float(Wx)); I = TopK(p)\nw = normalize(p[I]) in FP32",
    "qwen_gated_shared_moe": "y = Σ_i w_i E_i(x) + σ(w_gate x) ⊙ E_shared(x)",
    "nemotron_latent_moe": "I,w = router(x); z = W_down x\ny = W_up(Σ_i w_i E_i(z)) + E_shared(x)",
    "deepseek_v4_hash_moe": "I = token_to_experts[token_id]; w = scale × normalize(score(Wx)[I])\nThe hash chooses IDs, not weights.",
    "deepseek_v4_score_moe": "s = score(Wx / temperature); I = TopK(s + correction_bias)\nw = scale × (optional normalization of s[I])",
    "deepseek_pre_down_weighted_expert": "g = upper_clamp(W_g x); u = symmetric_clamp(W_u x)\ny_i = W_d cast_x(w_i × (SiLU(g.float()) ⊙ u.float()))",
    "delta_rule_scalar_step": "P = exp(g) S_prev\nδ = β (v − kᵀP)\nS = P + k ⊗ δ\ny = qᵀS",
    "delta_rule_keywise_step": "P = diag(exp(g)) S_prev\nδ = β (v − kᵀP)\nS = P + k ⊗ δ\ny = qᵀS",
    "glm4-partial-gqa": "q = RoPE_partial(Nq(Wq x)); k = RoPE_partial(Nk(Wk x))\nK ← append(K, k); V ← append(V, Wv x)\nA = softmax(q Kᵀ / √d + mask); y = Wo(A V)\nNq, Nk are identity when disabled.",
    "qwen-output-gated-gqa": "q, g = split_per_head(Wqg x)\nA = softmax(RoPE(Nq(q)) Kᵀ / √d + mask)\ny = Wo(merge_heads(A V) ⊙ sigmoid(g))",
    "gpt-oss-sink-gqa": "z = q Kᵀ / √d + mask\np = softmax([z, sink])[..., :-1]\ny = Wo(p V); the sink adds probability mass but has no value.",
    "gemma4-k-equals-v": "r = Wkv x; k = RoPE(Nk(r)); v = Nv(r)\nK,V append independently; sharing the raw projection does not tie their final values.",
    "gemma4-kv-reader": "q = RoPE(Nq(Wq x)); K,V = current owner state\ny = Wo(softmax(q Kᵀ / √d + mask) V)\nNo second K/V projection or persistent allocation.",
    "deepseek-v32-dsa": "score(t,s) = Σ_h w(t,h) ReLU(qidx(t,h)ᵀ kidx(s) / √d_idx)\nI = TopK(score | causal visibility)\nMLA attention is restricted to I; KV and index keys are distinct logical caches.",
    "glm-dsa-index-owner": "score(t,s) = Σ_h w(t,h) ReLU(qidx(t,h)ᵀ kidx(s) / √d_idx)\nI = TopK(score | causal visibility)\nThe owner publishes the selected physical index IDs.",
    "glm-dsa-index-reader": "I = owner selection; K,V = this layer's expanded MLA KV\ny = Wo(softmax(Q K_Iᵀ / √d) V_I)\nRead I without constructing another indexer or index-key cache.",
    "v4-csa-pool": "v_i = Wkv x_i; a_i = Wgate x_i + APE_i\nz = RMSNorm(Σ_i softmax_i(a)_i ⊙ v_i)\nOverlap concatenates previous-group first channels and current-group second channels before featurewise pooling.",
    "v4-hca-pool": "v_i = Wkv x_i; a_i = Wgate x_i + APE_i\nz_g = RMSNorm(Σ_{i in group g} softmax_i(a)_i ⊙ v_i)\nOnly complete groups produce a new latent.",
    "v41-csa2-pool": "z_g = RMSNorm(Σ_i softmax_i(Wgate x_i + APE_i)_i ⊙ Wkv x_i)\nk_idx,g = Widx z_g (before rotating main latent)\nFor ratio=1, z_i = RMSNorm(Wkv x_i).",
    "v41-hierarchical-index": "coarse(block) = max(score_i for slots i in block)\nC = TopK_blocks(coarse), with newest block forced into the candidate set\nI = TopK_slots(masked score); group j becomes visible when (j+1)R−1 ≤ query_pos.",
    "compressed-shared-kv-core": "r_I = gather(shared KV, I)\nz = q r_Iᵀ / √d; p = softmax([z, sink])[..., :-1]\ny = Σ_i p_i r_{I_i}\nInvalid positions have zero contribution; duplicate indices count twice.",
    "v4-window-projection": "q = RoPE(Wqb RMSNorm(Wqa x)); r = RoPE(RMSNorm(Wkv x))\nI = local window ∪ selected compressed slots\nz = inverse_RoPE(SparseSharedKV(q, r_bank, I))\ny = Wob(concat_g Woa[g] z_g)",
    "ernie-hca-gated-output": "z = context + V(Uᵀ context)\nr = concat_g Woa[g] inverse_RoPE(z_g)\ny = Wob(r ⊙ sigmoid(Wgate query_residual))",
    "minimax_full_width_qk_norm": "q = split_heads(RMSNorm(Wq x)); k = split_heads(RMSNorm(Wk x))\nNorm spans the full projection width, not each head independently.",
    "inkling-attnres": "s = concat(block_states, partial_block_state); k = RMSNorm(s)\np = softmax_depth(qᵀ k); y = Σ_depth p_s v_s\nValue normalization follows the configured option.",
    "inkling-message-attention": "For each core layer, four learned q vectors read the previous pass's residual states.\nm_i = Σ_depth softmax_depth(q_iᵀ RMSNorm(s))_s RMSNorm(s), i ∈ {Q,K,V,FFN}.",
    "inkling-message-gate": "z = Wdown([RMSNorm(x), RMSNorm(m)])\nf = tanh(Wforget z); g = tanh(Wmsg z)\ny = (1−f) ⊙ x + g ⊙ m",
    "inkling-reset-loop": "Prelude → core × R → coda; parameter layers are shared by core invocations.\nFor pass p>0: reset to prelude state, retrieve previous pass messages, then execute core.\nDistinct execution slots retain state; inter-pass messages are ephemeral.",
    "deepseek-v4-mhc": "(pre,post,C) = mixer(flatten(residual copies))\nx = Σ_i pre_i r_i; y = mechanism(norm(x))\nr'_j = post_j y + Σ_i C_ij r_i\nC uses finite Sinkhorn row/column normalization.",
    "deepseek-v41-single-pass-mhc": "Previous layer's pre-mix feeds the current sublayer.\nr'_j = post_j y + Σ_i C_ij r_i\nThe next pre-mix is carried forward; current post/comb mix writes residual copies.",
    "deepseek-v41-engram-hash": "Map tokens to compressed IDs; carry previous N−1 IDs.\nH_n = (⊕_{i=0}^{n−1} (token_{t−i} × m_i)) mod prime_n + offset_n\nDEAD boundaries invalidate older token history.",
    "deepseek-v41-engram-memory": "k,v = Wkv(flatten(table[hash_ids]))\ns_i = normalized_dot(h_i,k_i)/√D (with learned q/k gains)\ng_i = sigmoid(sign(s_i) √max(|s_i|, ε)); h'_i = h_i + g_i v\nMasked tokens do not write.",
    "gemma4-ple-table": "identity = Embedding(token_id) × √P\ncontext = RMSNorm(Wproj x / √D)\nPLE = (identity + context) / √2, reshaped to [B,T,L,P].",
    "gemma4-ple-injection": "r = GELU_tanh(Wgate x) ⊙ PLE[layer]\ny = x + RMSNorm(Wproj r)",
    "recurrent_causal_conv": "y_t,c = activation(Σ_{i=0}^{K−1} w_{c,i} x_{t−K+1+i,c} + b_c)\nCarry raw input history across chunks.",
    "gdn_silu": "Q,K,V = split(depthwise_conv(Wqkv x)); β = sigmoid(Wb x)\ng = −exp(A_log) softplus(Wa x + dt_bias)\nP = exp(g) S_prev; S = P + β k ⊗ (v − kᵀ P)\ny = Wo(RMSNorm(qᵀS) ⊙ SiLU(Wz x))",
    "gdn_sigmoid": "Q,K,V = split(depthwise_conv(Wqkv x)); β = sigmoid(Wb x)\ng = −exp(A_log) softplus(Wa x + dt_bias)\nP = exp(g) S_prev; S = P + β k ⊗ (v − kᵀ P)\ny = Wo(RMSNorm(qᵀS) ⊙ sigmoid(Wz x))",
    "olmicro_split_gdn": "Separate causal conv histories for Q, K, V; β = sigmoid(Wb x) (optionally ×2).\ng = −exp(A_log) softplus(Wa x + dt_bias)\nP = exp(g) S_prev; S = P + β k ⊗ (v − kᵀP); read qᵀS then output gate and projection.",
    "glm_keywise_kda": "g = keywise_log_forget(Wfb Wfa x, dt_bias, A_log)\nP = diag(exp(g)) S_prev\nS = P + β k ⊗ (v − kᵀP); y = Wo(gated_RMSNorm(qᵀS))",
    "mamba2_state_step": "S_t = exp(A dt_t) S_prev + (dt_t x_t) ⊗ B_t\ny_t = S_t C_t + D x_t\nThe recurrent matrix has fixed size independent of sequence length.",
    "nemotron_mamba2_mixer": "gate,x,B,C,dt = split(Win h), with causal conv on x/B/C\nS_t = exp(A dt_t) S_prev + (dt_t x_t) ⊗ B_t\ny = S_t C_t + D x_t; h_out = Wout(group_RMSNorm(y ⊙ SiLU(gate)))",
    "sensenova-loop-virtual-schedule": "Physical parameter IDs = [0,a) + ([a,b) repeated R times) + [b,L)\nExecuted layer count = L + (R−1)(b−a).\nEvery visit has its own consecutive virtual state slot, even when physical parameters repeat.",
    "sensenova-mhc-prepost-log-sinkhorn": "z = W RMSNorm(flatten(r)) + bias; pre = sigmoid(z_pre); post = 2 sigmoid(z_post)\nx = pre_scale × preᵀr; C = exp(log-Sinkhorn(z_mix)) or fixed identity\nr' = C r + post ⊗ branch(x)",
}


def family_slug(family):
    slug = re.sub(r"[^a-z0-9]+", "-", family.casefold()).strip("-")
    if not slug:
        raise ValueError(f"Mechanism needs a stable ASCII family slug: {family!r}")
    return slug


def family_label(family):
    return FAMILY_LABELS.get(family, (family.replace("_", " ").replace("-", " "), None))


def load(root=ROOT):
    """Fail closed if any code, source snapshot or metadata changed."""
    path = root / "data/reference" / INPUT
    if not path.is_file():
        raise ValueError("Missing unified reference IR; run reference.unified_compile")
    catalog = json.loads(path.read_text())
    if catalog.get("schema_version") != 1:
        raise ValueError("Unexpected unified reference IR schema")
    for relative, expected in catalog["source_hashes"].items():
        asset = (root / relative).resolve()
        if not asset.is_relative_to(root.resolve()) or not asset.is_file() or digest(asset) != expected:
            raise ValueError(f"Extended reference artifact is stale: {relative}")
    metadata = {
        p.relative_to(root).as_posix() for p in (root / "data/reference").glob("*_extended.json")
    }
    if metadata != {p for p in catalog["source_hashes"] if p.startswith("data/reference/") and p.endswith("_extended.json")}:
        raise ValueError("Uncompiled extended mechanism metadata")
    families = {}
    model_ids = set(json.loads((root / "data/catalog.json").read_text())["models"])
    seen = set()
    for variant in catalog["variants"]:
        id = variant["id"]
        if id in seen:
            raise ValueError(f"Duplicate extended mechanism: {id}")
        seen.add(id)
        family = variant["family"]
        slug = family_slug(family)
        if slug in families and families[slug] != family:
            raise ValueError(f"Ambiguous mechanism family slug: {slug}")
        families[slug] = family
        if not set(variant.get("models", [])) <= model_ids:
            raise ValueError(f"Unknown model bound to variant {id}")
        path = PACKAGE / variant["module"]
        symbols = {getattr(node, "name", "") for node in ast.parse(path.read_text()).body}
        if not set(variant.get("symbols", [])) <= symbols:
            raise ValueError(f"Unknown implementation symbol: {id}")
        if not variant.get("scope") or not variant.get("limitations"):
            raise ValueError(f"Variant {id} lacks validation scope/limits")
    return catalog


def families(catalog):
    result = defaultdict(list)
    for variant in catalog["variants"]:
        result[variant["family"]].append(variant)
    return dict(sorted(result.items(), key=lambda row: row[0].casefold()))


def comparison_catalog(catalog):
    """Bridge the five original decoder bindings into the same-family picker.

    Reuse their existing real-config compiled assets and validation records;
    no duplicated implementation or second generated SVG is introduced.
    """
    from .publication import load_decoder
    dense, report = load_decoder()
    variants = list(catalog["variants"])
    hashes = dict(catalog["source_hashes"])
    bindings = {entry["model"]: entry for entry in report["bindings"]}
    for row in dense["models"]:
        model = row["model"]
        dims, binding = row["dimensions"], bindings[model]
        record = json.loads((ROOT / "data/models" / model / "model.json").read_text())
        sources = [record["source_file"], f"data/models/{model}/config.json"]
        for path in sources:
            hashes[path] = digest(ROOT / path)
        layers = row["parameter_layers"]
        params = {
            "parameter_layers": layers, "execution_layers": layers,
            "hidden_size": dims["hidden"], "num_attention_heads": dims["heads"],
            "num_key_value_heads": dims["kv_heads"], "head_dim": dims["head_dim"],
            "intermediate_size": dims["intermediate"], "vocab_size": dims["vocab"],
            "logical_kv_bytes_per_token_bf16": layers * 2 * dims["kv_heads"] * dims["head_dim"] * 2,
            "tied_embeddings": row["tied_embeddings"], "rope_type":binding["rope_type"],
        }
        variants.append({
            "id": "pilot-"+model, "family":"full_attention_decoder",
            "title":"Shared dense DecoderLM · Token-to-logits",
            "module":"decoder.py","symbols":["DecoderLM","DecoderStack","DecoderLayer","build_dense_decoder"],
            "models":[model],"parameters":params,"source_paths":sources,
            "scope":"Complete text backbone; actual-config Meta flow, reduced original source parity.",
            "limitations":"Reduced synthetic CPU inputs, masks, cache, gradients and BF16 where checked. No real checkpoint or serving kernel.",
            "validation":{"cases":[case for case in report["cases"] if case["model"]==model]},
            "test_paths":["tests/test_reference.py"],
            "coverage":"full_reference","trace":None,
            "pilot_view":f"{model}-model.svg",
        })
    return {**catalog,"variants":variants,"source_hashes":hashes}


def expected_pages(output, catalog):
    return {
        output / "reference" / "mechanisms" / family_slug(family) / "index.html"
        for family in families(comparison_catalog(catalog))
    }


def model_links(catalog):
    links = defaultdict(list)
    for variant in catalog["variants"]:
        slug = family_slug(variant["family"])
        for model in variant.get("models", []):
            link = {
                "title": variant["title"],
                "href": f"../../reference/mechanisms/{slug}/#{variant['id']}-{model}",
                "scope": variant["scope"],
                "execution": bool(variant["trace"]),
                "coverage": variant.get("coverage", "component"),
            }
            if link["coverage"] == "full_reference" and variant["trace"]:
                trace = variant["trace"]
                if trace.get("constant_inputs"):
                    description = ("Reduced prefill executable graph with empty state specialized; layer boundaries use observed CPU/Meta contracts.",
                                   "缩小 Prefill 实跑图：显式固定初始空状态；层边界由实跑 CPU 与 Meta 契约确认。")
                elif trace["display_mode"] == "boundary":
                    description = ("Reduced executable semantic boundary (not expanded internals); actual-configuration dimensions are listed separately.",
                                   "缩小实跑语义边界图（未展开内部算子）；真实配置维度单独列出。")
                else:
                    description = ("Reduced executable fixture; actual-configuration dimensions are listed separately.",
                                   "缩小实跑样本生成的图；真实配置维度单独列出。")
                link.update(
                    svg=f"../../reference/extended/{variant['id']}.svg",
                    parameters=variant.get("parameters", {}),
                    limitations=variant["limitations"],
                    validation=variant.get("validation"),
                    trace_scope=description[0],
                    trace_scope_zh=description[1],
                    ir_href="../../reference/extended/extended_ir.json",
                )
            links[model].append(link)
    return dict(links)


def _layout(graph):
    """Adjust only lanes, widths and ports; never modify a dependency."""
    graph = deepcopy(graph)
    nodes = {node["id"]: node for node in graph["nodes"]}
    groups = defaultdict(list)
    for node in graph["nodes"]:
        groups[node["rank"]].append(node)
    for level in groups.values():
        for index, node in enumerate(level):
            node["lane"] = (index + 0.5) / len(level)
            node["width"] = min(0.62, 0.88 / len(level))
    incoming = defaultdict(list)
    outgoing = defaultdict(list)
    for edge in graph["edges"]:
        incoming[edge["to"]].append(edge)
        outgoing[edge["from"]].append(edge)
    for target, edges in incoming.items():
        edges.sort(key=lambda e: nodes[e["from"]]["lane"])
        for index, edge in enumerate(edges):
            if len(edges) > 1:
                edge["to_frac"] = (index + .5) / len(edges)
    for source, edges in outgoing.items():
        edges.sort(key=lambda e: nodes[e["to"]]["lane"])
        for index, edge in enumerate(edges):
            if len(edges) > 1:
                edge["from_frac"] = (index + .5) / len(edges)
    return graph


def _routed_dag(spec, module):
    """Deterministic expanded FX layout with a dedicated rail for every skip edge.

    The hand-tuned atlas renderer is ideal for compact domain-specific graphs.
    Unfamiliar FX graphs may have many bypass edges: route those using explicit
    non-overlapping inter-rank channels, all outside the node rectangles.
    This changes layout only; every original edge is drawn exactly once.
    """
    from llm_architecture_diagrams.rendering.graph import Box, palette
    from llm_architecture_diagrams.rendering.figure import FigureCanvas, source_footer_label
    from llm_architecture_diagrams.rendering.primitives import TEAL, INK, MUTED, LINE, fit_text

    graph = module["graph"]
    lookup = {n["id"]: n for n in graph["nodes"]}
    edges = graph["edges"]
    ranks = defaultdict(list)
    for node in graph["nodes"]:
        ranks[node["rank"]].append(node)
    largest = max(len(level) for level in ranks.values())
    max_rank = max(ranks)
    node_width, node_height, column_gap = 248, 52, 36
    content_width = max(560, largest * (node_width + column_gap) - column_gap)
    skip_left, skip_right = [], []
    # Allocate tracks between ranks for each start / end. A long edge uses a
    # separate perimeter rail to go around, not through, intermediate nodes.
    endpoints = defaultdict(list)
    for i, edge in enumerate(edges):
        source, target = lookup[edge["from"]], lookup[edge["to"]]
        lo, hi = source["rank"], target["rank"]
        if hi <= lo:
            raise ValueError("Generic FX layout accepts only DAG edges")
        if hi == lo + 1:
            endpoints[lo].append((i, "both"))
        else:
            endpoints[lo].append((i, "from"))
            endpoints[hi - 1].append((i, "to"))
            (skip_left if source["lane"] + target["lane"] < 1 else skip_right).append(i)
    rail_step = 13
    left_pad = 38 + rail_step * len(skip_left)
    right_pad = 38 + rail_step * len(skip_right)
    width = left_pad + content_width + right_pad
    ys = {}
    tracks = {}
    y = 112
    for rank in range(max_rank, -1, -1):
        ys[rank] = y
        y += node_height
        if rank:
            gap = endpoints[rank - 1]
            for index, (edge, part) in enumerate(gap):
                tracks[(edge, part)] = y + 12 + 11 * index
            y += max(39, 24 + 11 * len(gap))
    height = y + 65
    geometry = {}
    c = FigureCanvas(width, height, geometry)
    c.panel = "fx"
    fit_text(c, 34, 36, module["title"], width - 68, 23, 700, TEAL, "start")
    fit_text(c, 34, 64, spec["title"] + " · " + module["count"], width - 68, 14, 500, MUTED, "start")
    c.text(34, 91, "Read bottom to top · distinct rails preserve actual FX dependencies", 12, 500, MUTED, "start")
    boxes = {}
    for rank, row in ranks.items():
        row_width = len(row) * (node_width + column_gap) - column_gap
        x = left_pad + (content_width - row_width) / 2
        for node in row:
            boxes[node["id"]] = Box(x, ys[rank], node_width, node_height)
            x += node_width + column_gap

    # Distinct ordered ports per gap eliminate shared rails not implied by
    # actual fan-in/fan-out. Slight shifts inside a node are display-only.
    outgoing, incoming, used = defaultdict(list), defaultdict(list), defaultdict(set)
    for i, edge in enumerate(edges):
        outgoing[edge["from"]].append(i)
        incoming[edge["to"]].append(i)
    edge_ports = {}

    def reserve(point, box, gap):
        x, y = point
        for adjustment in (0, 3, -3, 6, -6, 9, -9, 12, -12):
            possible = x + adjustment
            if box.x + 5 < possible < box.x + box.w - 5 and all(abs(possible - old) > .25 for old in used[gap]):
                used[gap].add(possible)
                return possible, y
        return point

    for node, instances in outgoing.items():
        instances.sort(key=lambda i: (lookup[edges[i]["to"]]["lane"], lookup[edges[i]["to"]]["rank"]))
        for pos, i in enumerate(instances):
            box = boxes[node]
            edge_ports[i, "from"] = reserve(box.port("top", (pos + 1) / (len(instances) + 1)), box, lookup[node]["rank"])
    for node, instances in incoming.items():
        instances.sort(key=lambda i: (lookup[edges[i]["from"]]["lane"], lookup[edges[i]["from"]]["rank"]))
        for pos, i in enumerate(instances):
            box = boxes[node]
            edge_ports[i, "to"] = reserve(box.port("bottom", (pos + 1) / (len(instances) + 1)), box, lookup[node]["rank"] - 1)
    rails = {i: left_pad - rail_step * (pos + 1) for pos, i in enumerate(skip_left)}
    rails.update({i: left_pad + content_width + rail_step * (pos + 1) for pos, i in enumerate(skip_right)})
    for i, edge in enumerate(edges):
        a, b = edge_ports[i, "from"], edge_ports[i, "to"]
        if (i, "both") in tracks:
            track = tracks[i, "both"]
            points = [a, (a[0], track), (b[0], track), b]
        else:
            start, end, rail = tracks[i, "from"], tracks[i, "to"], rails[i]
            points = [a, (a[0], start), (rail, start), (rail, end), (b[0], end), b]
        c.record_edge(edge, points)
        c.wire(points, color=INK, width=1.3)
    for node in graph["nodes"]:
        c.node(boxes[node["id"]], node, palette("other"))
    c.wire([(34, height - 40), (width - 34, height - 40)], LINE, 1, False)
    fit_text(c, 34, height - 20, source_footer_label(spec["sources"]), width - 68, 11, 400, MUTED, "start")
    return c.svg(), geometry


def _render(variant, destination, hashes):
    from llm_architecture_diagrams.rendering.atlas import render_mechanism, save_view
    trace = variant["trace"]
    if trace is None:
        return None
    relative = f"src/llm_architecture_diagrams/reference/{variant['module']}"
    spec = {
        "title": "Standard PyTorch · reduced executable fixture",
        "sources": [{"label": variant["module"], "sha256": hashes[relative]}],
    }
    candidates = [(trace["display_mode"], trace["display_graph"])]
    if trace["display_mode"] != "boundary":
        candidates.append(("boundary", trace["boundary_graph"]))
    errors = []
    for mode, graph in candidates:
        module = {
            "id": variant["id"], "title": variant["title"],
            "count": "Runtime-checked semantic boundary" if mode == "boundary" else "FX tensor-flow projection" if mode == "tensor-projection" else "FX / Meta dataflow",
            "kind": "other", "graph": _layout(graph),
        }
        for renderer in ("atlas", "explicit-rails"):
            try:
                if renderer == "atlas":
                    svg, geometry, _ = render_mechanism(spec, module)
                else:
                    svg, geometry = _routed_dag(spec, module)
                with tempfile.TemporaryDirectory() as temp:
                    path = Path(temp) / f"{variant['id']}.svg"
                    report = save_view(svg, path, geometry)
                    if report["quality"] == "passed":
                        shutil.copy2(path, destination / path.name)
                        return {
                            "file": path.name, "mode": mode, "renderer": renderer,
                            "quality": "passed",
                            "fallback_reason": "Layout review rejected the expanded graph" if mode == "boundary" and trace["display_mode"] != "boundary" and errors else None,
                        }
                    errors.append(report["defects"])
            except ValueError as exc:
                errors.append(type(exc).__name__)
    raise ValueError(f"Extended mechanism diagram did not pass geometry review: {variant['id']} — {errors}")


def _evidence_urls(root):
    from llm_architecture_diagrams.site.pages import REPO
    docs = {}
    for path in (root / "data/models").glob("*/model.json"):
        record = json.loads(path.read_text())
        if record.get("source_file") and record.get("source_url"):
            docs[record["source_file"]] = record["source_url"]
        if record.get("config_url"):
            docs[f"data/models/{record['id']}/config.json"] = record["config_url"]
    index = json.loads((root / "data/upstream/index.json").read_text())
    for entry in index.values():
        if isinstance(entry, dict) and entry.get("path") and entry.get("url"):
            docs.setdefault(entry["path"], entry["url"])
    return docs, REPO


def _json_text(value):
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, indent=2)


def _definition(variant):
    if variant.get("pilot_view"):
        model = variant["models"][0]
        return ("import json\nfrom pathlib import Path\nimport torch\n"
                "from llm_architecture_diagrams.reference.decoder import build_dense_decoder\n"
                f"config = json.loads(Path('data/models/{model}/config.json').read_text())\n"
                "# Use Meta to inspect the actual dimensions without allocating real weights.\n"
                "module = build_dense_decoder(config, device='meta').eval()\n"
                "input_ids = torch.empty((1, 2), dtype=torch.long, device='meta')\n"
                "logits, caches = module.forward_tokens(input_ids)")
    case = variant.get("example") or {}
    if not case:
        return ""
    if factory := case.get("factory"):
        module, symbol = factory.split(":")
        return f"from llm_architecture_diagrams.reference.{module} import {symbol}\nmodule, inputs = {symbol}()\noutput = module(*inputs)"
    module, symbol = case["target"].split(":")
    arguments = [repr(arg) for arg in case.get("args", [])] + [f"{k}={v!r}" for k, v in case.get("kwargs", {}).items()]
    return (f"from llm_architecture_diagrams.reference.{module} import {symbol}\n"
            "from llm_architecture_diagrams.reference.unified_compile import make_input\n"
            f"module = {symbol}({', '.join(arguments)})\n"
            f"module.train({bool(case.get('train', False))})\n"
            f"inputs = tuple(make_input(item) for item in {case['inputs']!r})\n"
            "output = module(*inputs)")


def _tensor_table(records, caption):
    from llm_architecture_diagrams.site.pages import h, translated as tr
    if not records:
        return ""
    rows = "".join(
        f'<tr><th>{h(r["name"])}</th><td>{h(r["shape"])}</td><td>{h(r["dtype"])}</td><td>{r["bytes"]:,}</td></tr>'
        for r in records
    )
    return f'''<h5>{caption}</h5><div class="reference-table-scroll"><table class="reference-table"><thead><tr><th>{tr("Tensor","张量")}</th><th>Shape</th><th>dtype</th><th>{tr("Bytes","字节")}</th></tr></thead><tbody>{rows}</tbody></table></div>'''


def _variant_card(variant, model, model_names, catalog, rendered, source_urls, repo):
    from llm_architecture_diagrams.site.pages import h, translated as tr
    id = variant["id"]
    key = f"{id}-{model}" if model else id
    suffix = f" · {model_names[model]}" if model else ""
    trace = variant["trace"]
    renderer = rendered.get(id)
    asset = "../../extended/"
    back = "../../../models/"
    title = f'{variant["title"]}{suffix}'
    links = "".join(
        f'<li><a data-page-link href="{back}{h(m)}/">{h(model_names[m])}</a></li>'
        for m in variant.get("models", [])
    )
    source_list = []
    for path in variant.get("source_paths", []):
        url = source_urls.get(path, f"{repo}/blob/main/{path}")
        sha = catalog["source_hashes"][path]
        snapshot_url = f"{repo}/blob/main/{path}"
        snapshot_label = tr("Repository snapshot (digest)", "仓库快照（以摘要核对）")
        if url != snapshot_url:
            label = tr("Upstream configuration", "上游配置") if path.startswith("data/models/") else tr("Source reference", "原始源码引用")
            reference = f'<a href="{h(url)}">{label}: {h(Path(path).name)}</a> · <a href="{h(snapshot_url)}">{snapshot_label}</a>'
        else:
            reference = f'<a href="{h(snapshot_url)}">{h(Path(path).name)} · {snapshot_label}</a>'
        source_list.append(f'<li>{reference}<br><small>SHA-256 {h(sha[:16])}…</small></li>')
    validation = variant.get("validation", "No independent validation record supplied")
    tests = "".join(
        f'<li><a href="{h(repo + "/blob/main/" + path)}">{h(Path(path).name)}</a></li>'
        for path in variant.get("test_paths", [])
    )
    if isinstance(validation, dict) and (report := validation.get("report")) in catalog["source_hashes"]:
        if report.startswith("data/reference/") and report.endswith(".json"):
            tests += f'<li><a href="{asset}reports/{h(Path(report).name)}">{tr("Download validation report","下载数值报告")}</a></li>'
    code = (PACKAGE / variant["module"]).read_text()
    actual_code = selected_code(code, set(variant["symbols"])) if variant.get("symbols") else code
    mechanism_math = variant.get("math", variant.get("equations", MATH_SUMMARIES.get(id)))
    if not mechanism_math and variant.get("coverage") == "full_reference":
        mechanism_math = ("token IDs → embedding → scheduled decoder layer invocations → final normalization → LM head\n"
                          "Each invocation reads its declared state, emits the updated state, and composes its reviewed mixer/FFN/residual.\n"
                          "Use the per-mechanism pages for equations; inspect this model's FX IR for its actual composed dependency graph.")
    math = f'<h5>{tr("Math","数学原理")}</h5><pre><code>{h(_json_text(mechanism_math))}</code></pre>' if mechanism_math else ""
    parameters = variant.get("parameters", {})
    parameter_rows = "".join(f'<tr><th>{h(key)}</th><td>{h(_json_text(value))}</td></tr>' for key, value in parameters.items()) if isinstance(parameters, dict) else ""
    ir_href = "../../decoder.json" if variant.get("pilot_view") else asset + INPUT
    if renderer:
        mode = renderer["mode"]
        label = tr("Expanded FX / Meta dependencies", "FX / Meta 展开依赖") if mode == "expanded" else tr("FX tensor-flow projection","FX 张量数据流投影") if mode == "tensor-projection" else tr("Runtime-checked semantic boundary", "实跑核验的语义边界")
        image = f'''<p class="reference-note">{label} · {tr("Swipe horizontally or open SVG for full detail","横向滑动或打开 SVG 查看细节")}</p><a class="extended-graph" href="{asset}{h(renderer["file"])}"><img loading="lazy" src="{asset}{h(renderer["file"])}" alt="{h(title)}"></a>'''
        if mode == "boundary":
            image += f'<p class="reference-note">{tr("This is a real call-boundary graph, not an expanded operator graph. Inspect the source and full IR below.", "此图来自真实调用边界，不是展开的算子计算图。请继续核对源码及下方完整 IR。")}</p>'
        elif mode == "tensor-projection":
            image += f'<p class="reference-note">{tr("Only non-tensor shape/dtype bookkeeping omitted. Every displayed edge is an original FX edge; the complete operator and shape graph is available in the IR.", "只省略非张量的 Shape/dtype 元数据操作。图中每条边均来自原始 FX，完整算子依赖与形状依赖在 IR 中。")}</p>'
        if trace.get("constant_inputs"):
            image += f'<p class="reference-note">{tr("Literal control inputs specialized for this phase (no tensor values specialized)", "本阶段固定控制参数（未固化任何张量数值）")}: {h(trace["constant_inputs"])}</p>'
        c = trace["cost"]
        cost = f'''<h5>{tr("Reduced fixture cost","缩小示例成本")}</h5><div class="reference-table-scroll"><table class="reference-table"><tbody>
<tr><th>{tr("Unique parameters","独立参数量")}</th><td>{c["parameters"]:,}</td></tr>
<tr><th>{tr("Parameter bytes","参数字节数")}</th><td>{c["parameter_bytes"]:,}</td></tr>
<tr><th>{tr("Counted linear/conv FLOPs","已计入 Linear/Conv FLOPs")}</th><td>{c["counted_linear_conv_flops"]:,}</td></tr>
<tr><th>{tr("Counted calls","已计入调用次数")}</th><td>{c["counted_calls"]:,}</td></tr></tbody></table></div>
<p class="reference-note">{tr("Lower-bound work for observed Linear/Conv1d outputs only; discarded convolution outputs, other math and serving-kernel costs are excluded. These are not full-model FLOPs.", "只统计观察到的 Linear/Conv1d 输出所需运算的下界；卷积丢弃的输出、其他数学运算及服务 Kernel 开销未纳入，不是整模型 FLOPs。")}</p>'''
        tensors = (
            _tensor_table(trace["inputs"], tr("Input tensors", "输入张量"))
            + _tensor_table(trace["outputs"], tr("Output tensors", "输出张量"))
            + _tensor_table(trace["state"], tr("Explicit state I/O (not allocation capacity)", "显式状态读写（非分配容量）"))
        )
        trace_code = f'''<details><summary>{tr("Actual FX forward and trace mode","实际 FX Forward 与追踪范围")}</summary><p class="reference-note">{h(trace["mode"])}{h(" · " + trace["fallback_error_type"] if trace["fallback_error_type"] else "")}</p><pre><code>{h(trace["fx_code"])}</code></pre></details>'''
    elif pilot := variant.get("pilot_view"):
        image = f'''<p class="reference-note">{tr("Actual-configuration Meta graph, reused from the original dense reference", "复用原有 Dense 标准库的真实配置 Meta 图")}</p><a class="extended-graph" href="../../{h(pilot)}"><img loading="lazy" src="../../{h(pilot)}" alt="{h(title)}"></a><p><a class="action" href="../../decoder_validation.json">{tr("Original numerical report","原有数值报告")}</a> <a class="action" href="../../decoder.json">{tr("Original FX IR","原有 FX IR")}</a></p>'''
        cost = tensors = trace_code = ""
    else:
        image = f'<p class="reference-note">{tr("No executable graph fixture registered. Do not interpret as graph-verified.", "尚未注册可执行图样本，不属于计算图已验证范围。")}</p>'
        cost = tensors = trace_code = ""
    return f'''<article class="reference-variant extended-variant" data-extended-option="{h(key)}" id="{h(key)}">
<h3>{h(title)}</h3><p class="reference-note">{h(variant["scope"])}</p>
{image}{math}<h5>{tr("Registered parameters / conditions","登记参数与适用条件")}</h5>
<div class="reference-table-scroll"><table class="reference-table"><tbody>{parameter_rows}</tbody></table></div>
<details><summary>{tr("Construction example","参数化构造示例")}</summary><pre><code>{h(_definition(variant))}</code></pre></details>
{tensors}{cost}
<details><summary>{tr("Shared executable PyTorch source","共享可执行 PyTorch 源码")}</summary><pre><code>{h(actual_code)}</code></pre></details>
<p class="actions"><a class="action" href="{asset}code/{h(variant["module"])}">{h(variant["module"])}</a><a class="action" href="{ir_href}">{tr("Full IR","完整 IR")}</a></p>
{trace_code}<h5>{tr("Scope and validation evidence","验证范围及证据")}</h5><div class="extended-evidence"><pre><code>{h(_json_text(validation))}</code></pre></div><p class="reference-note">{h(variant["limitations"])}</p>
<ul>{tests}</ul><h5>{tr("Source references and digest-bound snapshots","源码引用与摘要绑定快照")}</h5><ul>{''.join(source_list)}</ul>
<h5>{tr("Referenced models","引用此实现的模型")}</h5><ul>{links or '<li>—</li>'}</ul></article>'''


def _family_page(family, variants, model_names, catalog, rendered, source_urls, repo):
    from llm_architecture_diagrams.site.pages import page, h, translated as tr
    choices = [(variant, model) for variant in variants for model in variant.get("models", []) or [None]]
    defaults = [variant["id"] + ("-" + model if model else "") for variant, model in choices[:2]]

    def options(default):
        return "".join(
            f'<option value="{h(variant["id"] + ("-" + model if model else ""))}"{" selected" if variant["id"] + ("-" + model if model else "") == default else ""}>{h(variant["title"] + (" · " + model_names[model] if model else ""))}</option>'
            for variant, model in choices
        )

    selectors = ""
    if len(choices) > 1:
        selectors = f'''<div class="reference-selectors"><label>{tr("Left variant / model","左侧变体 / 模型")}<select id="extended-left">{options(defaults[0])}</select></label><label>{tr("Right variant / model","右侧变体 / 模型")}<select id="extended-right">{options(defaults[1])}</select></label></div>'''
    cards = "".join(
        _variant_card(v, model, model_names, catalog, rendered, source_urls, repo)
        for v, model in choices
    )
    note = tr(
        "Compare reviewed mechanism variants. Parameter-identical model bindings reuse the same compiled diagram and executable source. Fixture dimensions are reduced unless a record explicitly states otherwise; source parity, graph execution, and serving performance are different claims.",
        "比较已登记的机制变体。参数相同的模型复用同份计算图与可执行源码。除非另行注明，图中张量属于缩小样本；源码数值对照、计算图执行和线上性能是不同的验证口径。",
    )
    english, chinese = family_label(family)
    return page(english, f'''<div class="model-nav"><a data-page-link href="../../../mechanisms.html#standard-library-index">{tr("← Standard mechanism library","← 标准机制库")}</a></div><h1>{tr(english, chinese)}</h1><p class="lede">{note}</p>{selectors}<div class="reference-bindings extended-comparison" data-extended-comparison>{cards}</div>''', "../../../")


def render_index(catalog, models, coverage=None):
    from llm_architecture_diagrams.site.pages import h, translated as tr
    names = {model["id"]: model["name"] for model in models}
    groups = []
    for family, variants in families(comparison_catalog(catalog)).items():
        bound = sorted({model for v in variants for model in v.get("models", [])})
        rendered = sum(bool(v["trace"] or v.get("pilot_view")) for v in variants)
        link = f"reference/mechanisms/{family_slug(family)}/"
        group_label = tr(
            f"{len(variants)} variants · {rendered} executable fixtures · {len(bound)} model bindings",
            f"{len(variants)} 个变体 · {rendered} 个可执行样本 · {len(bound)} 个模型绑定",
        )
        model_list = ", ".join(names[id] for id in bound) or "—"
        groups.append(f'<article class="mechanism-group"><h2><a data-page-link href="{link}">{tr(*family_label(family))}</a></h2><p class="reference-note">{group_label}</p><p class="reference-note">{h(model_list)}</p><a class="action" data-page-link href="{link}">{tr("Learn / compare","学习 / 对比")}</a></article>')
    count = len(catalog["variants"])
    fixtures = sum(v["trace"] is not None for v in catalog["variants"])
    coverage_link = f'<a class="action" href="reference/coverage.json">{tr("Coverage matrix","覆盖矩阵")}</a>' if coverage else ""
    summary = ""
    if coverage:
        values = coverage["summary"]
        full, components, remaining = (values[key] for key in ("reference_full_models","reference_component_only_models","reference_not_migrated_models"))
        summary = f'''<div class="standard-coverage-summary"><div><strong>{full}</strong><span>{tr("Full text backbones","完整文本主干")}</span></div><div><strong>{components}</strong><span>{tr("Components only","部分机制覆盖")}</span></div><div><strong>{remaining}</strong><span>{tr("Not migrated","尚未迁移")}</span></div></div><p class="reference-note">{tr("Full-reference status applies within the cited validation scope, not to checkpoint execution or production kernels.","完整标准实现仅指证据所标注的验证范围，不代表真实权重运行或生产 Kernel 验证。")}</p>'''
    return f'''<section id="standard-library-index" class="reference-library"><h2>{tr("Standard PyTorch library","标准 PyTorch 机制库")}</h2><p>{tr("Executable shared mechanisms and model composition, separate from the original source-reviewed atlas. Graphs are compiled from the implementation; each page exposes the actual code, shape/state contract, source evidence and numerical validation limits.", "共享可执行机制与模型组装，保留原有源码图册及其证据。图从实现生成；各页展示实际源码、Shape/状态契约、来源与验证边界。")}</p><p>{tr(f"{count} extended variants · {fixtures} executable fixtures",f"{count} 个扩展变体 · {fixtures} 个可执行样本")}</p>{summary}<div class="actions"><a class="action" href="{DEST}/{INPUT}">{tr("Unified IR","统一 IR")}</a>{coverage_link}<a class="action" href="#standard-decoder">{tr("Dense decoder","Dense Decoder")}</a><a class="action" href="#standard-moe">MoE</a><a class="action" href="#standard-mla">MLA</a></div><div class="mechanism-grid">{''.join(groups)}</div></section>'''


def publish(output, models, catalog=None):
    catalog = catalog or load()
    dest = output / DEST
    dest.mkdir(parents=True, exist_ok=True)
    code_dest = dest / "code"
    code_dest.mkdir(exist_ok=True)
    source_urls, repo = _evidence_urls(ROOT)
    model_names = {m["id"]: m["name"] for m in models}
    published = {}
    rendered = {}
    hashes = catalog["source_hashes"]
    shutil.copy2(ROOT / "data/reference" / INPUT, dest / INPUT)
    for relative in sorted(hashes):
        if relative.startswith("src/llm_architecture_diagrams/reference/"):
            path = ROOT / relative
            shutil.copy2(path, code_dest / path.name)
        elif relative.startswith("data/reference/") and relative.endswith("_extended.json"):
            path = ROOT / relative
            shutil.copy2(path, dest / path.name)
        elif relative.startswith("data/reference/") and relative.endswith(".json"):
            report_dest = dest / "reports"
            report_dest.mkdir(exist_ok=True)
            path = ROOT / relative
            shutil.copy2(path, report_dest / path.name)
    coverage_file = ROOT / "data/reference/coverage.json"
    coverage = None
    if coverage_file.is_file():
        path = output / "reference" / coverage_file.name
        shutil.copy2(coverage_file, path)
        published[path.relative_to(output).as_posix()] = digest(path)
        coverage = json.loads(coverage_file.read_text())
    for variant in catalog["variants"]:
        view = _render(variant, dest, hashes)
        if view is not None:
            rendered[variant["id"]] = view
    comparison = comparison_catalog(catalog)
    for family, variants in families(comparison).items():
        path = output / "reference" / "mechanisms" / family_slug(family) / "index.html"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_family_page(family, variants, model_names, comparison, rendered, source_urls, repo), encoding="utf-8")
        published[path.relative_to(output).as_posix()] = digest(path)
    for path in dest.rglob("*"):
        if path.is_file() and path.name != "manifest.json":
            published[path.relative_to(output).as_posix()] = digest(path)
    manifest = {"artifacts": published, "rendered": rendered}
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return render_index(catalog, models, coverage)


def verify(output, catalog=None):
    catalog = catalog or load()
    dest = output / DEST
    manifest = json.loads((dest / "manifest.json").read_text())
    paths = set(expected_pages(output, catalog)) | {
        path for path in dest.rglob("*") if path.is_file() and path.name != "manifest.json"
    }
    coverage = ROOT / "data/reference/coverage.json"
    if coverage.is_file():
        path = output / "reference/coverage.json"
        if digest(coverage) != digest(path):
            raise AssertionError("Published coverage matrix differs from reviewed matrix")
        paths.add(path)
    actual = {path.relative_to(output).as_posix(): digest(path) for path in paths}
    if actual != manifest["artifacts"]:
        raise AssertionError("Extended mechanism publication manifest mismatch")
    expected = {variant["id"] for variant in catalog["variants"] if variant["trace"]}
    if expected != set(manifest["rendered"]):
        raise AssertionError("Executable reference variant lacks a reviewed diagram")
    if any(v["quality"] != "passed" for v in manifest["rendered"].values()):
        raise AssertionError("Extended mechanism geometry review did not pass")
    if digest(dest / INPUT) != digest(ROOT / "data/reference" / INPUT):
        raise AssertionError("Published unified IR differs from compiled input")
    for relative, sha in catalog["source_hashes"].items():
        if relative.startswith("src/llm_architecture_diagrams/reference/") and digest(dest / "code" / Path(relative).name) != sha:
            raise AssertionError(f"Published executable source differs: {relative}")
