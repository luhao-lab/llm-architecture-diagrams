"""Reviewed text-backbone adapters for the next coverage cohort.

Dimensions and schedules are read from the fixed checkpoint configuration.
Operator choices and source claims are specific to the pinned forward.
"""
from __future__ import annotations

import ast
from copy import deepcopy
from functools import lru_cache

from llm_architecture_diagrams.adapters.builders import (
    annotate_edges, cache_state, dense_ffn, e, fmt, gdn, gqa, graph, input_node, n,
)
from llm_architecture_diagrams.adapters.catalog import routed_moe
from llm_architecture_diagrams.core.schema import SpecError, validate_spec
from llm_architecture_diagrams.core.semantic_graph import tensor
from llm_architecture_diagrams.paths import source_snapshot

FAMILIES = {"granite", "seed_oss", "afmoe", "muse_glimmer_text", "olmicro", "lfm3", "gemma4_text", "gemma4_unified_text", "cohere2_moe"}


@lru_cache(maxsize=32)
def _symbols(url, sha):
    path = source_snapshot(url.rsplit("/", 1)[-1], sha256=sha)
    tree = ast.parse(path.read_text())
    result = {}
    for entry in tree.body:
        if isinstance(entry, ast.FunctionDef):
            result[entry.name] = (entry.lineno, entry.end_lineno)
        if isinstance(entry, ast.ClassDef):
            for method in entry.body:
                if isinstance(method, ast.FunctionDef):
                    result[f"{entry.name}.{method.name}"] = (method.lineno, method.end_lineno)
    return result


def reference(source, symbol):
    try:
        start, end = _symbols(source["url"], source["sha256"])[symbol]
    except KeyError as error:
        raise SpecError(f"Missing source symbol: {symbol}") from error
    return {"ref": symbol, "url": source["url"], "start": start, "end": end,
            "sha256": source["sha256"]}


def attach(module, source, symbols, claims):
    module["evidence"] = [reference(source, symbol) for symbol in symbols]
    module["claims"] = [
        {"targets": targets, "statement": text, "status": "source-verified",
         "evidence": reference(source, symbol)}
        for targets, text, symbol in claims
    ]
    return module


def node(module, identifier):
    return next(item for item in module["graph"]["nodes"] if item["id"] == identifier)


def edge(module, start, end):
    return next(item for item in module["graph"]["edges"] if item["from"] == start and item["to"] == end)


def separate_gate(d, q, kv, hd, layers, *, gate_path, per_head=False, rope_dim=None):
    """Gated GQA with the gate projected independently of Q."""
    result = gqa(d, q, kv, hd, layers, gated=True, qk_norm=True, rope_dim=rope_dim)
    g = result["graph"]
    gate_width = q if per_head else q * hd
    node(result, "qproj").update(label="Q projection", sub=f"{fmt(d)} → {fmt(q*hd)}",
                                 lane=.37, width=.22,
                                 runtime=[{"path": "q_proj", "output": ["B", "T", q*hd]}])
    g["nodes"].append(n("gateproj", "Gate projection", 1, .12, .20, f"{d:,} → {gate_width:,}"))
    node(result, "gateproj")["runtime"] = [{"path": gate_path, "output": ["B", "T", gate_width]}]
    node(result, "sigmoid").update(sub="Per Q head" if per_head else "Per output feature")
    edge(result, "x", "qproj")["from_frac"] = .36
    g["edges"] = [item for item in g["edges"] if (item["from"], item["to"]) != ("qproj", "sigmoid")]
    g["edges"] += [e("x", "gateproj", from_frac=.08, tensors=[tensor("hidden", "B", "T", d)]),
                   e("gateproj", "sigmoid", tensors=[tensor("gate logits", "B", "T", gate_width)])]
    edge(result, "qproj", "qnorm")["from_frac"] = .5
    edge(result, "sigmoid", "mul")["tensors"] = [tensor("gate", "B", "T", gate_width)]
    if "qproj->qnorm" in result["abstraction"]["edge_layout"]:
        result["abstraction"]["edge_layout"]["qproj->qnorm"]["from_frac"] = .5
    result["cost"]["gate_width"] = gate_width
    return result


def window_groups(module, types, window):
    groups = []
    states = []
    heads, dim = module["cost"]["kv_heads"], module["cost"]["head_dim"]
    for kind, name, visibility in (("sliding_attention", "Local", window), ("full_attention", "Global", None)):
        count = types.count(kind)
        if count:
            groups.append({"layers": count, **({"window": visibility} if visibility else {})})
            states.append(dict(cache_state("cache", heads, dim, window=visibility),
                               id=kind + "_kv", label=name + " K/V", layer_count=count, logical=True))
    if sum(group["layers"] for group in groups) != module["cost"]["layers"]:
        raise SpecError("Attention layer types and count disagree")
    module["cost"]["layer_groups"] = groups
    module["states"] = states
    scope = f'{types.count("sliding_attention")} local · {types.count("full_attention")} full'
    node(module, "attn")["sub"] = scope + f" · window {window:,}"
    for group in module["abstraction"]["groups"]:
        if group["id"] == "attn":
            group["sub"] = scope + f" · window {window:,}"
    module["figure_detail"] = {"lines": ["Local K/V is capped; global K/V grows with context."]}
    module["detail"] = {"title": "Layer-specific logical cache", "metrics": [
        {"label": "Local layers", "value": types.count("sliding_attention")},
        {"label": "Global layers", "value": types.count("full_attention")},
        {"label": "Window", "value": window}],
        "notes": ["Local logical K/V saturates at the attention window.",
                  "Global K/V grows with sequence length. Physical allocations may differ."]}
    module.pop("overview_detail", None)


def local_rope(module, text):
    if any(item["id"] == "rope" for item in module["graph"]["nodes"]):
        node(module, "rope").update(label="RoPE · layer-dependent", sub=text)
        for group in module["abstraction"]["groups"]:
            if "rope" in group["members"]:
                group.update(label="Q/K transform", sub=text)


def ffn(c, layers, width=None, *, activate="silu"):
    result = dense_ffn(c["hidden_size"], width or c["intermediate_size"], layers)
    result["states"] = []
    if activate != "silu":
        result.update(id="geglu", title="GeGLU FFN")
        node(result, "silu")["label"] = "GELU(gate) · tanh"
    return result


def pattern_text(types):
    names = {"full_attention": "Global" if "sliding_attention" in types else "GQA", "sliding_attention": "Local", "linear_attention": "GDN", "conv": "Conv"}
    period = next(p for p in range(1,len(types)+1) if len(types)%p==0 and types==types[:p]*(len(types)//p))
    if period < len(types):
        runs=[]
        for kind in types[:period]:
            if runs and runs[-1][0]==kind:
                runs[-1][1]+=1
            else:
                runs.append([kind,1])
        text=" → ".join(f"{count} {names.get(kind,kind)}" for kind,count in runs)
        return f"{text} · ×{len(types)//period}" if period>1 else f"{len(types)} {names.get(types[0],types[0])}"
    return " · ".join(f"{types.count(kind)} {names.get(kind,kind)}" for kind in dict.fromkeys(types))


def serial_main(c, types, attention, feedforward, *, norm="RMSNorm", post=False,
                residual_scale=None, embedding=None, head_suffix=None, ffn_types=None, layer_suffix=None, ffn_pre_norm=True):
    d, vocab, layers = c["hidden_size"], c["vocab_size"], c["num_hidden_layers"]
    if len(types) != layers:
        raise SpecError("Layer schedule must cover all parameter layers")
    def step(identifier, label, sub=None, refs=(), kind=None, shape="box"):
        return (identifier, label, sub, list(refs), kind, shape)
    steps = [step("tokens", "Token IDs [B,T]", shape="text"),
             step("embed", "Token embedding", f"D = {fmt(d)}")]
    for identifier, label, sub in embedding or []:
        steps.append(step(identifier, label, sub))
    incoming = steps[-1][0]
    steps += [step("anorm", norm + (" (pre)" if post else "")),
              step("attn", attention[0], attention[1], attention[2], "attention")]
    if post:
        steps.append(step("apost", norm + " (post)"))
    if residual_scale is not None:
        steps.append(step("ascale", "Scale branch output", f"× {residual_scale:g}"))
    steps.append(step("sum1", "+", shape="op"))
    if ffn_pre_norm:
        steps.append(step("fnorm", norm + (" (pre)" if post else "")))
    steps += [step("ffn", feedforward[0], feedforward[1], feedforward[2], "expert" if "moe" in feedforward[2] else "dense")]
    if post:
        steps.append(step("fpost", norm + " (post)"))
    if residual_scale is not None:
        steps.append(step("fscale", "Scale branch output", f"× {residual_scale:g}"))
    steps.append(step("sum2", "+", shape="op"))
    for identifier,label,sub in layer_suffix or []:
        steps.append(step(identifier,label,sub))
    steps += [step("final", "Final RMSNorm"),
              step("head", "LM head", "Tied to token embedding" if c.get("tie_word_embeddings") else f"{fmt(d)} → {fmt(vocab)}")]
    for identifier, label, sub in head_suffix or []:
        steps.append(step(identifier, label, sub))
    steps.append(step("logits", f"Logits [B,T,{fmt(vocab)}]", shape="text"))
    nodes = []
    for rank, (identifier, label, sub, refs, kind, shape) in enumerate(steps):
        item = n(identifier, label, rank, .5, .70, sub, "strong" if refs else "normal", shape)
        if refs:
            item["refs"] = refs
        if kind:
            item["kind"] = kind
        nodes.append(item)
    ids = [item["id"] for item in nodes]
    edges = []
    for start, end in zip(ids, ids[1:]):
        width = vocab if ids.index(start) >= ids.index("head") else d
        edges.append(e(start, end, tensors=[tensor("token IDs", "B", "T")] if start == "tokens" else
                       [tensor("logits" if width == vocab else "hidden", "B", "T", width)]))
    for start, end in ((incoming, "sum1"), ("sum1", "sum2")):
        edges.append(e(start, end, residual=True, route="right", to_port="right", tensors=[tensor("residual", "B", "T", d)]))
    schedule = pattern_text(types)
    if ffn_types and len(set(ffn_types)) > 1:
        schedule += " · " + " / ".join(f"{ffn_types.count(kind)} {kind}" for kind in dict.fromkeys(ffn_types))
    return {"kind": "graph", "hidden": d, "layers": layers, "vocab": vocab,
            "context": c["max_position_embeddings"], "tied_embeddings": c.get("tie_word_embeddings", False),
            "execution": {"unit": "decoder layer", "independent_parameter_layers": layers,
                          "executed_layers": layers, "parameter_sharing": False, "layer_types": types,
                          "ffn_types": ffn_types or ["dense"]*layers,
                          "embedding_head_shared": c.get("tie_word_embeddings", False)},
            "graph": graph(nodes, edges, spine=ids, groups=[{"label": f"{layers} independent layers",
                 "label_right": schedule, "nodes": ids[ids.index("anorm"):ids.index("final")]}])}


def dense_models(c, source, kind):
    d, q, kv, layers = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c["num_hidden_layers"]
    hd = c.get("head_dim", d//q)
    prefix = "Granite" if kind == "granite" else "SeedOss"
    a = gqa(d, q, kv, hd, layers)
    f = ffn(c, layers)
    attention_claim = prefix+"Attention.forward"
    lines = []
    if kind == "granite":
        scaling = c["attention_multiplier"]
        node(a, "attn")["sub"] = f"QK × {scaling:g} · {q//kv}:1 sharing"
        lines.append(f"Attention uses the configured multiplier {scaling:g}.")
        a["figure_detail"]["lines"]=[f"Score scale: {scaling:g} (configured)"]
        main = serial_main(c, ["full_attention"]*layers, ("Grouped-query attention", f"{q} Q / {kv} KV", ["gqa"]),
                ("SwiGLU FFN", f"{fmt(c['intermediate_size'])} wide", ["dense"]),
                residual_scale=c["residual_multiplier"],
                embedding=[("embscale", "Scale embedding", f"× {c['embedding_multiplier']:g}")],
                head_suffix=[("logitscale", "Scale logits", f"÷ {c['logits_scaling']:g}")])
    else:
        residual_dropout=c["residual_dropout"]
        lines.append(f"Attention probabilities and output use training dropout ({c['attention_dropout']:g}, {residual_dropout:g}).")
        a["figure_detail"]["lines"]=[f"Training: attention and residual dropout p={residual_dropout:g}"]
        f["learning_detail"] = {"title": "Training-only dropout", "lines": [f"Dropout p={residual_dropout:g} after down projection."]}
        main = serial_main(c, ["full_attention"]*layers, ("Grouped-query attention", f"{q} Q / {kv} KV", ["gqa"]),
                          ("SwiGLU FFN", f"{fmt(c['intermediate_size'])} wide", ["dense"]))
    a["learning_detail"] = {"title": "Attention forward", "lines": lines}
    attach(a, source, [prefix+"Attention.__init__",attention_claim],
           [(["qproj","kproj","vproj","rope","cache","attn","out"],"Project and rotate Q/K, update causal K/V cache, then attend and output-project.",attention_claim),
            (["attn"],lines[0],prefix+"Attention.__init__")])
    attach(f, source, [prefix+"MLP.forward"], [
        (["gate","up","silu","multiply","down"],"SwiGLU gate, elementwise product and down projection.",prefix+"MLP.forward")])
    main["evidence"] = [reference(source, prefix+name) for name in ("DecoderLayer.forward","Model.forward","ForCausalLM.forward")]
    return main, [a, f]


def olmicro(c, source):
    d, layers = c["hidden_size"], c["num_hidden_layers"]
    types = c["layer_types"]
    full, recurrent = types.count("full_attention"), types.count("linear_attention")
    if not c["use_attention_gate"] or not c["use_head_qk_norm"] or not c["linear_allow_neg_eigval"]:
        raise SpecError("Unreviewed Olmicro attention or write-gate variant")
    a = separate_gate(d,c["num_attention_heads"],c["num_key_value_heads"],c["head_dim"],full,gate_path="attn_gate",rope_dim=0)
    a["title"] = "Gated GQA · NoPE"
    a["learning_detail"] = {"title": "No positional rotation", "lines": ["Per-head Q/K RMSNorm. Independent feature gate: sigmoid(attn_gate(x))."]}
    kh,vh,k,v,kernel = (c[key] for key in ("linear_num_key_heads","linear_num_value_heads","linear_key_head_dim","linear_value_head_dim","linear_conv_kernel_dim"))
    b = gdn(d,kh,vh,k,v,kernel,recurrent)
    node(b,"qkv").update(label="Q / K / V projections",sub="Three independent linear maps",
                         runtime=[{"path":path,"output":["B","T",width]} for path,width in (("q_proj",kh*k),("k_proj",kh*k),("v_proj",vh*v))])
    node(b,"pre").update(label="3 × DW Conv1d + SiLU",sub=f"kernel {kernel} · history {kernel-1}")
    node(b,"ab")["sub"]="λ = exp(g), β = 2σ(b)"
    node(b,"abproj")["runtime"]=[{"path":"a_proj","output":["B","T",vh]},{"path":"b_proj","output":["B","T",vh]}]
    node(b,"zproj").update(label="Gate projection",runtime=[{"path":"g_proj","output":["B","T",vh*v]}])
    node(b,"z")["label"]="SiLU(gate)"
    node(b,"norm")["sub"]="ε = 1e-5"
    node(b,"out")["runtime"]=[{"path":"o_proj","output":["B","T",d]}]
    b["abstraction"]["groups"][0].update(label="3 × DW Conv1d + SiLU",sub=f"k={kernel} · L2 Q/K · Q / √{k}")
    edge(b,"qkv","pre")["tensors"]=[tensor("Q","B","T",kh*k),tensor("K","B","T",kh*k),tensor("V","B","T",vh*v)]
    b["states"]=[{"id":f"conv_{name}","node":"pre","kind":"conv","shape":["B",width,kernel-1],"dtype":"activation","capacity":"fixed","count":1,"logical":True}
                  for name,width in (("q",kh*k),("k",kh*k),("v",vh*v))]+[b["states"][1]]
    def update_details(value):
        if isinstance(value,str):
            return value.replace("σ(bₜ)","2σ(bₜ)").replace("σ(b)","2σ(b)").replace("QKV ","Q/K/V ")
        if isinstance(value,list):
            return [update_details(x) for x in value]
        if isinstance(value,dict):
            return {key:update_details(x) for key,x in value.items()}
        return value
    for name in ("figure_detail","overview_detail","detail"):
        b[name]=update_details(b[name])
    b["figure_detail"]["lines"]=["g = −exp(A_log) · softplus(a + dt_bias)","λ = exp(g) · β = 2σ(b)"]
    b["learning_detail"]={"title":"Corrective write and recurrent state","lines":[
        "Normalize Q/K with x / √(Σx² + 1e-6); scale Q by 1 / √head_dim.",
        "β = 2 sigmoid(b) permits corrective over-writing. Decay λ = exp(g) remains in (0,1].",
        "Prefill is chunked; decode is recurrent. Conv history: kernel − 1 per stream."]}
    f=ffn(c,layers)
    attach(a,source,["OlmicroAttention.__init__","OlmicroAttention.forward"],[
        (["qnorm","knorm","gateproj","sigmoid","mul"],"Per-head Q/K RMSNorm and a separate sigmoid feature gate; no RoPE.","OlmicroAttention.forward")])
    attach(b,source,["OlmicroGatedDeltaNet.__init__","OlmicroGatedDeltaNet.forward","torch_recurrent_gated_delta_rule","l2norm"],[
        (["qkv","pre","qk","v"],"Independent Q/K/V projections and causal depthwise convolution; normalize Q/K in the delta kernel.","OlmicroGatedDeltaNet.forward"),
        (["abproj","ab"],"β is twice sigmoid(b); decay is −exp(A_log) softplus(a + dt_bias).","OlmicroGatedDeltaNet.forward"),
        (["delta"],"Apply normalized Q/K, forget the previous state, correct and read the updated state.","torch_recurrent_gated_delta_rule"),
        (["norm","zproj","z","mul","out"],"Per-head gated RMSNorm and output projection.","OlmicroGatedDeltaNet.forward")])
    attach(f,source,["OlmicroMLP.forward"],[(["gate","up","silu","multiply","down"],"SwiGLU forward.","OlmicroMLP.forward")])
    main=serial_main(c,types,("Attention","Gated DeltaNet or Gated GQA",["gdn","gqa"]),
                     ("SwiGLU FFN",f"{fmt(c['intermediate_size'])} wide",["dense"]),post=True,
                     embedding=[("embscale","Scale embedding",f"× {c['embed_scale']:.4g}"),("embnorm","Embedding RMSNorm",None)])
    main["evidence"]=[reference(source,symbol) for symbol in ("OlmicroModel.forward","OlmicroAttentionDecoderLayer.forward","OlmicroLinearAttentionDecoderLayer.forward","OlmicroForCausalLM.forward")]
    return main,[b,a,f]


def afmoe(c,source):
    d,q,kv,hd,layers=(c[k] for k in ("hidden_size","num_attention_heads","num_key_value_heads","head_dim","num_hidden_layers"))
    types=c["layer_types"];dense=c["num_dense_layers"]
    a=separate_gate(d,q,kv,hd,layers,gate_path="gate_proj")
    window_groups(a,types,c["sliding_window"]);local_rope(a,"RoPE local · NoPE global")
    a["learning_detail"]={"title":"Gated local/global attention","lines":["Q/K RMSNorm before optional local RoPE.","Independent sigmoid feature gate before output projection."]}
    m=routed_moe(d,layers-dense,c["num_experts"],c["num_experts_per_tok"],c["moe_intermediate_size"],
                 c["moe_intermediate_size"]*c["num_shared_experts"],"sigmoid_bias",scale=c["route_scale"],normalizer_eps=1e-20)
    f=ffn(c,dense)
    attach(a,source,["AfmoeAttention.__init__","AfmoeAttention.forward"],[
        (["qnorm","knorm","rope"],"Local layers rotate Q/K and global layers skip RoPE.","AfmoeAttention.forward"),
        (["gateproj","sigmoid","mul","out"],"Independent feature gate before the output projection.","AfmoeAttention.forward")])
    attach(m,source,["AfmoeTokenChoiceRouter.forward","AfmoeExperts.forward","AfmoeSparseMoeBlock.forward"],[
        (["logits","scores","select","weights"],"Select using bias-corrected sigmoid scores, normalize gathered original scores with 1e-20 and scale.","AfmoeTokenChoiceRouter.forward"),
        (["shared","merge","sum"],"Sum weighted routed output with the always-on shared expert.","AfmoeSparseMoeBlock.forward")])
    attach(f,source,["AfmoeMLP.forward"],[(["gate","up","silu","multiply","down"],"SwiGLU FFN.","AfmoeMLP.forward")])
    main=serial_main(c,types,("Gated GQA","Local / global",["gqa"]),
        ("Dense FFN or MoE",f"{dense} dense · {layers-dense} MoE",["dense","moe"]),post=True,
        ffn_types=["dense"]*dense+["moe"]*(layers-dense))
    main["evidence"]=[reference(source,"AfmoeDecoderLayer.forward"),reference(source,"AfmoeDecoderLayer.__init__"),reference(source,"AfmoeModel.forward")]
    return main,[a,m,f]


def muse(c,source):
    d,q,kv,hd,layers=(c[k] for k in ("hidden_size","num_attention_heads","num_key_value_heads","head_dim","num_hidden_layers"))
    types=c["layer_types"]
    if len(c["layer_rope_theta"]) != layers:
        raise SpecError("Invalid Muse RoPE schedule")
    a=separate_gate(d,q,kv,hd,layers,gate_path="gate_proj")
    window_groups(a,types,c["sliding_window"]);local_rope(a,"RoPE in configured layers only")
    node(a,"qnorm").update(label="Q RMSNorm × scale",sub=f"Scale {c['qk_scale_factor']:g}")
    a["learning_detail"]={"title":"Q/K and output gate","lines":[
        "Unscaled per-head RMSNorm on Q/K, then multiply Q by the configured qk_scale_factor.",
        "RoPE only on layers with nonzero layer_rope_theta. Attention output is sigmoid-gated before O projection."]}
    f=ffn(c,layers)
    attach(a,source,["MuseGlimmerTextAttention.__init__","MuseGlimmerTextAttention.forward"],[
        (["qnorm","knorm","rope"],"Q/K RMSNorm without learned gain; scale Q and optionally rotate.","MuseGlimmerTextAttention.forward"),
        (["gateproj","sigmoid","mul","out"],"Independent sigmoid feature gate.","MuseGlimmerTextAttention.forward")])
    attach(f,source,["MuseGlimmerTextMLP.forward"],[(["gate","up","silu","multiply","down"],"SwiGLU forward.","MuseGlimmerTextMLP.forward")])
    main=serial_main(c,types,("Gated GQA","Local / global",["gqa"]),
        ("SwiGLU FFN",f"{fmt(c['intermediate_size'])} wide",["dense"]),norm="Centered RMSNorm",post=True,
        embedding=[("embnorm","Normalized token embedding",None)],
        head_suffix=[("logitscale","Scale logits",f"× {c['output_multiplier']:.5g}"),("softcap","Tanh soft cap",f"cap {c['final_logit_softcapping']:g}")])
    main["evidence"]=[reference(source,s) for s in ("MuseGlimmerTextDecoderLayer.forward","MuseGlimmerTextModel.forward","MuseGlimmerTextNormedEmbedding.forward","MuseGlimmerForConditionalGeneration.forward")]
    return main,[a,f]


def lfm3(c,source):
    d,q,kv,hd,layers=(c[k] for k in ("hidden_size","num_attention_heads","num_key_value_heads","head_dim","num_hidden_layers"))
    types=c["layer_types"]; convs=types.count("conv")
    attn_types=[kind for kind in types if kind!="conv"]
    a=separate_gate(d,q,kv,hd,len(attn_types),gate_path="gate_proj",per_head=True)
    window_groups(a,attn_types,c["sliding_window"])
    local_rope(a,f"Global {int(hd*c['rope_parameters']['full_attention']['partial_rotary_factor'])} / local {hd} dims")
    a["learning_detail"]={"title":"Per-head sigmoid gate","lines":["Normalize Q/K then apply layer-specific RoPE.","One sigmoid scalar per query head broadcasts across the head value dimension."]}
    kernel=c["conv_L_cache"]
    nodes=[input_node(d),n("proj","Projection · B, C, x",1,.5,.78,f"{fmt(d)} → 3 × {fmt(d)}"),
           n("b","B · x",2,.33,.44,shape="box"),n("c","C",2,.83,.20),
           n("conv","Causal depthwise Conv1d",3,.33,.52,f"Kernel {kernel}","key"),
           n("mul","×",4,.33,shape="op"),n("out","Output projection",5,.33,.67,f"{fmt(d)} → {fmt(d)}")]
    edges=[e("x","proj"),e("proj","b",from_frac=.24),e("proj","c",from_frac=.83),e("b","conv"),e("conv","mul"),e("c","mul",from_port="top",route="auto",to_port="right"),e("mul","out")]
    annotate_edges(edges,{("x","proj"):[tensor("hidden","B","T",d)],("proj","b"):[tensor("B","B","T",d),tensor("x","B","T",d)],("proj","c"):[tensor("C","B","T",d)],("b","conv"):[tensor("B × x","B",d,"T")],("conv","mul"):[tensor("conv output","B",d,"T")],("c","mul"):[tensor("C","B",d,"T")],("mul","out"):[tensor("gated output","B","T",d)]})
    b={"id":"conv","title":"Gated causal short convolution","kind":"recurrent","count":f"{convs} layers","graph":graph(nodes,edges),
       "states":[{"id":"conv_history","node":"conv","kind":"conv","shape":["B",d,kernel-1],"capacity":"fixed","dtype":"activation","logical":True}],
       "cost":{"kind":"short_conv","layers":convs,"hidden":d,"kernel":kernel},
       "learning_detail":{"title":"Gated short convolution","lines":["Split in-projection as B, C, x; convolve B × x, multiply by C, transpose and project out.",
         f"Receptive field {kernel}; logical history holds the previous {kernel-1} projected features. Physical cache may retain a different padded buffer."]}}
    f=ffn(c,layers)
    attach(a,source,["Lfm3Attention.__init__","Lfm3Attention.forward"],[
        (["gateproj","sigmoid","mul"],"One sigmoid scalar per query head.","Lfm3Attention.forward"),
        (["qnorm","knorm","rope","cache"],"Q/K normalized before layer-specific RoPE and cache update.","Lfm3Attention.forward")])
    attach(b,source,["Lfm3ShortConv.__init__","Lfm3ShortConv.forward","Lfm3ShortConv._conv"],[
        (["proj","b","c","conv","mul","out"],"Project B/C/x, causal depthwise-convolve B × x and multiply by C, then output-project.","Lfm3ShortConv.forward")])
    attach(f,source,["Lfm3MLP.forward"],[(["gate","up","silu","multiply","down"],"SwiGLU via w1/w3/w2.","Lfm3MLP.forward")])
    main=serial_main(c,types,("Attention / convolution","Short convolution or Gated GQA",["conv","gqa"]),
        ("SwiGLU FFN",f"{fmt(c['intermediate_size'])} wide",["dense"]),post=c["use_sandwich_norm"])
    prefix=["conv","conv","full_attention"]
    motif=["conv","sliding_attention","conv","full_attention"]
    repeats=(len(types)-len(prefix)-1)//len(motif)
    if repeats>0 and types==prefix+motif*repeats+["conv"]:
        main["schedule_card"]={"title":"Layer order","rows":[
            {"label":"1–3","value":"2 Conv → Full GQA"},
            {"label":f"4–{3+4*repeats}","value":f"(Conv → Local → Conv → Full) × {repeats}"},
            {"label":str(len(types)),"value":"Conv"}]}
    main["evidence"]=[reference(source,s) for s in ("Lfm3DecoderLayer.__init__","Lfm3DecoderLayer.forward","Lfm3Model.forward")]
    return main,[b,a,f]


def gemma_attention(c,source,prefix,full,layers):
    d,q=c["hidden_size"],c["num_attention_heads"]
    dim=c["global_head_dim"] if full else c["head_dim"]
    shared_projection=full and c["attention_k_eq_v"]
    kv=c["num_global_key_value_heads"] if shared_projection else c["num_key_value_heads"]
    kind="full_attention" if full else "sliding_attention"
    rope_dim=int(dim*c["rope_parameters"][kind].get("partial_rotary_factor",1))
    a=gqa(d,q,kv,dim,layers,qk_norm=True,rope_dim=rope_dim)
    a.update(id="global_gqa" if full else "local_gqa",title=("Global GQA · shared K/V projection" if shared_projection else "Global GQA") if full else "Local GQA")
    g=a["graph"]
    g["nodes"].append(n("vnorm","V RMSNorm",2,.82,.27,"No learned scale"))
    g["edges"]=[item for item in g["edges"] if (item["from"],item["to"])!=("vproj","cache")]
    if shared_projection:
        g["nodes"]=[item for item in g["nodes"] if item["id"]!="vproj"]
        g["edges"]=[item for item in g["edges"] if item["to"]!="vproj"]
        node(a,"kproj").update(label="Shared K/V projection",lane=.69,width=.43,role="key")
        edge(a,"kproj","knorm")["from_frac"]=.22
        g["edges"].append(e("kproj","vnorm",from_frac=.82,tensors=[tensor("raw V","B","T",kv,dim)]))
        a["cost"]["kv_projection_count"]=1
    else:
        g["edges"].append(e("vproj","vnorm",tensors=[tensor("raw V","B","T",kv,dim)]))
    g["edges"].append(e("vnorm","cache",to_frac=.84,tensors=[tensor("V","B",kv,"T",dim)]))
    a["abstraction"]["edge_layout"].pop("vproj->cache",None)
    a["abstraction"]["edge_layout"]["vnorm->cache"]={"to_frac":.84,"label":"V"}
    if not full:
        a["states"]=[dict(cache_state("cache",kv,dim,window=c["sliding_window"]),logical=True)]
        a["cost"]["window"]=c["sliding_window"]
    node(a,"attn")["sub"]=f"Scale 1.0 · {q} Q / {kv} KV"
    for group in a["abstraction"]["groups"]:
        if group["id"]=="attn":
            group["sub"]=f"Scale 1.0 · {q} Q / {kv} KV · {dim}D"
    a["figure_detail"]={"lines":["Shared raw K/V; separate transforms" if shared_projection else ("Distinct K/V projections" if full else f"Local visibility {c['sliding_window']:,}")]}
    a["learning_detail"]={"title":"Normalized Q / K / V","lines":[
        f"RMSNorm(x) = x / √(mean(x²) + {c['rms_norm_eps']:g}). Q/K multiply by learned gain; V has no gain.",
        "RoPE uses half-rotation of Q/K and supplied cos/sin; unrotated dimensions are left unchanged.",
        "Attention score multiplier = 1.0."]}
    a["detail"]={"title":"K/V cache contract","lines":[
        "Q/K: RMSNorm then RoPE. V: RMSNorm without learned scale.",
        "Global attention shares the raw K/V projection; K and V are different after normalization and rotation." if shared_projection else "Local attention uses distinct K and V projections." if not full else "Global attention uses distinct K and V projections.",
        "K and V retain separate logical cache tensors. Attention score scaling is exactly 1.0."]}
    a.pop("overview_detail",None)
    attach(a,source,[prefix+"TextAttention.__init__",prefix+"TextAttention.forward"],[
        (["qnorm","knorm","rope","vnorm"],"Q and K have learned RMSNorm and RoPE; V has unscaled RMSNorm.",prefix+"TextAttention.forward"),
        (["attn"],"Attention uses a score multiplier of 1.0.",prefix+"TextAttention.__init__"),
        (["kproj","vnorm"] if shared_projection else ["kproj","vproj"],"Global K and V share the raw projection; local K and V are independently projected." if c["attention_k_eq_v"] else "K and V use independent projections.",prefix+"TextAttention.forward")])
    return a


def gemma(c,source):
    if c.get("num_kv_shared_layers",0) or c.get("hidden_size_per_layer_input",0):
        from llm_architecture_diagrams.adapters.deepened import gemma_ple
        return gemma_ple(c,source)
    if not c["attention_k_eq_v"] or c.get("use_double_wide_mlp",False) or c.get("use_bidirectional_attention")=="all":
        raise SpecError("Unsupported Gemma 4 variant")
    prefix="Gemma4Unified" if c["model_type"]=="gemma4_unified_text" else "Gemma4"
    types=c["layer_types"];layers=c["num_hidden_layers"];d=c["hidden_size"]
    local=gemma_attention(c,source,prefix,False,types.count("sliding_attention"))
    full=gemma_attention(c,source,prefix,True,types.count("full_attention"))
    if c.get("enable_moe_block"):
        return gemma_moe(c,source,local,full)
    f=ffn(c,layers,activate=c["hidden_activation"])
    attach(f,source,[prefix+"TextMLP.forward"],[
        (["gate","up","silu","multiply","down"],"Tanh-approximate GELU gate, multiply by up projection, then down-project.",prefix+"TextMLP.forward")])
    main=serial_main(c,types,("Attention","Local / global (different head widths)",["local_gqa","global_gqa"]),
        ("GeGLU FFN",f"{fmt(c['intermediate_size'])} wide",["geglu"]),post=True,
        embedding=[("embscale","Scale embedding",f"× √{d:,}")],
        head_suffix=[("softcap","Tanh soft cap",f"cap {c['final_logit_softcapping']:g}")],
        layer_suffix=[("layer_scale","Layer scalar","Checkpoint buffer")])
    main["evidence"]=[reference(source,prefix+s) for s in ("TextDecoderLayer.forward","TextModel.forward","ForCausalLM.forward")]
    return main,[local,full,f]


def gemma_moe(c,source,local,full):
    d,l,k,experts=(c[key] for key in ("hidden_size","num_hidden_layers","top_k_experts","num_experts"))
    m=routed_moe(d,l,experts,k,c["moe_intermediate_size"],c["intermediate_size"],"softmax")
    node(m,"logits").update(label="Router norm + projection",sub=f"Unscaled RMSNorm · scale / √{d}")
    node(m,"weights").update(label="Normalize + expert gain",sub="Learned per-expert scalar")
    node(m,"expert_in")["label"]="RMSNorm · routed inputs"
    node(m,"act").update(label="GeGLU",sub="GELU(gate) × up")
    node(m,"shared").update(label="Dense GeGLU branch",sub=f"Width {fmt(c['intermediate_size'])} · pre/post norm")
    node(m,"merge")["sub"]="Weighted sum → RMSNorm"
    m["title"]="Parallel dense FFN + sparse MoE"
    m["cost"]["shared_branch"]="dense"
    m["abstraction"]["groups"][0]["sub"]="Normalize x · Softmax → Top-K"
    m["abstraction"]["groups"][1].update(label=f"{k} routed GeGLU experts",sub="Separate pre/post RMSNorm")
    m["figure_detail"]={"lines":["Router reads the branch input before dense or expert pre-norm.","Combine separately normalized dense and routed outputs."]}
    m["learning_detail"]={"title":"Parallel GeGLU branches","lines":[
        "Router: RMSNorm without gain, learned input scale / √D, project to expert scores.",
        "Softmax all scores, select Top-K, renormalize, multiply by learned per-expert gain.",
        "Independent pre-normalized residual inputs feed dense and routed GeGLU branches.",
        "RMSNorm each branch output, add them, then apply the common post-FFN RMSNorm before the residual add."]}
    attach(m,source,["Gemma4TextRouter.forward","Gemma4TextExperts.forward","Gemma4TextMLP.forward","Gemma4TextDecoderLayer.forward"],[
        (["logits","scores","select","weights"],"Normalize router input and selected probabilities, then scale each expert weight.","Gemma4TextRouter.forward"),
        (["expert_in","act","shared","merge","sum"],"Separate dense and expert branch norms and combine the two outputs.","Gemma4TextDecoderLayer.forward")])
    main=serial_main(c,c["layer_types"],("Attention","Local / global (different head widths)",["local_gqa","global_gqa"]),
        ("Parallel GeGLU + MoE",f"{k}/{experts} routed + dense",["moe"]),post=True,ffn_pre_norm=False,
        embedding=[("embscale","Scale embedding",f"× √{d:,}")],
        head_suffix=[("softcap","Tanh soft cap",f"cap {c['final_logit_softcapping']:g}")],
        layer_suffix=[("layer_scale","Layer scalar","Checkpoint buffer")],ffn_types=["dense+moe"]*l)
    main["evidence"]=[reference(source,"Gemma4TextDecoderLayer.forward"),reference(source,"Gemma4TextModel.forward"),reference(source,"Gemma4ForCausalLM.forward")]
    return main,[local,full,m]


def cohere(c,source):
    if c.get("first_k_dense_replace",0) or c.get("mlp_layer_types") and set(c["mlp_layer_types"])!={"sparse"}:
        raise SpecError("Cohere adapter currently covers the all-MoE path")
    if c["expert_selection_fn"]!="sigmoid" or not c["norm_topk_prob"] or c["shared_expert_combination_strategy"]!="average":
        raise SpecError("Unreviewed Cohere routing variant")
    d,q,kv,hd,layers,vocab=(c[k] for k in ("hidden_size","num_attention_heads","num_key_value_heads","head_dim","num_hidden_layers","vocab_size"))
    types=c["layer_types"]
    a=gqa(d,q,kv,hd,layers)
    window_groups(a,types,c["sliding_window"]);local_rope(a,"RoPE local · NoPE global")
    m=routed_moe(d,layers,c["num_experts"],c["num_experts_per_tok"],c["intermediate_size"],
                 c["intermediate_size"]*c["num_shared_experts"],"topk_softmax")
    node(m,"weights").update(label="Sigmoid selected logits",sub="Divide by selected sum")
    g=m["graph"]
    sum_rank=node(m,"sum")["rank"]
    node(m,"out")["rank"]=sum_rank+2
    g["nodes"].append(n("average","Scale × 0.5",sum_rank+1,.63,.40,"Average shared + routed"))
    g["edges"]=[item for item in g["edges"] if (item["from"],item["to"])!=("sum","out")]
    g["edges"] += [e("sum","average",tensors=[tensor("sum","B","T",d)]), e("average","out",tensors=[tensor("hidden","B","T",d)])]
    m["abstraction"]["groups"][0]["sub"]="Top-K logits → sigmoid"
    m["figure_detail"]={"title":"Cohere expert routing","lines":["Top-K logits, sigmoid selected scores, normalize.","Average routed and shared outputs."]}
    m["learning_detail"]={"title":"Router and shared experts","lines":["Select Top-K from raw logits first.",
        "Sigmoid selected logits, then divide by their sum.",
        "The shared FFN combines with routed experts as (routed + shared) / 2."]}
    attach(a,source,["Cohere2MoeAttention.__init__","Cohere2MoeAttention.forward"],[
        (["rope","cache"],"Local layers rotate Q/K; global layers skip rotation. Update K/V cache.","Cohere2MoeAttention.forward")])
    attach(m,source,["Cohere2MoeTopKRouter.forward","Cohere2MoeSparseMoeBlock.forward","Cohere2MoeExperts.forward"],[
        (["logits","select","weights"],"Top-K logits, sigmoid selected logits, normalize their sum.","Cohere2MoeTopKRouter.forward"),
        (["shared","merge","sum","average"],"Average routed and shared outputs.","Cohere2MoeSparseMoeBlock.forward")])
    # The two parallel branches have one common normalized input and one add.
    norm="LayerNorm" if c["rms_norm_eps"] is None else "RMSNorm"
    ns=[n("tokens","Token IDs [B,T]",0,shape="text"),n("embed","Token embedding",1,.5,.70,f"D = {fmt(d)}"),
        n("layer_input","Layer input x",2,.5,.50,shape="text"),
        n("norm",norm,3,.5,.66),n("attn","Local / global GQA",4,.27,.42,"Attention branch","strong"),
        n("moe","Sparse MoE",4,.73,.42,f"{c['num_experts_per_tok']} / {c['num_experts']} experts","key"),
        n("sum","+",5,.5,shape="op"),n("final","Final "+norm,6,.5,.66),n("head","LM head",7,.5,.70,f"{fmt(d)} → {fmt(vocab)}"),
        n("logits",f"Logits [B,T,{fmt(vocab)}]",8,shape="text")]
    ns[4].update(refs=["gqa"],kind="attention");ns[5].update(refs=["moe"],kind="expert")
    es=[e("tokens","embed"),e("embed","layer_input"),e("layer_input","norm"),e("norm","attn",from_frac=.22),e("norm","moe",from_frac=.78),
        e("attn","sum",to_port="left"),e("moe","sum",to_port="right"),e("layer_input","sum",residual=True,route="left",from_port="left",to_port="bottom"),
        e("sum","final"),e("final","head"),e("head","logits")]
    for item in es:
        item["tensors"]=[tensor("token IDs","B","T")] if item["from"]=="tokens" else [tensor("logits" if item["to"]=="logits" else "hidden","B","T",vocab if item["to"]=="logits" else d)]
    main={"kind":"graph","hidden":d,"layers":layers,"vocab":vocab,"context":c["max_position_embeddings"],
          "tied_embeddings":c.get("tie_word_embeddings",False),
          "execution":{"unit":"decoder layer","independent_parameter_layers":layers,"executed_layers":layers,
                       "parameter_sharing":False,"layer_types":types,"ffn_types":["moe"]*layers},
          "graph":graph(ns,es,groups=[{"label":f"{layers} independent layers","label_right":pattern_text(types),"nodes":["layer_input","norm","attn","moe","sum"]}])}
    main["evidence"]=[reference(source,s) for s in ("Cohere2MoeDecoderLayer.forward","Cohere2MoeDecoderLayer.__init__","Cohere2MoeModel.forward")]
    return main,[a,m]

def build(config,name=None):
    c=config.get("text_config", config)
    meta=config["_diagram"]
    kind=c["model_type"]
    if kind not in FAMILIES:
        raise SpecError("Unreviewed expanded family")
    c={**c,"tie_word_embeddings":c.get("tie_word_embeddings",config.get("tie_word_embeddings",False))}
    source={"label":meta["source_label"],"url":meta["source_url"],"sha256":meta["source_sha256"]}
    if kind in ("granite","seed_oss"):
        main,modules=dense_models(c,source,kind)
    elif kind in ("gemma4_text","gemma4_unified_text"):
        main,modules=gemma(c,source)
    else:
        main,modules={"olmicro":olmicro,"afmoe":afmoe,"muse_glimmer_text":muse,"lfm3":lfm3,"cohere2_moe":cohere}[kind](c,source)
    return validate_spec({"schema_version":1,"title":name or meta["name"],"subtitle":meta["subtitle"],
        "parameter_summary":meta.get("parameters",""),"summary":f"{c['num_hidden_layers']} layers · D = {fmt(c['hidden_size'])}",
        "main":main,"modules":modules,"sources":[{"label":meta["config_label"],"url":meta["config_url"]},source],
        "footnote":"Reviewed text-backbone forward; checkpoint weights, auxiliary training heads, multimodal encoders and hardware kernels are outside this scope."})
