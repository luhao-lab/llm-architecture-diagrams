"""Verified model-family adapters and reusable mechanism graph builders.

A config supplies dimensions. A known implementation supplies semantics.
Unknown model types require an explicit architecture specification.
"""
from __future__ import annotations

from llm_architecture_diagrams.core.schema import SpecError, validate_spec
from llm_architecture_diagrams.core.semantic_graph import tensor

def n(id,label,rank,lane=.5,width=.65,sub=None,role="normal",shape="box"):
    value={"id":id,"label":label,"rank":rank,"lane":lane,"width":width,"role":role,"shape":shape}
    if sub is not None:
        value["sub"]=sub
    return value

def e(src,dst,**kwargs):
    return {"from":src,"to":dst,**kwargs}

def graph(nodes,edges,**kwargs):
    return {"nodes":nodes,"edges":edges,**kwargs}

def fmt(x):
    return f"{x:,}"

def metric(label, value):
    return {"label":label,"value":str(value)}

def input_node(d):
    return n("x",f"x  [B, T, {fmt(d)}]",0,shape="text")

def annotate_edges(edges, tensors):
    for edge in edges:
        key=(edge["from"],edge["to"])
        if key in tensors:
            edge["tensors"]=tensors[key]
    return edges

def annotate_runtime(nodes, contracts):
    for node in nodes:
        if node["id"] in contracts:
            node["runtime"]=contracts[node["id"]]

def cache_state(node, heads, dim, banks=2, window=None):
    return {"id":"kv","node":node,"kind":"kv","count":banks,
            "shape":["B",heads,"S",dim],"dtype":"activation",
            "capacity":"window" if window else "growing","window":window}

def swiglu_graph(d,intermediate):
    result=graph([
        input_node(d),
        n("gate","Gate projection",1,.25,.40,f"{fmt(d)} → {fmt(intermediate)}","key"),
        n("up","Up projection",1,.75,.40,f"{fmt(d)} → {fmt(intermediate)}","key"),
        n("silu","SiLU(gate)",2,.25,.40),
        n("multiply","×",3,shape="op"),
        n("down","Down projection",4,.50,.70,f"{fmt(intermediate)} → {fmt(d)}","key"),
        n("out",f"Output  [{fmt(d)}]",5,shape="text"),
    ],[
        e("x","gate",from_frac=.1),e("x","up",from_frac=.9),
        e("gate","silu"),e("silu","multiply",to_port="left"),
        e("up","multiply",to_port="right",route="auto"),
        e("multiply","down"),e("down","out"),
    ])
    annotate_edges(result["edges"],{
        ("x","gate"):[tensor("hidden","B","T",d)],("x","up"):[tensor("hidden","B","T",d)],
        **{pair:[tensor("intermediate","B","T",intermediate)] for pair in
           (("gate","silu"),("silu","multiply"),("up","multiply"),("multiply","down"))},
        ("down","out"):[tensor("hidden","B","T",d)],
    })
    return result

def dense_ffn(d,intermediate,count):
    return {"id":"dense","title":"Dense SwiGLU FFN","kind":"dense","count":f"{count} layers","expand":False,
        "graph":swiglu_graph(d,intermediate),
        "cost":{"kind":"ffn","layers":count,"hidden":d,"width":intermediate,"projections":3},
        "detail":{"title":"FFN parameter count","expand":False,"metrics":[
            metric("Linear weights / FFN",f"{3*d*intermediate/1e6:.2f}M")],
            "notes":[f"3 × {fmt(d)} × {fmt(intermediate)} linear weights (bias excluded).",
                     f"Gate and up project independently to {fmt(intermediate)}; down returns to {fmt(d)}."]}}

def gqa(d,heads,kv,dim,count,*,gated=False,qk_norm=False,rope_dim=None):
    if heads%kv:
        raise SpecError("Q heads must be divisible by KV heads")
    if rope_dim is None:
        rope_dim=dim
    kind="Gated GQA" if gated else ("Multi-head attention" if heads==kv else "Grouped-query attention")
    cache=2*kv*dim*2
    qwidth=heads*dim*(2 if gated else 1)
    qlane,klane,vlane=(.38,.62,.86) if gated else (.18,.50,.82)
    qproj_lane=.25 if gated else qlane
    ns=[input_node(d),
        n("qproj","Q + gate projection" if gated else "Q projection",1,qproj_lane,.43 if gated else .27,f"{fmt(d)} → {fmt(qwidth)}"),
        n("kproj","K projection",1,klane,.22 if gated else .27,f"{fmt(d)} → {fmt(kv*dim)}"),
        n("vproj","V projection",1,vlane,.22 if gated else .27,f"{fmt(d)} → {fmt(kv*dim)}")]
    es=[e("x","qproj",from_frac=.12),e("x","kproj",from_frac=.63),e("x","vproj",from_frac=.95)]
    qsrc,ksrc="qproj","kproj"
    rank=2
    if qk_norm:
        ns += [n("qnorm","Q RMSNorm",rank,qlane,.21 if gated else .27,f"{heads} × {dim}"),
               n("knorm","K RMSNorm",rank,klane,.21 if gated else .27,f"{kv} × {dim}")]
        es += [e("qproj","qnorm",from_frac=.75 if gated else .5),e("kproj","knorm")]
        qsrc,ksrc="qnorm","knorm"
        rank+=1
    if gated:
        ns.append(n("sigmoid","Sigmoid",2,.12,.18,"output gate"))
        es.append(e("qproj","sigmoid",from_frac=.20))
    if rope_dim:
        rope_lane=(qlane+klane)/2
        ns.append(n("rope","RoPE on Q / K",rank,rope_lane,.44 if gated else .60,f"{rope_dim} / {dim} dimensions"))
        es += [e(qsrc,"rope",to_frac=.25),e(ksrc,"rope",to_frac=.75)]
        qsrc=ksrc="rope"
        rank+=1
    ns += [n("cache","K/V · cache if enabled",rank,.76 if gated else .70,.42,f"{kv} KV heads × {dim}","key"),
           n("attn","Causal attention" if rope_dim else "Causal attention · NoPE",rank+1,.59 if gated else .50,.75 if gated else .80,f"{heads} Q heads · {heads//kv}:1 sharing","key")]
    es += [e(ksrc,"cache",from_frac=.75 if rope_dim else .5,to_frac=.28),e("vproj","cache",to_frac=.80,label="V" if rope_dim else None),
           e(qsrc,"attn",from_frac=.25 if rope_dim else .5,to_frac=.15,label="Q"),e("cache","attn",to_frac=.76)]
    out_lane=.59 if gated else .50
    if gated:
        ns += [n("mul","×",rank+2,out_lane,shape="op"),
               n("out","Output projection",rank+3,out_lane,.58,f"{fmt(heads*dim)} → {fmt(d)}")]
        es += [e("attn","mul"),e("sigmoid","mul",from_port="top",to_port="left",route="auto"),e("mul","out")]
    else:
        ns.append(n("out","Output projection",rank+2,out_lane,.58,f"{fmt(heads*dim)} → {fmt(d)}"))
        es.append(e("attn","out"))
    q_shape=tensor("Q","B",heads,"T",dim)
    k_shape=tensor("K","B",kv,"T",dim)
    v_shape=tensor("V","B",kv,"T",dim)
    attention_value=tensor("attention output","B","T",heads*dim)
    annotate_edges(es,{
        **{("x",id):[tensor("hidden","B","T",d)] for id in ("qproj","kproj","vproj")},
        ("qproj","qnorm"):[tensor("Q","B","T",heads,dim)],
        ("kproj","knorm"):[tensor("K","B","T",kv,dim)],
        ("qnorm","rope"):[q_shape],("knorm","rope"):[k_shape],
        ("qproj","rope"):[q_shape],("kproj","rope"):[k_shape],
        (qsrc,"attn"):[q_shape],(ksrc,"cache"):[k_shape],("vproj","cache"):[v_shape],
        ("cache","attn"):[tensor("K","B",kv,"S",dim),tensor("V","B",kv,"S",dim)],
        ("qproj","sigmoid"):[tensor("gate logits","B","T",heads*dim)],
        ("sigmoid","mul"):[tensor("gate","B","T",heads*dim)],
        ("attn","mul"):[attention_value],("mul","out"):[attention_value],("attn","out"):[attention_value],
    })
    attn_label=("Causal GQA" if heads!=kv else "Causal attention") if rope_dim else "Causal attention · NoPE"
    annotate_runtime(ns,{
        "qproj":[{"path":"q_proj","output":["B","T",qwidth]}],
        "kproj":[{"path":"k_proj","output":["B","T",kv*dim]}],
        "vproj":[{"path":"v_proj","output":["B","T",kv*dim]}],
        "out":[{"path":"o_proj","output":["B","T",d]}],
    })
    groups=[{"id":"attn","members":["cache","attn"],"label":attn_label,
             "sub":f"{heads} Q · {kv} KV · {dim} dims · KV cache","lane":out_lane,"width":.76,"role":"key"}]
    edge_layout={f"{qsrc}->attn":{"from_frac":.25 if rope_dim else .5,"to_frac":.18,"label":"Q"},
                 f"{ksrc}->cache":{"from_frac":.75 if rope_dim else .5,"to_frac":.50,"label":"K"},
                 "vproj->cache":{"to_frac":.84,"label":"V"}}
    if rope_dim:
        groups.insert(0,{"id":"qk","members":["qnorm","knorm","rope"] if qk_norm else ["rope"],
                        "label":"Q/K RMSNorm + RoPE" if qk_norm else "RoPE on Q/K",
                        "sub":f"{rope_dim} / {dim} RoPE dims","lane":(qlane+klane)/2,
                        "width":.44 if gated else .60})
        edge_layout.update({
            ("qproj->qnorm" if qk_norm else "qproj->rope"):{"from_frac":.75 if gated else .5,"to_frac":.25},
            ("kproj->knorm" if qk_norm else "kproj->rope"):{"to_frac":.75},
        })
    return {"id":"gqa","title":kind,"kind":"attention","count":f"{count} layers","graph":graph(ns,es),
        "abstraction":{"groups":groups,"edge_layout":edge_layout},
        "runtime_path":"self_attn",
        "states":[cache_state("cache",kv,dim)],
        "cost":{"kind":"gqa","layers":count,"hidden":d,"heads":heads,"kv_heads":kv,
                "head_dim":dim,"gated":gated},
        "detail_anchor":"cache",
        "figure_detail":{"facts":[metric("BF16 KV cache / token",f"{cache/1024:g} KiB/layer · {cache*count/1024:g} KiB total")]},
        "overview_detail":{"title":"KV sharing & cache","metrics":[
            metric("Query heads per KV head",heads//kv),
            metric("BF16 KV / layer / token",f"{cache/1024:g} KiB"),
            metric(f"All {count} layers / token",f"{cache*count/1024:g} KiB")],
            "lines":[f"K and V each [B, {kv}, T, {dim}]"]},
        "detail":{"title":"Head geometry & KV cache","graph":graph([
            n("kv","One shared K/V head",0,.50,.72,f"{kv} KV heads total · {dim} dims each"),
            n("qgroup",f"{heads//kv} query heads",1,.50,.70,f"{heads} Q heads total","key"),
        ],[e("kv","qgroup")]),
        "metrics":[
            metric("BF16 KV / layer / token",f"{cache/1024:g} KiB"),
            metric(f"KV / token · {count} layers",f"{cache*count/1024:g} KiB"),
        ],"notes":[
            f"RoPE applies to {rope_dim} of {dim} dimensions of Q/K only." if rope_dim else "No positional encoding in this attention implementation.",
            f"Q{' + gate' if gated else ''}: {fmt(qwidth)} · K/V: {fmt(kv*dim)} each.",
            f"O projection: {fmt(heads*dim)} → {fmt(d)}.",
        ]}}

def gdn(d,key_heads,value_heads,kdim,vdim,kernel,count):
    if value_heads%key_heads:
        raise SpecError("GDN value heads must be divisible by Q/K heads")
    qkv=2*key_heads*kdim+value_heads*vdim
    ns=[input_node(d),
        n("qkv","QKV projection",1,.26,.48,f"{fmt(d)} → {fmt(qkv)}"),
        n("abproj","a / b proj.",1,.63,.22,f"{value_heads} each"),
        n("zproj","z projection",1,.86,.20,f"{fmt(value_heads*vdim)}"),
        n("pre","Causal DW Conv1d + SiLU",2,.26,.48,f"kernel {kernel} · QKV split"),
        n("ab","Decay / write",2,.63,.22,"λ = exp(g), β = σ(b)"),
        n("z","SiLU(z)",2,.86,.20),
        n("qk","Q/K L2 norm",3,.20,.36,f"{key_heads} × {kdim} · Q / √{kdim}"),
        n("v","V",3,.45,.11,shape="text"),
        n("delta","Gated Delta Rule",4,.39,.72,f"{key_heads} Q/K → {value_heads} V heads · ×{value_heads//key_heads}","key"),
        n("norm","Per-head RMSNorm",5,.39,.47),
        n("mul","×",6,.39,shape="op"),
        n("out","Output projection",7,.39,.56,f"{fmt(value_heads*vdim)} → {fmt(d)}")]
    es=[e("x","qkv",from_frac=.12),e("x","abproj",from_frac=.65),e("x","zproj",from_frac=.94),
        e("qkv","pre"),e("abproj","ab"),e("zproj","z"),
        e("pre","qk",from_frac=.34),e("pre","v",from_frac=.88),
        e("qk","delta",to_frac=.24),e("v","delta",to_frac=.55),e("ab","delta",to_frac=.83),
        e("delta","norm"),e("norm","mul"),e("z","mul",from_port="top",to_port="right",route="auto"),e("mul","out")]
    error="vₜ − S′ₜᵀ kₜ"
    full_equations=[
        {"label":"Forget","formula":"S′ₜ = λₜ Sₜ₋₁"},
        {"label":"Correct","formula":f"δₜ = βₜ({error})"},
        {"label":"Write","formula":"Sₜ = S′ₜ + kₜ δₜᵀ"},
        {"label":"Read","formula":"yₜ = Sₜᵀ qₜ"}]
    equations=[dict(full_equations[0],label="Decay",canonical_steps=[0]),
               {"label":"Correct & write","formula":f"Sₜ = S′ₜ + βₜ kₜ({error})ᵀ","canonical_steps":[1,2]},
               dict(full_equations[3],canonical_steps=[3])]
    annotate_edges(es,{
        **{("x",id):[tensor("hidden","B","T",d)] for id in ("qkv","abproj","zproj")},
        ("qkv","pre"):[tensor("QKV","B","T",qkv)],
        ("abproj","ab"):[tensor("a","B","T",value_heads),tensor("b","B","T",value_heads)],
        ("zproj","z"):[tensor("z","B","T",value_heads,vdim)],
        ("pre","qk"):[tensor("Q","B","T",key_heads,kdim),tensor("K","B","T",key_heads,kdim)],
        ("pre","v"):[tensor("V","B","T",value_heads,vdim)],
        ("qk","delta"):[tensor("Q","B","T",key_heads,kdim),tensor("K","B","T",key_heads,kdim)],
        ("v","delta"):[tensor("V","B","T",value_heads,vdim)],
        ("ab","delta"):[tensor("decay","B","T",value_heads),tensor("beta","B","T",value_heads)],
        **{pair:[tensor("value heads","B","T",value_heads,vdim)] for pair in
           (("delta","norm"),("norm","mul"),("z","mul"),("mul","out"))},
    })
    annotate_runtime(ns,{
        "qkv":[{"path":"in_proj_qkv","output":["B","T",qkv]}],
        "abproj":[{"path":"in_proj_a","output":["B","T",value_heads]},
                  {"path":"in_proj_b","output":["B","T",value_heads]}],
        "zproj":[{"path":"in_proj_z","output":["B","T",value_heads*vdim]}],
        "out":[{"path":"out_proj","output":["B","T",d]}],
    })
    return {"id":"gdn","title":"Gated DeltaNet","kind":"recurrent","count":f"{count} layers","graph":graph(ns,es),
        "runtime_path":"linear_attn",
        "abstraction":{"groups":[{"id":"pre","members":["pre","qk","v"],"label":"DW Conv1d + SiLU",
                    "sub":f"k={kernel} · L2 Q/K · Q / √{kdim}","lane":.26,"width":.48}],
                    "bundles":[["qk->delta","v->delta"]],"edge_layout":{"qk->delta":{"to_frac":.3}}},
        "states":[{"id":"conv","node":"pre","kind":"conv","shape":["B",qkv,kernel],
                   "dtype":"activation","capacity":"fixed","count":1},
                  {"id":"recurrent","node":"delta","kind":"recurrent","shape":["B",value_heads,kdim,vdim],
                   "dtype":"fp32_reference","capacity":"fixed","count":1}],
        "cost":{"kind":"gdn","layers":count,"hidden":d,"key_heads":key_heads,"value_heads":value_heads,
                "key_dim":kdim,"value_dim":vdim,"kernel":kernel},
        "detail_anchor":"delta",
        "figure_detail":{"title":"Delta rule · one value head","equations":equations,
            "facts":[metric("Q/K and V dimensions",f"{key_heads} × {kdim} each → {value_heads} × {vdim}"),
                     metric("Fixed state / layer / batch",f"{value_heads} × {kdim} × {vdim}")],
            "lines":["Per V head: gₜ = −exp(A_log) · softplus(aₜ + dt_bias)",
                     "λₜ = exp(gₜ) · βₜ = σ(bₜ) · A_log and dt_bias learned"]},
        "overview_detail":{"title":"Delta Rule · state update","equation_flow":True,"equations":equations,
            "metrics":[metric("Fixed state / batch · H×K×V",f"{value_heads} × {kdim} × {vdim}")],
            "lines":[f"Q/K → V heads: {key_heads} → {value_heads}","One value head · column-vector convention"]},
        "detail":{"title":"Delta Rule · recurrent decode","equation_flow":True,"equations":full_equations,
            "metrics":[
                metric("Fixed state / batch · H×K×V",f"{value_heads} × {kdim} × {vdim}"),
                metric("Q/K → V heads",f"{key_heads} → {value_heads}"),
                metric("Retention λₜ","exp(gₜ)"),
                metric("Correction βₜ","σ(bₜ)"),
            ],"notes":[
                "Column-vector convention · one value head.",
                "gₜ = −exp(A_log) · softplus(aₜ + dt_bias).",
                f"State [B, {value_heads}, {kdim}, {vdim}] + Conv state; size independent of T.",
                f"{key_heads} Q/K → {value_heads} V heads (×{value_heads//key_heads}); q / √{kdim}.",
                f"QKV {fmt(qkv)} · z {fmt(value_heads*vdim)} · a/b {value_heads} each.",
            ]}}

def moe(d,experts,topk,intermediate,shared_width,count,*,shared_gate,router_sub,router_details=None,router_graph=None,expert_activation="SwiGLU"):
    if topk>experts or topk<=0:
        raise SpecError("Invalid Top-K expert count")
    ns=[input_node(d),
        n("router","Router",1,.14,.23,router_sub),
        n("routed",f"{topk} of {experts} experts",1,.48,.30,f"{expert_activation} {fmt(intermediate)} · weighted sum","key"),
        n("shared","Shared expert",1,.82,.29,f"Width {fmt(shared_width)} · "+("sigmoid gate" if shared_gate else "always on"),"key"),
        n("sum","+",2,.65,shape="op"),n("out",f"MoE output  [{fmt(d)}]",3,.65,shape="text")]
    es=[e("x","router",from_frac=.05),e("x","routed"),e("x","shared",from_frac=.95),
        e("router","routed"),e("routed","sum",to_port="left"),
        e("shared","sum",to_port="right"),e("sum","out")]
    if shared_width==0:
        if shared_gate:
            raise SpecError("A shared expert gate requires a shared expert")
        ns=[node for node in ns if node["id"] not in {"shared","sum"}]
        es=[edge for edge in es if not {edge["from"],edge["to"]}&{"shared","sum"}]
        es.append(e("routed","out"))
    annotate_edges(es,{
        **{("x",id):[tensor("hidden","B","T",d)] for id in ("router","routed","shared")},
        ("router","routed"):[tensor("expert indices","B","T",topk),tensor("routing weights","B","T",topk)],
        **{pair:[tensor("hidden","B","T",d)] for pair in
           (("routed","sum"),("shared","sum"),("sum","out"),("routed","out"))},
    })
    detail={"title":"One routed SwiGLU expert","graph":swiglu_graph(d,intermediate),"expand":False,
            "notes":router_details or []}
    if shared_gate:
        detail={"title":"Shared expert gate","graph":graph([
            input_node(d),
            n("shared","Shared SwiGLU",1,.25,.44,f"{fmt(d)} → {fmt(shared_width)} → {fmt(d)}","key"),
            n("gate","Linear + sigmoid",1,.75,.44,f"{fmt(d)} → 1"),
            n("multiply","×",2,.5,shape="op"),
            n("output",f"Gated shared output  [{fmt(d)}]",3,.5,.85,shape="text"),
        ],[e("x","shared",from_frac=.15),e("x","gate",from_frac=.85),
           e("shared","multiply",to_port="left"),e("gate","multiply",to_port="right"),
           e("multiply","output")]),
        "notes":["A scalar input-dependent sigmoid gate scales the shared FFN output per token."]}
    elif router_graph:
        detail={"title":"Grouped expert routing","graph":router_graph,"notes":router_details or []}
    elif expert_activation=="ReLU²":
        detail={"title":"ReLU² expert","graph":graph([
            input_node(d),n("up","Up projection",1,.5,.74,f"{fmt(d)} → {fmt(intermediate)}"),
            n("relu","ReLU²",2,.5,.52,role="key"),
            n("down","Down projection",3,.5,.74,f"{fmt(intermediate)} → {fmt(d)}"),
        ],[e("x","up"),e("up","relu"),e("relu","down")]),
        "notes":router_details or []}
    return {"id":"moe","title":"Sparse Mixture of Experts","kind":"expert","count":f"{count} layers",
        "graph":graph(ns,es),"detail_anchor":"shared" if shared_gate else "router","detail":detail,
        "cost":{"kind":"moe","layers":count,"hidden":d,"experts":experts,"topk":topk,
                "width":intermediate,"shared_width":shared_width,"shared_gate":shared_gate,
                "projections":2 if expert_activation=="ReLU²" else 3}}

def mla(d,heads,qrank,kvrank,nope,rope,vhead,count):
    ranksub=f"{fmt(d)} → {fmt(qrank)}" if qrank else f"{fmt(d)} → {fmt(heads*(nope+rope))}"
    qlabel="Q low-rank projection" if qrank else "Q projection"
    ns=[input_node(d),n("q",qlabel,1,.25,.42,ranksub),n("kv","Compressed KV + RoPE key",1,.75,.42,f"{fmt(d)} → {kvrank} + {rope}","key"),
        n("qexpand","Q RMSNorm + expand",2,.25,.42,f"{heads} × ({nope} + {rope})"),
        n("cache","KV norm + RoPE · cache",2,.75,.42,f"{kvrank} latent + {rope} shared key","key"),
        n("qrot","Q RoPE + NoPE",3,.25,.42),
        n("expand","Expand K/V",3,.75,.42,f"K: {nope}+{rope} · V: {vhead}"),
        n("attn","Causal latent attention",4,.50,.74,f"{heads} heads","key"),
        n("out","Output projection",5,.50,.58,f"{fmt(heads*vhead)} → {fmt(d)}")]
    es=[e("x","q",from_frac=.15),e("x","kv",from_frac=.85),e("q","qexpand"),e("kv","cache"),
        e("qexpand","qrot"),e("cache","expand"),e("qrot","attn",to_frac=.2),
        e("expand","attn",to_frac=.8),e("attn","out")]
    if not qrank:
        ns=[node for node in ns if node["id"]!="qexpand"]
        es=[edge for edge in es if "qexpand" not in (edge["from"],edge["to"])]
        es.append(e("q","qrot"))
    annotate_edges(es,{
        ("x","q"):[tensor("hidden","B","T",d)],("x","kv"):[tensor("hidden","B","T",d)],
        ("q","qexpand"):[tensor("Q latent","B","T",qrank)] if qrank else [],
        ("kv","cache"):[tensor("KV latent","B","T",kvrank),tensor("RoPE key","B","T",rope)],
        ("cache","expand"):[tensor("KV latent","B","S",kvrank),tensor("RoPE key","B","S",rope)],
        ("qexpand","qrot"):[tensor("Q","B","T",heads,nope+rope)],
        ("q","qrot"):[tensor("Q","B","T",heads,nope+rope)],
        ("qrot","attn"):[tensor("Q","B",heads,"T",nope+rope)],
        ("expand","attn"):[tensor("K","B",heads,"S",nope+rope),tensor("V","B",heads,"S",vhead)],
        ("attn","out"):[tensor("attention output","B","T",heads*vhead)],
    })
    return {"id":"mla","title":"Multi-head Latent Attention","kind":"attention","count":f"{count} layers",
        "graph":graph(ns,es),
        "states":[{"id":"latent","node":"cache","kind":"kv","shape":["B","S",kvrank+rope],
                   "dtype":"activation","capacity":"growing","count":1,"logical":True}],
        "cost":{"kind":"mla","layers":count,"hidden":d,"heads":heads,"qrank":qrank,
                "kvrank":kvrank,"nope":nope,"rope":rope,"value_dim":vhead},
        "detail_anchor":"cache",
        "figure_detail":{"facts":[metric("Compressed KV / token",f"{kvrank} + {rope} values · {(kvrank+rope)*2*count/1024:g} KiB total (BF16)")]},
        "overview_detail":{"title":"Compressed KV cache","metrics":[
            metric("Values / layer / token",f"{kvrank} + {rope} = {kvrank+rope}"),
            metric("BF16 / layer / token",f"{(kvrank+rope)*2/1024:g} KiB"),
            metric(f"All {count} layers / token",f"{(kvrank+rope)*2*count/1024:g} KiB")],
            "lines":["KV latent + shared positional key"]},
        "detail":{"title":"Compressed KV representation","graph":graph([
            n("latent",f"KV latent · {kvrank}",0,.25,.44,role="key"),
            n("rope",f"RoPE key · {rope}",0,.75,.44),
            n("cached",f"Cache entry · {kvrank+rope} values",1,.5,.90,role="key"),
        ],[e("latent","cached",to_frac=.25),e("rope","cached",to_frac=.75)]),
        "metrics":[
            metric("BF16 KV / layer / token",f"{(kvrank+rope)*2/1024:g} KiB"),
            metric(f"KV / token · {count} layers",f"{(kvrank+rope)*2*count/1024:g} KiB"),
        ],"notes":[f"Q rank {qrank} · KV rank {kvrank}.",
            f"Per head: Q/K NoPE {nope} + RoPE {rope}, V {vhead}.",
            "Reference forward: cache latents, then expand K/V.",
        ]}}

def mamba2(d,heads,head_dim,groups,state_size,kernel,count):
    inner=heads*head_dim
    conv_dim=inner+2*groups*state_size
    proj=inner+conv_dim+heads
    ns=[input_node(d),n("proj","Input projection + split",1,.5,.92,f"{fmt(d)} → {fmt(proj)} · z / xBC / Δ"),
        n("conv","Causal DW Conv1d + SiLU",2,.25,.44,f"kernel {kernel} · x, B, C"),
        n("dt","Time step Δ",2,.61,.24,"bias + softplus"),
        n("z","SiLU(z)",2,.85,.20),
        n("ssm","Selective SSM scan",3,.37,.70,f"{heads} heads × {head_dim} · {groups} B/C groups","key"),
        n("mul","×",4,.37,shape="op"),
        n("norm","Grouped RMSNorm",5,.37,.48,f"{groups} groups"),
        n("out","Output projection",6,.37,.58,f"{fmt(inner)} → {fmt(d)}")]
    es=[e("x","proj"),e("proj","conv",from_frac=.2),e("proj","dt",from_frac=.62),e("proj","z",from_frac=.88),
        e("conv","ssm",to_frac=.25),e("dt","ssm",to_frac=.82),e("ssm","mul"),
        e("z","mul",from_port="top",to_port="right",route="auto"),e("mul","norm"),e("norm","out")]
    return {"id":"mamba","title":"Mamba-2","kind":"recurrent","count":f"{count} blocks","graph":graph(ns,es),
        "states":[{"id":"conv","node":"conv","kind":"conv","shape":["B",conv_dim,kernel],"count":1,
                   "dtype":"activation","capacity":"fixed"},
                  {"id":"ssm","node":"ssm","kind":"recurrent","shape":["B",heads,head_dim,state_size],
                   "dtype":"activation","capacity":"fixed","logical":True,"count":1}],
        "cost":{"kind":"mamba","layers":count,"hidden":d,"heads":heads,"head_dim":head_dim,
                "groups":groups,"state_size":state_size,"kernel":kernel},
        "figure_detail":{"title":"Selective state update · one head",
            "equations":[
                {"label":"Update","formula":"Sₜ = exp(Δₜ A) Sₜ₋₁ + Δₜ xₜ Bₜᵀ"},
                {"label":"Read + skip","formula":"yₜ = Sₜ Cₜ + Dₛ xₜ"}],
            "facts":[metric("Fixed state / batch",f"{heads} × {head_dim} × {state_size}"),
                     metric("B/C group sharing",f"{heads//groups} heads per group")],
            "lines":["A = −exp(A_log) · Dₛ learned skip · Δ from bias + softplus"]},
        "detail_anchor":"ssm","detail":{"title":"Fixed recurrent state","metrics":[
            metric("SSM state / batch · H×P×N",f"{heads} × {head_dim} × {state_size}"),
            metric("B/C group count",groups),metric("Conv channels",fmt(conv_dim))],
            "lines":["State independent of sequence length",f"Prefill: chunked scan · decode: state update"],
            "notes":["A and D are learned input-independent parameters; Δ, B and C depend on the input.","The SiLU gate is applied before grouped RMSNorm."]}}

def indexed_attention(d,heads,kv,dim,topk,count):
    """Gather attention with supplied indices. The upstream indexer is unspecified."""
    if heads%kv or topk<=0:
        raise SpecError("Invalid indexed attention head or index count")
    ns=[n("x",f"x [B, T, {fmt(d)}]",0,.30,.46,shape="text"),
        n("indices","Selected indices",0,.80,.32,f"[B, T, {topk}]","key"),
        n("q","Q projection",1,.16,.27,f"{d} → {heads*dim}"),
        n("kv","K/V projection",1,.51,.35,f"{d} → 2 × {kv*dim}"),
        n("cache","K/V cache if enabled",2,.51,.35,f"{kv} heads × {dim}"),
        n("gather","Gather selected K/V",3,.60,.52,f"At most {topk} positions","key"),
        n("attention","Indexed attention",4,.5,.67,f"{heads} Q heads · selected keys","key"),
        n("out","Output projection",5,.5,.58,f"{heads*dim} → {d}")]
    es=[e("x","q"),e("x","kv"),e("kv","cache"),e("cache","gather"),
        e("indices","gather",route="right",from_port="right",to_port="right"),
        e("q","attention",route="left",from_port="left",to_port="left"),
        e("gather","attention"),e("attention","out")]
    annotate_edges(es,{
        ("x","q"):[tensor("hidden","B","T",d)],("x","kv"):[tensor("hidden","B","T",d)],
        ("kv","cache"):[tensor("K","B",kv,"T",dim),tensor("V","B",kv,"T",dim)],
        ("cache","gather"):[tensor("K","B",kv,"S",dim),tensor("V","B",kv,"S",dim)],
        ("indices","gather"):[tensor("indices","B","T",topk)],
        ("q","attention"):[tensor("Q","B",heads,"T",dim)],
        ("gather","attention"):[tensor("selected K","B",kv,"T",topk,dim),
                                tensor("selected V","B",kv,"T",topk,dim)],
        ("attention","out"):[tensor("attention output","B","T",heads*dim)],
    })
    return {"id":"indexed","title":"Indexed attention","kind":"attention","count":f"{count} layers",
            "graph":graph(ns,es,inputs=["x","indices"],outputs=["out"]),
            "states":[cache_state("cache",kv,dim)],
            "cost":{"kind":"indexed_attention","layers":count,"hidden":d,"heads":heads,
                    "kv_heads":kv,"head_dim":dim,"topk":topk,"gated":False},
            "figure_detail":{"facts":[metric("Attention key count",f"≤ {topk} / query")],
                             "lines":["Upstream selection/indexer cost is separate."]}}


def shared_loop(d,parameter_layers,rounds):
    """A fixed-depth shared block; surrounding prelude/coda are modeled separately."""
    if min(d,parameter_layers,rounds)<=0:
        raise SpecError("Shared loop dimensions must be positive")
    ns=[n("in","Round input",0,shape="text"),
        n("block",f"{parameter_layers} shared layers",1,.5,.63,f"Hidden {fmt(d)}","key"),
        n("out","Round output",2,shape="text")]
    es=[e("in","block"),e("block","out"),
        e("out","in",feedback=True,route="right",from_port="right",to_port="right",label="Next round")]
    for edge in es:
        edge["tensors"]=[tensor("hidden","B","T",d)]
    return {"id":"loop","title":"Shared execution block","kind":"other","count":f"{rounds} rounds",
            "graph":graph(ns,es,inputs=["in"],outputs=["out"]),
            "execution":{"unit":"layer","independent_parameter_layers":parameter_layers,
                         "executed_layers":parameter_layers*rounds,"rounds":rounds,
                         "parameter_sharing":True},
            "figure_detail":{"facts":[metric("Parameter layers",parameter_layers),
                                     metric("Executed layers",parameter_layers*rounds)]}}

def compact_schedule(pattern,max_width=9,min_covered=8):
    """Fold adjacent identical motifs; retain the original order of every block."""
    segments=[]
    cursor=0
    while cursor<len(pattern):
        limit=min(max_width,len(pattern)-cursor)
        best=None
        for width in range(1,limit+1):
            motif=pattern[cursor:cursor+width]
            repeats=1
            while pattern[cursor+repeats*width:cursor+(repeats+1)*width]==motif:
                repeats+=1
            covered=width*repeats
            if repeats>=2 and covered>=min_covered and (best is None or covered>len(best[0])*best[1]):
                best=(motif,repeats)
        motif,repeats=best or (pattern[cursor:cursor+limit],1)
        segments.append((motif,repeats))
        cursor+=len(motif)*repeats
    return segments

def nemotron_from_config(c,meta,name=None):
    pattern=c["hybrid_override_pattern"]
    layers=c["num_hidden_layers"]
    if len(pattern)!=layers or set(pattern)!={"M","E","*"}:
        raise SpecError("Nemotron-H adapter expects a complete M/E/* hybrid block pattern.")
    if c.get("mlp_hidden_act")!="relu2" or c.get("moe_latent_size") is not None or c.get("n_shared_experts",1)!=1:
        raise SpecError("This adapter covers non-latent ReLU² experts with one shared expert.")
    if c.get("mamba_hidden_act")!="silu" or c.get("sliding_window") or c.get("n_group",1)!=1 or not c.get("norm_topk_prob",True):
        raise SpecError("This adapter covers SiLU Mamba-2, global NoPE GQA and normalized single-group routing.")
    d=c["hidden_size"]; vocab=c["vocab_size"]
    mamba_count,moe_count,attention_count=(pattern.count(x) for x in "ME*")
    symbols={"M":"Mamba-2", "E":"MoE", "*":"GQA"}
    segments=compact_schedule(pattern)
    rows=[]
    offset=0
    nodes=[n("tokens","Token IDs [B,T]",0,shape="text"),
           n("embed","Token embedding",1,.5,.65,f"D = {fmt(d)}")]
    stage_ids=[]
    kinds={"M":"recurrent","E":"expert","*":"attention"}
    def pattern_runs(motif):
        # Factor contiguous repeated units while retaining the configuration order.
        runs=[]
        cursor=0
        while cursor<len(motif):
            unit=next((unit for unit in ("M*E","ME") if motif.startswith(unit,cursor)),motif[cursor])
            if runs and runs[-1][0]==unit:
                runs[-1][1]+=1
            else:
                runs.append([unit,1])
            cursor+=len(unit)
        return runs

    for index,(motif,repeats) in enumerate(segments):
        runs=pattern_runs(motif)
        if len(runs)==1:
            runs[0][1]*=repeats
            display_repeats=1
        else:
            display_repeats=repeats
        end=offset+len(motif)*repeats
        rows.append({"label":f"{offset+1}–{end}","motif":motif,"repeat":repeats})
        node_id=f"stage_{index}"
        item=n(node_id,f"Layers {offset+1}–{end}",index+2,.5,.87,shape="sequence")
        item.update(pattern_repeat=display_repeats,pattern_rows=[
            {"repeat":count,"items":[{"label":symbols[code],"kind":kinds[code],"code":code} for code in unit]}
            for unit,count in runs
        ],kind="other")
        nodes.append(item);stage_ids.append(node_id);offset=end

    # Assign each expanded module to one actual stage. Prefer distinct anchors
    # in the order of the three mechanism families to keep callouts legible.
    available=list(zip((node for node in nodes if node["id"] in stage_ids),rows))
    for code,ref in (("M","mamba"),("*","gqa"),("E","moe")):
        candidates=[(node,row) for node,row in available if code in row["motif"]]
        if not candidates:
            candidates=[(node,row) for node,row in zip(nodes[2:],rows) if code in row["motif"]]
        node,row=(candidates[0] if code=="E" else candidates[-1])
        node.setdefault("refs",[]).append(ref)
        available=[entry for entry in available if entry[0] is not node]

    rank=len(segments)+2
    nodes.extend([n("norm","Final RMSNorm",rank,.5,.56),n("head","LM head",rank+1,.5,.65,f"{fmt(d)} → {fmt(vocab)}"),
                  n("logits",f"Logits [B,T,{fmt(vocab)}]",rank+2,shape="text")])
    spine=[node["id"] for node in nodes]
    edges=[e(a,b) for a,b in zip(spine,spine[1:])]
    main={"kind":"graph","hidden":d,"vocab":vocab,"layers":layers,"context":c["max_position_embeddings"],
          "execution":{"unit":"block","independent_parameter_layers":layers,"executed_layers":layers,
                       "motif":pattern,"parameter_sharing":False,
                       "embedding_head_shared":c.get("tie_word_embeddings",False)},
          "layer_segments":rows,
          "graph":graph(nodes,edges,spine=spine,groups=[{"nodes":stage_ids,
                  "label":f"{layers} independent blocks","label_right":"x + Op(RMSNorm(x))"}])}
    a=gqa(d,c["num_attention_heads"],c["num_key_value_heads"],c["head_dim"],attention_count,rope_dim=0)
    a["title"]="Grouped-query attention · NoPE"
    a["count"]=f"{attention_count} blocks"
    b=mamba2(d,c["mamba_num_heads"],c["mamba_head_dim"],c["n_groups"],c["ssm_state_size"],c["conv_kernel"],mamba_count)
    m=moe(d,c["n_routed_experts"],c["num_experts_per_tok"],c["moe_intermediate_size"],c["moe_shared_expert_intermediate_size"],moe_count,
          shared_gate=False,router_sub="Sigmoid · Top-K",expert_activation="ReLU²",
          router_details=["Expert selection uses score correction bias. Gather and normalize original sigmoid scores before scaling."])
    m["count"]=f"{moe_count} blocks"
    m["figure_detail"]={"title":"ReLU² expert","flow":[f"Up {fmt(d)}→{fmt(c['moe_intermediate_size'])}","ReLU²",f"Down {fmt(c['moe_intermediate_size'])}→{fmt(d)}"]}
    return validate_spec({"schema_version":1,"title":name or meta.get("name","Nemotron-H"),
        "subtitle":meta.get("subtitle","Heterogeneous Mamba-2 / GQA / MoE decoder"),"parameter_summary":meta.get("parameters",""),
        "summary":f"{layers} blocks · config context {fmt(c['max_position_embeddings'])}","main":main,"modules":[b,a,m],
        "sources":[{"label":meta.get("config_label","Supplied config.json"),"url":meta.get("config_url","")},
                   {"label":"Nemotron-H source (74b3ff8)","url":SOURCES["nemotron_h"],"sha256":"e469efaf59df2a3a3d2b373fac5fb09cc3e9298a523c793bf650c54bedb05894"}],
        "footnote":""})

SOURCES={
    "qwen3": "https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py",
    "llama": "https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py",
    "qwen3_5_moe_text": "https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py",
    "qwen3_5_text": "https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py",
    "deepseek_v3": "https://github.com/huggingface/transformers/blob/main/src/transformers/models/deepseek_v3/modeling_deepseek_v3.py",
    "nemotron_h": "https://github.com/huggingface/transformers/blob/main/src/transformers/models/nemotron_h/modeling_nemotron_h.py",
}

def from_config(config:dict,name=None):
    meta=config.get("_diagram",{})
    c=config.get("text_config",config.get("llm_config",config))
    kind=c.get("model_type",config.get("model_type"))
    from llm_architecture_diagrams.adapters.compatibility import validate_activation
    validate_activation(c,kind=kind)
    if kind == "ernie5_5_moe":
        from llm_architecture_diagrams.adapters.ernie55 import build as ernie_build
        return ernie_build(config,name)
    if kind in {"kimi_linear","deepseek_v4","deepseek_v41_text"} or config.get("model_type")=="sensenova_loop":
        from llm_architecture_diagrams.adapters.frontier import build as frontier_build
        return frontier_build(config,name)
    from llm_architecture_diagrams.adapters.variants import FAMILIES as VARIANTS, build as variant_build
    if kind in VARIANTS:
        return variant_build(config,name)
    from llm_architecture_diagrams.adapters.recurrent import FAMILIES as RECURRENT, build as recurrent_build
    if kind in RECURRENT:
        return recurrent_build(config,name)
    from llm_architecture_diagrams.adapters.deepened import FAMILIES as DEEPENED, build as deepened_build
    if kind in DEEPENED:
        return deepened_build(config,name)
    from llm_architecture_diagrams.adapters.advanced import FAMILIES as ADVANCED, build as advanced_build
    if kind in ADVANCED or (kind=="nemotron_h" and c.get("layers_block_type") and config.get("_diagram",{}).get("source_sha256")):
        return advanced_build(config,name)
    if kind=="qwen3_5_moe":
        kind="qwen3_5_moe_text"
    if kind not in SOURCES:
        from llm_architecture_diagrams.adapters.expanded import FAMILIES as EXPANDED, build as expanded_build
        if kind in EXPANDED:
            return expanded_build(config, name)
        from llm_architecture_diagrams.adapters.catalog import FAMILIES, build
        if kind in FAMILIES:
            return build(config, name)
        raise SpecError(f"Unsupported config model_type {kind!r}; provide a source-derived --spec instead.")
    if kind=="nemotron_h":
        return nemotron_from_config(c,meta,name)
    d=c["hidden_size"]; layers=c["num_hidden_layers"]; vocab=c["vocab_size"]
    q=c["num_attention_heads"]; kv=c["num_key_value_heads"]
    if c.get("hidden_act","silu")!="silu":
        raise SpecError("This adapter expects a SwiGLU/SILU implementation. Use an explicit spec for other activations.")
    main={"kind":"decoder","hidden":d,"layers":layers,"vocab":vocab,
          "tied_embeddings":c.get("tie_word_embeddings",False)}
    if c.get("max_position_embeddings"):
        main["context"]=c["max_position_embeddings"]
    foot=""
    if kind in ("qwen3","llama"):
        if c.get("use_sliding_window") or any(t!="full_attention" for t in c.get("layer_types",[])):
            raise SpecError("Sliding or heterogeneous attention needs an explicit spec.")
        hd=c.get("head_dim",d//q); inter=c["intermediate_size"]
        a=gqa(d,q,kv,hd,layers,qk_norm=kind=="qwen3")
        f=dense_ffn(d,inter,layers)
        main.update(attention={"label":"Attention","sub":a["title"],"kind":"attention","refs":["gqa"]},
                    ffn={"label":"SwiGLU FFN","sub":f"Intermediate {fmt(inter)}","kind":"dense","refs":["dense"]},
                    schedule=["Layer pattern",f"{layers} identical-structure layers"])
        mods=[f,a]
        foot=f"{layers} growing KV caches · independent decoder layers"
    elif kind in ("qwen3_5_moe_text", "qwen3_5_text"):
        types=c.get("layer_types")
        if not types or len(types)!=layers or set(types)-{"full_attention","linear_attention"}:
            raise SpecError("Qwen hybrid adapter requires explicit layer_types matching num_hidden_layers.")
        full=types.count("full_attention"); rec=types.count("linear_attention")
        if not full or not rec or not c.get("attn_output_gate",True):
            raise SpecError("This adapter expects gated full attention and GDN layers.")
        if kind=="qwen3_5_moe_text":
            experts=c["num_experts"]; topk=c["num_experts_per_tok"]
            m=moe(d,experts,topk,c["moe_intermediate_size"],c["shared_expert_intermediate_size"],layers,
                  shared_gate=True,router_sub="Softmax · Top-K")
        else:
            m=dense_ffn(d,c["intermediate_size"],layers)
        m["overview"]=False
        hd=c["head_dim"]
        factor=c.get("partial_rotary_factor",c.get("rope_parameters",{}).get("partial_rotary_factor",1))
        a=gqa(d,q,kv,hd,full,gated=True,qk_norm=True,rope_dim=int(hd*factor))
        b=gdn(d,c["linear_num_key_heads"],c["linear_num_value_heads"],c["linear_key_head_dim"],
              c["linear_value_head_dim"],c["linear_conv_kernel_dim"],rec)
        mods=[m,a,b]
        period=next((p for p in range(1,layers+1) if layers%p==0 and types==types[:p]*(layers//p)),layers)
        base=types[:period]
        short=lambda t:"GDN" if t=="linear_attention" else "GQA"
        groups=[]
        for t in base:
            label=short(t)
            if groups and groups[-1][0]==label:
                groups[-1][1]+=1
            else:
                groups.append([label,1])
        pattern=" → ".join(f"{num} {label}" for label,num in groups)
        schedule=["Layer pattern",pattern if len(pattern)<45 else f"{rec} GDN / {full} GQA",f"{layers//period} repeats · {rec} / {full} layers"]
        main.update(attention={"label":"Attention","sub":"Gated DeltaNet or Gated GQA","kind":"attention","refs":["gqa","gdn"]},
                    ffn=({"label":"Sparse MoE","sub":f"{topk} / {experts} routed + 1 gated shared","kind":"expert","refs":["moe"],
                          "callout":{"label":"Expert FFN","value":fmt(c["moe_intermediate_size"])}} if kind=="qwen3_5_moe_text" else
                         {"label":"SwiGLU FFN","sub":f"Intermediate {fmt(c['intermediate_size'])}","kind":"dense","refs":["dense"]}),schedule=schedule)
        if len(groups)<=4:
            main["layer_pattern"]={"runs":[{"label":label,"count":num,
                "kind":"recurrent" if label=="GDN" else "attention"} for label,num in groups],
                "repeats":layers//period,"summary":f"{rec} GDN · {full} GQA layers",
                "annotation":["Cache types","GDN state · GQA KV cache"]}
        foot=f"{full} growing KV caches + {rec} fixed-size recurrent states · {layers} independent layers"
    else:
        first=c["first_k_dense_replace"]
        if c.get("moe_layer_freq",1)!=1 or not 0<=first<layers:
            raise SpecError("Nonstandard DeepSeek layer schedule needs an explicit spec.")
        if c.get("scoring_func","sigmoid")!="sigmoid" or c.get("topk_method","noaux_tc")!="noaux_tc":
            raise SpecError("Different routing semantics require a source-derived spec.")
        experts=c.get("n_routed_experts",c.get("num_local_experts"))
        inter=c["moe_intermediate_size"]; topk=c["num_experts_per_tok"]; shared=c["n_shared_experts"]
        groups=c["n_group"]; selected_groups=c["topk_group"]
        norm="Normalize" if c.get("norm_topk_prob",True) else "Use raw"
        routing=graph([
            n("score",f"{experts} sigmoid expert scores",0,.43,.80),
            n("groups",f"Select {selected_groups} of {groups} groups",1,.43,.74,"Bias-corrected top-2 sum",role="key"),
            n("experts",f"Top-{topk} expert indices",2,.43,.74,role="key"),
            n("weights",f"{norm} weights × {c['routed_scaling_factor']}",3,.43,.80,"Gather original sigmoid scores"),
        ],[e("score","groups"),e("groups","experts"),e("experts","weights"),
           e("score","weights",from_port="right",to_port="right",route="right")])
        m=moe(d,experts,topk,inter,inter*shared,layers-first,shared_gate=False,
              router_sub="Sigmoid · grouped Top-K",router_details=[
                f"{c['n_group']} groups, Top-{c['topk_group']} groups · Top-{topk} experts",
                f"{'Normalized' if c.get('norm_topk_prob',True) else 'Unnormalized'} routed scores × {c['routed_scaling_factor']}",
                "Shared expert output is added directly.",
                *(["Normalize selected scores with denominator Σ selected s + 1e-20."] if c.get("norm_topk_prob",True) else []),
              ],router_graph=routing)
        m["figure_detail"]={"title":"Grouped expert routing","flow":[f"{experts} scores",f"{selected_groups}/{groups} groups",f"Top-{topk}",f"{norm} × {c['routed_scaling_factor']}"],"lines":["Rank with correction bias; weight with original sigmoid scores."]}
        a=mla(d,q,c["q_lora_rank"],c["kv_lora_rank"],c["qk_nope_head_dim"],c["qk_rope_head_dim"],c["v_head_dim"],layers)
        mods=[m]
        refs=["moe"]
        if first:
            mods.insert(0,dense_ffn(d,c["intermediate_size"],first)); refs.insert(0,"dense")
        mods.append(a)
        main.update(attention={"label":"Attention","sub":"Multi-head Latent Attention","kind":"attention","refs":["mla"]},
                    ffn={"label":"Dense FFN or MoE" if first else "Sparse MoE","sub":f"Dense {fmt(c['intermediate_size'])} · expert {fmt(inter)}" if first else f"Top-{topk} routed · expert {fmt(inter)}","kind":"expert","refs":refs},
                    schedule=["Layer pattern",f"First {first} dense, then {layers-first} MoE",f"MLA in all {layers} layers"])
        foot="Compressed MLA KV representation · independent decoder layers"
    sources=[{"label":meta.get("config_label","Supplied config.json"),"url":meta.get("config_url","")},
             {"label":meta.get("source_label",kind+" reference forward"),"url":meta.get("source_url",SOURCES[kind])}]
    if meta.get("source_sha256"):
        sources[1]["sha256"]=meta["source_sha256"]
    elif kind=="qwen3_5_moe_text":
        sources[1]["sha256"]="5b94f3aabcb4602c6ce5c96b915b2ac058c74038bcb21d327499b5a00e17a2ae"
    spec={"schema_version":1,"title":name or meta.get("name") or config.get("_name_or_path") or kind,
          "subtitle":meta.get("subtitle","Text backbone · source-backed config adapter"),
          "parameter_summary":meta.get("parameters",""),
          "summary":f"{layers} layers · hidden size {fmt(d)}"+(f" · configured context {fmt(c['max_position_embeddings'])}" if c.get("max_position_embeddings") else ""),
          "main":main,"modules":mods,"sources":sources,"footnote":foot}
    return validate_spec(spec)
