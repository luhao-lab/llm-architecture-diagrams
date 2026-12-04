"""Reusable, source-grounded diagrams of tensor layout and execution order.

The illustrative inputs are deliberately small. Actual model dimensions come
from the specification; example matrices are independent of model weights.
"""
from __future__ import annotations

import math
from llm_architecture_diagrams.rendering.graph import Box, INK, MUTED, WHITE, SpecError, palette

TEAL = "#235A5F"
GRAY = "#E9EEEE"
LINE = "#BBC8C8"
STREAM_COLORS = ("#D8E4F2", "#CDE7DB", "#EADCF2", "#F3DBAF")


def fit_text(c, x, y, value, width, size=14, weight=400, color=INK, anchor="middle"):
    value = str(value)
    c.text(x, y, value, min(size, width / max(1, len(value)) / .56), weight, color, anchor)


def cell_matrix(c, x, y, rows, cols, *, cell=30, selected=None, values=None,
                row_labels=None, col_labels=None, kind="attention"):
    """Render a labelled matrix. Selection and numeric values are independent."""
    if rows < 1 or cols < 1:
        raise SpecError("A matrix requires positive dimensions")
    selected = selected or set()
    if values is not None and (len(values) != rows or any(len(row) != cols for row in values)):
        raise SpecError("Matrix values must match its shape")
    accent, tint, _ = palette(kind)
    if col_labels:
        for j, label in enumerate(col_labels):
            fit_text(c, x+(j+.5)*cell, y-7, label, cell-2, 12, 500, MUTED)
    for i in range(rows):
        if row_labels:
            c.text(x-8, y+(i+.62)*cell, row_labels[i], 12, 500, MUTED, "end")
        for j in range(cols):
            on = (i,j) in selected
            c.rect(x+j*cell, y+i*cell, cell-1.5, cell-1.5, tint if on else GRAY,
                   accent if on else LINE, 1, 2)
            if values is not None:
                fit_text(c, x+(j+.5)*cell, y+(i+.65)*cell, values[i][j], cell-4, 13, 600, INK)
    return Box(x,y,cols*cell,rows*cell)


def tensor_strip(c, box, segments, *, height=32, caption=None):
    """Draw named tensor slices. Widths are schematic unless explicitly stated."""
    if not segments:
        raise SpecError("A tensor strip requires slices")
    if caption:
        c.text(box.x, box.y-9, caption, 13, 600, MUTED, "start")
    gap=3
    w=(box.w-gap*(len(segments)-1))/len(segments)
    for i, segment in enumerate(segments):
        label, color = segment
        x=box.x+i*(w+gap)
        c.rect(x,box.y,w,height,color,LINE,1,3)
        fit_text(c,x+w/2,box.y+height*.64,label,w-8,15,600)
    return Box(box.x,box.y,box.w,height)


def token_cells(c, x, y, count, cell, *, active=False, labels=(), kind="index"):
    accent,tint,_=palette(kind)
    for i in range(count):
        c.rect(x+i*cell,y,cell-2,cell-2,tint if active else GRAY,accent if active else LINE,1,3)
        if labels:
            fit_text(c,x+(i+.5)*cell,y+cell*.63,labels[i],cell-5,12,500)


def box_label(c, box, label, sub=None, kind=None):
    accent,tint,_=palette(kind) if kind else (LINE,WHITE,WHITE)
    c.rect(box.x,box.y,box.w,box.h,tint,accent,1.2,6)
    fit_text(c,box.x+box.w/2,box.y+box.h/2+(5 if sub is None else -2),label,box.w-14,15,600)
    if sub:
        fit_text(c,box.x+box.w/2,box.y+box.h/2+16,sub,box.w-14,12,400,MUTED)
    return box


def arrow(c, a, b, color=INK):
    c.wire([a,b],color,1.4,True)


def causal_cells(size, window=None):
    """Causal score cells for a miniature sequence; window includes current token."""
    if size < 1 or (window is not None and window < 1):
        raise SpecError("Invalid causal mask dimensions")
    return {(i,j) for i in range(size) for j in range(i+1) if window is None or i-j<window}


def delta_example():
    """One head, k/v=2, source order: decay, error correction, read.

    q is already scaled by sqrt(key dimension), as passed to the recurrence.
    """
    old=[[1.,2.],[3.,4.]]
    decay, beta = .5,.5
    k,v,q=[1.,0.],[2.,1.],[1/math.sqrt(2),0.]
    faded=[[decay*x for x in row] for row in old]
    prediction=[sum(k[i]*faded[i][j] for i in range(2)) for j in range(2)]
    delta=[beta*(v[j]-prediction[j]) for j in range(2)]
    update=[[k[i]*delta[j] for j in range(2)] for i in range(2)]
    state=[[faded[i][j]+update[i][j] for j in range(2)] for i in range(2)]
    read=[sum(q[i]*state[i][j] for i in range(2)) for j in range(2)]
    return dict(old=old,faded=faded,prediction=prediction,delta=delta,update=update,state=state,read=read,
                k=k,v=v,q=q,decay=decay,beta=beta)


def _positive(obj, fields):
    if any(type(obj.get(k)) is not int or obj[k] < 1 for k in fields):
        raise SpecError(f"Invalid {obj.get('kind')} illustration dimensions: {fields}")


def validate_illustration(obj):
    """Check a declarative visual, not its source provenance (compiler handles that)."""
    if not isinstance(obj,dict):
        raise SpecError("Mechanism illustration must be an object")
    kind=obj.get("kind")
    fields={
        "gqa":("heads","kv_heads","head_dim"), "indexed_attention":("heads","kv_heads","head_dim","topk"),
        "mla":("heads","kvrank","nope","value_dim"),
        "gdn":("key_heads","value_heads","key_dim","value_dim"),
        "mamba":("heads","head_dim","groups","state_size"),
        "moe":("experts","topk","width"), "ffn":("hidden","width","projections"),
        "group_selection":("tokens_per_group","max_selected_groups"),
        "residual_streams":("streams","hidden","bottleneck"),
        "ngram_embedding":("max_order","heads_per_order","head_dim"),
        "shared_loop":("independent_parameter_layers","executed_layers","rounds"),
    }
    if kind not in fields:
        raise SpecError(f"Unsupported illustration kind {kind!r}")
    _positive(obj,fields[kind])
    if kind in {"gqa","indexed_attention"} and obj["heads"] % obj["kv_heads"]:
        raise SpecError("Q heads must divide into KV groups")
    if kind=="mla" and (type(obj.get("rope")) is not int or obj["rope"]<0):
        raise SpecError("MLA rotary dimension must be nonnegative")
    if kind=="gdn" and obj["value_heads"] % obj["key_heads"]:
        raise SpecError("GDN value heads must divide into key groups")
    if kind=="moe" and obj["topk"]>obj["experts"]:
        raise SpecError("Top-K cannot exceed expert count")
    if kind=="ngram_embedding" and obj["max_order"]<2:
        raise SpecError("N-gram example requires an order of at least two")
    if kind=="group_selection" and (not 2<=obj["tokens_per_group"]<=8 or type(obj.get("include_tail",False)) is not bool):
        raise SpecError("Invalid grouped-index illustration")
    if kind=="shared_loop" and obj["independent_parameter_layers"]*obj["rounds"]!=obj["executed_layers"]:
        raise SpecError("Shared-loop execution depth mismatch")
    return obj


def mechanism_illustration(module):
    """Select a reusable visual from the canonical plan or verified template facts."""
    if "learning_illustration" in module:
        return validate_illustration(dict(module["learning_illustration"]))
    detail=module.get("figure_detail",{})
    if detail.get("group_selection"):
        return validate_illustration({"kind":"group_selection",**detail["group_selection"]})
    cost=module.get("cost",{}) or {}
    if cost.get("kind") in {"gqa","indexed_attention","mla","gdn","mamba","moe","ffn"}:
        return validate_illustration(dict(cost))
    execution=module.get("execution",{}) or {}
    if execution.get("parameter_sharing") and all(execution.get(k) is not None for k in
            ("independent_parameter_layers","executed_layers","rounds")):
        return validate_illustration({"kind":"shared_loop",**execution})
    return None


def heading(c,r,text,sub=None):
    c.text(r.x,r.y+18,text,19,700,TEAL,"start")
    if sub:
        fit_text(c,r.x,r.y+42,sub,r.w,13,400,MUTED,"start")


def _gqa(c,r,obj):
    heads,kv,dim=obj["heads"],obj["kv_heads"],obj["head_dim"]
    ratio=heads//kv
    vd=obj.get("value_dim",dim)
    heading(c,r,"Head sharing",f"{heads} Q heads · {kv} K/V heads · "+(f"Q/K {dim}D · V {vd}D" if vd!=dim else f"head_dim {dim}"))
    x,y,w=r.x,r.y+76,r.w
    groups=min(kv,3)
    gw=w/groups
    for i in range(groups):
        cx=x+(i+.5)*gw
        n=min(ratio,4)
        token_cells(c,cx-n*23/2,y,n,23,active=True,kind="attention")
        c.text(cx,y-7,f"{ratio} Q heads",12,600,MUTED)
        arrow(c,(cx,y+24),(cx,y+60))
        box_label(c,Box(cx-46,y+61,92,29),"1 K/V head",kind="index")
    if kv>groups:
        c.text(x+w-4,y+106,f"{kv} groups total",12,500,MUTED,"end")
    gy=y+149
    if obj["kind"]=="indexed_attention":
        topk=obj["topk"]
        c.text(x,gy-16,"Indexed causal attention",16,700,TEAL,"start")
        n=6; pick={0,2,4} if topk>=3 else set(range(topk))
        for i in range(n):
            token_cells(c,x+20+i*32,gy+15,1,32,active=i in pick,labels=[str(i)])
        c.text(x+20,gy+72,f"At most {topk} selected keys / query",14,600,TEAL,"start")
        c.text(x+20,gy+99,"Highlighted indices are illustrative.",13,400,MUTED,"start")
        return
    windows=[g.get("window") for g in obj.get("layer_groups",[]) if g.get("window")]
    if obj.get("window"):
        windows.append(obj["window"])
    chunks=[g["chunk_size"] for g in obj.get("layer_groups",[]) if g.get("chunk_size")]
    blocks=[g for g in obj.get("layer_groups",[]) if g.get("block_size")]
    if blocks:
        c.text(x,gy-33,"Illustration · block-sparse causal mask",16,700,TEAL,"start")
        size=6;cell=31
        # Two-slot blocks, at most current plus one historical block.
        selected={(i,j) for i in range(size) for j in range(i+1)
                  if j//2 in {i//2,0}}
        cell_matrix(c,x+60,gy,size,size,cell=cell,selected=selected,
                    row_labels=list("123456"),col_labels=list("123456"))
        c.text(x+278,gy+48,"Current block + selected history",13,500,MUTED,"start")
        fit_text(c,x+278,gy+77,f"{blocks[0]['topk_blocks']} × {blocks[0]['block_size']} slots / KV group",w-278,13,600,TEAL,"start")
        c.text(x+278,gy+106,"Shown: two-slot blocks",12,400,MUTED,"start")
    elif chunks:
        c.text(x,gy-33,"Chunked vs full causal mask",16,700,TEAL,"start")
        size=6; cell=27
        left=x+34; right=x+w/2+34
        visible={(i,j) for i in range(size) for j in range(i+1) if i//3==j//3}
        cell_matrix(c,left,gy,size,size,cell=cell,selected=visible,
                    row_labels=list("123456"),col_labels=list("123456"))
        cell_matrix(c,right,gy,size,size,cell=cell,selected=causal_cells(size),
                    row_labels=list("123456"),col_labels=list("123456"))
        fit_text(c,left+size*cell/2,gy+size*cell+23,f"Chunk {chunks[0]:,} (shown 3)",w/2-12,13,600)
        c.text(right+size*cell/2,gy+size*cell+23,"Full causal reference",13,600)
    elif windows:
        c.text(x,gy-33,"Causal visibility · miniature sequence",16,700,TEAL,"start")
        size=5; cell=31
        left=x+34; right=x+w/2+34
        cell_matrix(c,left,gy,size,size,cell=cell,selected=causal_cells(size,2),
                    row_labels=list("12345"),col_labels=list("12345"))
        cell_matrix(c,right,gy,size,size,cell=cell,selected=causal_cells(size),
                    row_labels=list("12345"),col_labels=list("12345"))
        fit_text(c,left+size*cell/2,gy+size*cell+23,f"Local window={windows[0]:,} (shown 2)",w/2-12,13,600)
        c.text(right+size*cell/2,gy+size*cell+23,"Full causal reference",13,600)
    else:
        c.text(x,gy-16,"Causal mask",16,700,TEAL,"start")
        cell_matrix(c,x+65,gy+3,5,5,cell=33,selected=causal_cells(5),
                    row_labels=list("12345"),col_labels=list("12345"))
        c.text(x+254,gy+50,"Rows: query tokens",13,500,MUTED,"start")
        c.text(x+254,gy+75,"Columns: key tokens",13,500,MUTED,"start")
        c.text(x+254,gy+100,"Colored: visible",13,600,TEAL,"start")


def _mla(c,r,obj):
    expanded=obj.get("cache_layout")=="expanded"
    tail="shared NoPE key" if obj.get("no_position_encoding") else "rotary key"
    heading(c,r,"Expanded KV cache" if expanded else "Compressed KV representation",f"{obj['heads']} query heads · latent rank {obj['kvrank']}"+(" · RoPE producer shown" if obj.get("layer_groups") else ""))
    x,y,w=r.x,r.y+87,r.w
    tensor_strip(c,Box(x,y,w,36),[(f"latent c_KV · {obj['kvrank']}","#D8E4F2")]+([(f"{tail} · {obj['rope']}","#F0D49D")] if obj["rope"] else []),caption="KV projection before expansion" if expanded else "Logical cached vector per token")
    arrow(c,(x+w/2,y+34),(x+w/2,y+83))
    box_label(c,Box(x+60,y+84,w-120,46),"Expanded K/V reference", "Cache written after expansion" if expanded else "Backend may keep compressed representation")
    arrow(c,(x+w/2,y+130),(x+w/2,y+172))
    tensor_strip(c,Box(x,y+174,w,36),[(f"K (NoPE) {obj['nope']}","#D8E4F2")]+([(f"K (shared NoPE) {obj['rope']}" if obj.get("no_position_encoding") else f"K (RoPE) {obj['rope']}","#F0D49D")] if obj["rope"] else [])+[(f"V {obj['value_dim']}","#CDE7DB")],caption="Cached per-head vectors" if expanded else "Per-head logical attention vectors")
    y+=256
    c.text(x,y,"Dimensions per token",15,700,TEAL,"start")
    c.text(x,y+26,f"Compressed: {obj['kvrank']+obj['rope']:,} scalars",14,600,INK,"start")
    c.text(x,y+49,f"Expanded K/V reference: {obj['heads']*(obj['nope']+obj['rope']+obj['value_dim']):,} scalars",14,500,MUTED,"start")
    c.text(x,y+77,"Reference forward stores expanded K and V." if expanded else "Expanded shape is a mathematical reference, not physical cache allocation.",11,400,MUTED,"start")


def _gdn(c,r,obj):
    heading(c,r,"One-token state update",f"State per layer: {obj['value_heads']} × {obj['key_dim']} × {obj['value_dim']} · one head shown")
    ex=delta_example(); x,y,w=r.x,r.y+89,r.w
    def matrix(label, name, cx, cy, kind):
        c.text(cx,cy-11,label,14,600,INK)
        vals=[[f"{v:g}" for v in row] for row in ex[name]]
        cell_matrix(c,cx-45,cy,2,2,cell=45,values=vals,selected={(i,j) for i in range(2) for j in range(2) if name!="update" or ex[name][i][j]!=0},kind=kind)
    centers=[x+w*.15,x+w*.5,x+w*.85]
    matrix("Sₜ₋₁","old",centers[0],y,"recurrent")
    matrix("S′ = λSₜ₋₁","faded",centers[1],y,"recurrent")
    matrix("Sₜ","state",centers[2],y,"recurrent")
    arrow(c,(centers[0]+49,y+45),(centers[1]-49,y+45)); c.text((centers[0]+centers[1])/2,y+34,"λ=0.5",12,600)
    arrow(c,(centers[1]+49,y+45),(centers[2]-49,y+45)); c.text((centers[1]+centers[2])/2,y+34,"+ Δ",12,600)
    yy=y+143
    c.text(x,yy,"Correct the memory at key k = (1, 0)",16,700,TEAL,"start")
    c.text(x,yy+26,"v = (2, 1)    β = 0.5",14,500,INK,"start")
    c.text(x,yy+49,"β(v − S′ᵀk) = (0.75, 0)",14,500,INK,"start")
    matrix("Δ = k ⊗ correction","update",x+w*.78,yy+28,"index")
    c.text(x,yy+103,"Only row 1 receives a correction.",13,600,TEAL,"start")
    c.text(x,yy+150,"Read:  q = (1/√2, 0),  y = Sₜᵀq",15,700,TEAL,"start")
    c.text(x,yy+176,f"y ≈ ({ex['read'][0]:.3f}, {ex['read'][1]:.3f})",15,500,INK,"start")
    c.text(x,yy+202,"2×2 state and fixed example numbers; q is the effective scaled query.",11,400,MUTED,"start")


def _mamba(c,r,obj):
    heading(c,r,"Selective state update",f"{obj['heads']} heads · {obj['head_dim']} channels · state size {obj['state_size']}")
    x,y,w=r.x,r.y+76,r.w
    tensor_strip(c,Box(x,y,w,40),[("Sₜ₋₁","#F0D49D"),("exp(Δₜ A)","#EADCF2")],caption="Decay history (one head, schematic)")
    arrow(c,(x+w/2,y+34),(x+w/2,y+77))
    box_label(c,Box(x+42,y+79,w-84,55),"Selective scan", "Sₜ = exp(ΔₜA) Sₜ₋₁ + Δₜ xₜ Bₜᵀ",kind="recurrent")
    arrow(c,(x+w/2,y+134),(x+w/2,y+183))
    tensor_strip(c,Box(x,y+184,w,34),[("Sₜ","#F0D49D"),("Cₜ read","#CDE7DB"),("Dₛ xₜ skip","#D8E4F2")])
    c.text(x,y+258,"Per-layer recurrent state",16,700,TEAL,"start")
    c.text(x,y+289,f"{obj['heads']} × {obj['head_dim']} × {obj['state_size']}",16,600,INK,"start")
    c.text(x,y+317,"History is carried in fixed-size state across tokens.",13,500,MUTED,"start")


def _moe(c,r,obj):
    heading(c,r,"Token-choice routing",f"{obj['topk']} / {obj['experts']} routed experts · expert width {obj['width']:,}"+(" · example block" if obj.get("example_geometry") else ""))
    x,y,w=r.x,r.y+86,r.w
    if obj.get("router")=="softmax_topk":
        c.text(x,y-8,"One token · toy probabilities after Softmax",14,600,TEAL,"start")
        probs=[.10,.20,.40,.30]
        cell=min(90,(w-60)/4)
        cell_matrix(c,x+30,y+20,1,4,cell=cell,values=[[f"{p:.2f}" for p in probs]],selected={(0,2),(0,3)},col_labels=["E1","E2","E3","E4"],kind="expert")
        yy=y+cell+42; mid=x+w/2
        box_label(c,Box(x+30,yy,w-60,48),"Top 2 (illustration)","E3: 0.40 · E4: 0.30",kind="expert")
        arrow(c,(mid,yy-20),(mid,yy))
        c.text(x,yy+78,"If normalize: (0.40, 0.30) / 0.70 = (4/7, 3/7)",13,600,INK,"start")
        c.text(x,yy+102,"Otherwise use original probabilities. Check config default.",12,400,MUTED,"start")
        yy+=130
        box_label(c,Box(x+20,yy,w*.47-24,60),"Routed expert sum","Σ pⱼ Eⱼ(x)",kind="expert")
        box_label(c,Box(x+w*.51,yy,w*.49-20,60),"Shared expert","σ(wₛᵀx) · Eₛ(x)",kind="expert")
        merge=(mid,yy+96)
        for cx in (x+20+(w*.47-24)/2,x+w*.51+(w*.49-20)/2):
            c.wire([(cx,yy+60),(cx,merge[1]),merge],INK,1.3,False)
        arrow(c,merge,(mid,yy+120))
        box_label(c,Box(x+38,yy+120,w-76,48),"Add routed + shared","Return one D-dimensional token",kind="expert")
        c.text(x,yy+195,"SwiGLU weights are independent for every expert.",13,500,MUTED,"start")
        return
    # Three tokens and six displayed experts illustrate a reduced routing problem.
    cols=min(6,obj["experts"]); k=min(2,obj["topk"],cols)
    chosen={(i,(2*i+j)%cols) for i in range(3) for j in range(k)}
    cell=min(51,(w-95)/cols)
    matrix=cell_matrix(c,x+73,y,3,cols,cell=cell,selected=chosen,
                       row_labels=["Token A","Token B","Token C"],col_labels=[f"E{i+1}" for i in range(cols)],kind="expert")
    c.text(x,y+matrix.h+26,f"Illustration: each token chooses {k} of {cols} experts.",13,500,MUTED,"start")
    yy=y+matrix.h+58
    if obj.get("routing_weight_location")=="input":
        flow="Weight inputs → expert FFN → sum"
    elif obj.get("latent_dim"):
        flow="Down to latent → expert FFN → weighted sum"
    else:
        flow="Route → expert FFN → weighted merge"
    box_label(c,Box(x+36,yy,w-72,45),flow,kind="expert")
    arrow(c,(x+w/2,yy+45),(x+w/2,yy+81))
    box_label(c,Box(x+62,yy+82,w-124,42),"Restore original hidden width" if obj.get("latent_dim") else "Return token to residual dimension")
    if obj.get("shared_width",0)>0:
        label="Dense FFN branch" if obj.get("shared_branch")=="dense" else "Shared expert"
        c.text(x,yy+157,f"{label} width {obj['shared_width']:,} · present for every token",14,600,TEAL,"start")


def _ffn(c,r,obj):
    heading(c,r,"Feature projection and gating",f"Hidden {obj['hidden']:,} · intermediate {obj['width']:,}")
    x,y,w=r.x,r.y+86,r.w
    tensor_strip(c,Box(x+45,y,w-90,34),[(f"x · {obj['hidden']:,}","#D8E4F2")])
    arrow(c,(x+w/2,y+32),(x+w/2,y+77))
    seg=[(f"Gate · {obj['width']:,}","#EADCF2"),(f"Up · {obj['width']:,}","#CDE7DB")] if obj["projections"]==3 else [(f"Intermediate · {obj['width']:,}","#CDE7DB")]
    tensor_strip(c,Box(x,y+79,w,34),seg)
    arrow(c,(x+w/2,y+111),(x+w/2,y+152))
    box_label(c,Box(x+60,y+153,w-120,45),"Activated intermediate" if len(seg)==1 else "Activation(gate) × up")
    arrow(c,(x+w/2,y+198),(x+w/2,y+243))
    tensor_strip(c,Box(x+45,y+245,w-90,34),[(f"Output · {obj['hidden']:,}","#D8E4F2")])
    c.text(x,y+312,"Widths are annotated; blocks are schematic.",12,400,MUTED,"start")


def _groups(c,r,obj):
    g,k=obj["tokens_per_group"],obj["max_selected_groups"]
    if obj.get("index_heads"):
        heading(c,r,"Separate index and token K/V banks",f"Index query: {obj['index_heads']} heads × {obj['index_head_dim']} · groups of {g} valid tokens")
        x,y,w=r.x,r.y+73,r.w; mid=x+w/2
        c.text(x,y,"Projected index keys (one key head)",14,600,TEAL,"start")
        cell=min(27,(w-20)/(3*g)); centers=[x+w*(i+.5)/3 for i in range(3)]
        for i,cx in enumerate(centers):
            token_cells(c,cx-g*cell/2,y+14,g,cell,active=True)
            arrow(c,(cx,y+14+cell),(cx,y+62))
            token_cells(c,cx-14,y+64,1,28,active=True)
        for cx in centers:c.wire([(cx,y+92),(cx,y+100)],palette('index')[0],1.2,False)
        c.wire([(centers[0],y+100),(centers[-1],y+100)],palette('index')[0],1.2,False)
        c.text(x,y+117,"Mean → norm → group-start RoPE",13,500,MUTED,"start")
        query=Box(x+6,y+130,147,52); scoring=Box(x+174,y+130,w-180,52)
        box_label(c,query,"Current index Q",f"{obj['index_heads']} × {obj['index_head_dim']}")
        box_label(c,scoring,"Score each complete group","Σ ReLU(qₕ·k_g) / √d",kind="index")
        arrow(c,query.port('right'),scoring.port('left'))
        score_x=scoring.x+scoring.w/2
        arrow(c,(score_x,y+100),scoring.port('top'),palette('index')[0])
        yy=y+211
        for i,(cx,score) in enumerate(zip(centers,(.8,.2,.6))):
            box_label(c,Box(cx-52,yy,104,36),f"g{i+1} · {score:.1f}",kind="index" if i!=1 else None)
        c.text(x,yy-8,"Toy scores for a single query",12,500,MUTED,"start")
        for cx in centers:arrow(c,(cx,yy+36),(cx,yy+56),LINE)
        box_label(c,Box(x+22,yy+57,w-44,44),f"Top {k:,} complete causal groups", "Toy: top 2 of 3 groups → g1 and g3",kind="index")
        c.wire([(mid,yy+101),(mid,yy+116),(centers[0],yy+116),(centers[0],yy+140)],palette('index')[0],1.2)
        c.wire([(mid,yy+116),(centers[2],yy+116),(centers[2],yy+140)],palette('index')[0],1.2)
        c.text(x,yy+191,"Original, uncompressed K/V cache · all S tokens",12,500,MUTED,"start")
        for i,cx in enumerate(centers):token_cells(c,cx-g*cell/2,yy+144,g,cell,active=i!=1)
        c.text(x,yy+217,f"Gather ≤ {k*g:,} original positions; append up to {g-1} tail tokens",13,600,INK,"start")
        c.text(x,yy+240,f"One index selection per query, shared by {obj['query_heads']} main Q heads.",12,400,MUTED,"start")
        return
    heading(c,r,"Select groups, gather token KV",f"{g} token keys → one index key · top {k:,} complete groups")
    x,y,w=r.x,r.y+89,r.w
    centers=[x+w*(i+.5)/3 for i in range(3)]; cell=min(32,(w/3-18)/g)
    for i,cx in enumerate(centers):
        on=i==0 or (i==2 and k>=2)
        c.text(cx,y-10,f"Group {i+1}",13,500,MUTED)
        token_cells(c,cx-cell*g/2,y,g,cell,active=on)
        arrow(c,(cx,y+cell),(cx,y+cell+48),palette("index")[0] if on else LINE)
        token_cells(c,cx-17,y+cell+50,1,34,active=on)
        c.text(cx+23,y+cell+72,f"s={ [0.8,0.2,0.6][i]:g}",12,500,MUTED,"start")
        arrow(c,(cx,y+cell+84),(cx,y+cell+110),palette("index")[0] if on else LINE)
    yy=y+cell+112
    box_label(c,Box(x+34,yy,w-68,48),"Top-K group IDs", f"Illustration: top {min(2,k)} of 3 groups",kind="index")
    arrow(c,(x+w/2,yy+48),(x+w/2,yy+88))
    picked=min(2,k)
    token_cells(c,x+(w-picked*g*cell)/2,yy+90,picked*g,cell,active=True)
    c.text(x,yy+90+cell+30,f"Gather ≤ {k*g:,} original KV token positions",15,600,TEAL,"start")
    if obj.get("include_tail"):
        c.text(x,yy+90+cell+54,f"Plus current unfinished group (0–{g-1} tokens)",13,500,MUTED,"start")


def _residual(c,r,obj):
    n,d=obj["streams"],obj["hidden"]
    heading(c,r,"Residual streams and gated injection",f"{n} streams × {d:,} · merge bottleneck {obj['bottleneck']:,}")
    x,y,w=r.x,r.y+80,r.w; shown=min(n,4)
    colors=[STREAM_COLORS[i%len(STREAM_COLORS)] for i in range(shown)]
    segments=[(f"h{i+1}" if i<shown-1 or n==shown else f"h{n}",color) for i,color in enumerate(colors)]
    tensor_strip(c,Box(x,y,w,34),segments,caption=f"Incoming residual · {n*d:,} features")
    mid=x+w/2
    arrow(c,(mid,y+33),(mid,y+69))
    box_label(c,Box(x+68,y+70,w-136,49),"Feature-gated mean",f"{n} × {d:,} → {d:,}",kind="other")
    arrow(c,(mid,y+119),(mid,y+155))
    box_label(c,Box(x+68,y+156,w-136,48),"Attention or MoE",f"f(m) · {d:,} features")
    arrow(c,(mid,y+204),(mid,y+244))
    box_label(c,Box(x+68,y+245,w-136,45),"Per-stream gated residual add", "h′ᵢ = hᵢ + αᵢ f(m)",kind="other")
    c.wire([(x+12,y+34),(x+12,y+268),(x+68,y+268)],palette("other")[0],1.4)
    c.text(x+18,y+170,"h",13,600,MUTED,"start")
    arrow(c,(mid,y+290),(mid,y+328))
    tensor_strip(c,Box(x,y+330,w,34),[(f"h′{i+1}" if i<shown-1 or n==shown else f"h′{n}",color) for i,color in enumerate(colors)])
    c.text(mid,y+385,f"{n} streams preserved · {n*d:,} features",14,600,TEAL)


def _ngram(c,r,obj):
    order,heads,dim=obj["max_order"],obj["heads_per_order"],obj["head_dim"]
    heading(c,r,"Lexical retrieval",f"Orders 2–{order} · {heads} hash heads / order · {dim} dims / head")
    x,y,w=r.x,r.y+80,r.w; n=min(order,4); cell=58
    start=x+(w-n*cell)/2
    token_cells(c,start,y,n,cell,labels=[f"t−{n-i-1}" if i<n-1 else "t" for i in range(n)],active=True,kind="other")
    for i,m in enumerate([2,n] if n>2 else [2]):
        right=start+n*cell; left=right-m*cell
        yy=y+cell+15+i*23
        c.wire([(left+2,yy-7),(left+2,yy),(right-3,yy),(right-3,yy-7)],palette("other")[0],1.4,False)
        c.text(left-6,yy,f"{m}-gram",12,600,MUTED,"end")
    yy=y+cell+83
    arrow(c,(start+n*cell/2,yy-24),(x+w/2,yy))
    box_label(c,Box(x+32,yy,w-64,46),"Hash each order/head → table row",kind="other")
    if obj.get("vocab_base"):
        c.text(x,yy+72,"mixedₙ = XORⱼ (token_id[t−j] × multiplierⱼ)",14,600,INK,"start")
        c.text(x,yy+95,"rowₙ,ₕ = (mixedₙ mod primeₙ,ₕ) + offsetₙ,ₕ",14,600,INK,"start")
        c.text(x,yy+118,f"Prime table sizes start near {obj['vocab_base']:,}; per-head offsets differ.",12,400,MUTED,"start")
        yy+=117
        arrow(c,(x+w/2,yy+9),(x+w/2,yy+82))
    else:
        arrow(c,(x+w/2,yy+46),(x+w/2,yy+82))
    total=(order-1)*heads
    tensor_strip(c,Box(x,yy+83,w,34),[(f"head {i+1}","#EADCF2") for i in range(min(4,total))]+([("…","#EADCF2")] if total>4 else []))
    c.text(x,yy+149,f"Concatenate {total} × {dim} = {total*dim:,} features",14,600,TEAL,"start")
    c.text(x,yy+175,"History resets at EOS/packed boundaries." if obj.get("vocab_base") else "Hash table indices depend on actual token IDs.",12,400,MUTED,"start")


def _loop(c,r,obj):
    layers,rounds=obj["independent_parameter_layers"],obj["rounds"]
    heading(c,r,"Shared parameters across execution rounds",f"{layers} parameter layers · {obj['executed_layers']} executed layers · {rounds} rounds")
    x,y,w=r.x,r.y+83,r.w
    shown=min(layers,5); row_w=w-104
    for j in range(min(rounds,5)):
        yy=y+49*j
        c.text(x,yy+20,f"Round {j+1}",13,500,MUTED,"start")
        tensor_strip(c,Box(x+92,yy,row_w,30),[(f"W{i+1}" if i<shown-1 or layers==shown else f"W{layers}",STREAM_COLORS[i%4]) for i in range(shown)],height=31)
    yy=y+49*min(rounds,5)
    c.text(x,yy+21,"Same colors and W labels indicate parameter reuse.",13,500,TEAL,"start")
    c.text(x,yy+46,"Cache sharing requires a separate verified state contract.",12,400,MUTED,"start")


DRAWERS={"gqa":_gqa,"indexed_attention":_gqa,"mla":_mla,"gdn":_gdn,"mamba":_mamba,
         "moe":_moe,"ffn":_ffn,"group_selection":_groups,"residual_streams":_residual,
         "ngram_embedding":_ngram,"shared_loop":_loop}


def draw_illustration(c, region, illustration):
    DRAWERS[validate_illustration(illustration)["kind"]](c,region,illustration)
