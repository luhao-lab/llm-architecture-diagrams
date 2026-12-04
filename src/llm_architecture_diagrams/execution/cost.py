"""Execution-stage projections and analytical, explicitly scoped cost estimates."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path

from llm_architecture_diagrams.rendering.graph import SpecError, render, validate_spec
from llm_architecture_diagrams.core.semantic_graph import architecture_ir, execution_schedule, main_graph, module_graph


PHASES = ("train","prefill","decode")


def causal_pairs(tokens, past=0, window=None):
    """Number of logically visible causal query/key pairs (not padded kernel work)."""
    if tokens<1 or past<0 or (window is not None and window<1):
        raise SpecError("Invalid sequence or attention window")
    if window is None:
        return tokens*past+tokens*(tokens+1)//2
    growing=max(0,min(tokens,window-past))
    return growing*past+growing*(growing+1)//2+(tokens-growing)*window


def chunked_causal_pairs(tokens, past, chunk):
    """Count causal pairs within non-overlapping token chunks."""
    if min(tokens,chunk)<1 or past<0:
        raise SpecError("Invalid chunked attention dimensions")
    def prefix(length):
        complete, remainder=divmod(length,chunk)
        return complete*chunk*(chunk+1)//2+remainder*(remainder+1)//2
    return prefix(past+tokens)-prefix(past)


def local_block_sparse_pairs(tokens,past,block_size,topk_blocks):
    """Causal pairs for full historical blocks plus the prioritized current block."""
    if min(tokens,block_size,topk_blocks)<1 or past<0:
        raise SpecError("Invalid block-sparse dimensions")
    def prefix(length):
        complete,remainder=divmod(length,block_size)
        growing=min(complete,topk_blocks)
        full=block_size*block_size*(growing*(growing-1)//2+max(0,complete-growing)*(topk_blocks-1))
        full+=complete*block_size*(block_size+1)//2
        return full+remainder*min(complete,topk_blocks-1)*block_size+remainder*(remainder+1)//2
    return prefix(past+tokens)-prefix(past)


def grouped_attention_pairs(tokens, past, group_size, topk_groups):
    """Logical causal index scores and selected original-token pairs, unpadded."""
    if min(tokens,group_size,topk_groups)<1 or past<0:
        raise SpecError("Invalid grouped attention dimensions")
    def prefix(n):
        q,r=divmod(n,group_size)
        return group_size*q*(q-1)//2+q*(r+1)
    def capped(n):
        boundary=group_size*topk_groups-1
        return prefix(min(n,boundary))+max(0,n-boundary)*topk_groups
    def tails(n):
        return n*(n+1)//2-group_size*prefix(n)
    end=past+tokens
    groups=prefix(end)-prefix(past)
    selected=(capped(end)-capped(past))*group_size+tails(end)-tails(past)
    return groups,selected


def compressed_group_pairs(tokens,past,ratio,topk=None):
    """Count visible complete compressed slots for every current query."""
    if min(tokens,ratio)<1 or past<0 or (topk is not None and topk<1):
        raise SpecError('Invalid compressed attention dimensions')
    def prefix(length):
        end=min(length,ratio*topk-1) if topk is not None else length
        q,r=divmod(end,ratio)
        return ratio*q*(q-1)//2+q*(r+1)+(length-end)*(topk or 0)
    return prefix(past+tokens)-prefix(past)


def module_compute(module,batch,tokens,past,phase):
    cost=module.get("cost")
    if not cost:
        return {"known":False,"reason":"No source-backed cost declaration"}
    kind=cost["kind"]
    d,layers=cost["hidden"],cost["layers"]
    parameter_layers=cost.get("parameter_layers",layers)
    if not 0<parameter_layers<=layers:
        raise SpecError("Parameter layer count must be positive and at most the execution count")
    if min(d,layers,batch,tokens)<=0:
        raise SpecError("Cost dimensions must be positive")
    projection=core=conv=extra_params=0
    weight_params=active_params=None
    weight_extra=None
    notes=[]
    if kind in {"gqa","indexed_attention"}:
        h,k,dim=cost["heads"],cost["kv_heads"],cost["head_dim"]
        vd=cost.get("value_dim",dim)
        q=h*dim+cost.get("gate_width",h*dim if cost.get("gated") else 0)
        kv_count=cost.get("kv_projection_count",2)
        def weights(count):
            kv=k*(dim+vd) if count==2 else k*dim*count
            return d*(q+kv+h*vd)
        weight_params=weights(kv_count)
        groups=cost.get("layer_groups",[{"layers":layers,"window":cost.get("window")}])
        if sum(group["layers"] for group in groups)!=layers:
            raise SpecError("Attention layer groups must account for all layers")
        pairs=0
        for group in groups:
            window=group.get("window")
            if kind=="indexed_attention":
                window=min(window,cost["topk"]) if window else cost["topk"]
            if group.get("chunk_size"):
                group_pairs=chunked_causal_pairs(tokens,past,group["chunk_size"])
            elif group.get("block_size"):
                group_pairs=local_block_sparse_pairs(tokens,past,group["block_size"],group["topk_blocks"])
            else:
                group_pairs=causal_pairs(tokens,past,window)
            pairs+=group["layers"]*group_pairs
            extra_params+=group["layers"]*(weights(group.get("kv_projection_count",kv_count))-weight_params)
        core=2*batch*h*(dim+vd)*pairs
        notes.append("Logical causal score/value matmuls; softmax, masks, normalization and padding excluded.")
        if any(group.get("kv_projection_count",kv_count)==0 for group in groups):
            notes.append("KV-sharing consumers have no K/V projection weights or independent KV cache.")
        if any(group.get("block_size") for group in groups):
            notes.append("Selected blocks include the causal current block; count selected token pairs in unpadded sequences.")
        if kind=="indexed_attention":
            notes.append("At most Top-K selected keys per query; indexer and gather traffic excluded.")
    elif kind=="shared_mqa":
        h,hd,qr,g,r=(cost[k] for k in ('heads','head_dim','qrank','output_groups','output_rank'))
        weight_params=d*qr+qr*h*hd+d*hd+h*hd*r+g*r*d+qr*cost.get("gate_qrank_width",0)
        groups=cost['layer_groups']
        if sum(group['layers'] for group in groups)!=layers:
            raise SpecError('Shared MQA groups must cover all layers')
        raw_pairs=causal_pairs(tokens,past,cost['window'])
        pairs=sum(group['layers']*(raw_pairs+(compressed_group_pairs(tokens,past,group['ratio'],cost['index_topk'] if group.get('indexed',group['ratio']==4) else None) if group['ratio'] else 0)) for group in groups)
        core=4*batch*h*hd*pairs
        notes.append('One shared K=V vector per slot. Count window slots plus selected complete pooled slots (even if their raw tokens overlap). Grouped O weights are independent.')
        notes.append('Compression and indexing counted separately. Sink, rotary transforms, grouping, quantization and memory traffic are excluded.')
    elif kind=="kv_compressor":
        groups=cost['layer_groups']
        if sum(group['layers'] for group in groups)!=layers:
            raise SpecError('Compressor group count mismatch')
        weight_params=2*d*cost['head_dim']
        extra_params=sum(group['layers']*(group['coff']*group.get('projections',2)-2)*d*cost['head_dim'] for group in groups)
        notes.append('Ratio 1 uses a single projection, ratio 2 uses two nonoverlapping projections.' if any('projections' in group for group in groups) else 'Two FP32 value/gate linear projections; ratio-4 overlap doubles projected width.')
        notes.append('Featurewise pooling, position bias, RMSNorm and RoPE excluded.')
    elif kind=="v4_indexer":
        h,hd,qr=cost['index_heads'],cost['index_head_dim'],cost['qrank']
        weight_params=qr*h*hd+d*h+4*d*hd
        core=2*batch*layers*h*(hd+1)*compressed_group_pairs(tokens,past,cost['group_size'])
        notes.append('Includes independent overlapping compressor projections, all complete-group score pairs and head aggregation. Quantization, Hadamard and Top-K excluded.')
    elif kind=="v41_indexer":
        h, hd, qr = (cost[k] for k in ('index_heads','index_head_dim','qrank'))
        groups=cost['layer_groups']
        if sum(group['layers'] for group in groups)!=layers:
            raise SpecError('CSA2 indexer groups must cover all index sources')
        weight_params=qr*h*hd+d*h
        extra_params=sum(group['layers']*cost['main_head_dim']*hd for group in groups if group['owns_k'])
        core=2*batch*h*(hd+1)*sum(group['layers']*compressed_group_pairs(tokens,past,group['ratio']) for group in groups)
        notes.append('Only Full sources own index K projection. All index sources own Q and weights; estimate logical causal score pairs before candidate masking.')
        notes.append('Pinned reference computes dense index scores before masking. Production sparse candidate compute, Top-K, quantization, and communication excluded.')
    elif kind=="engram":
        streams=cost['streams']
        weight_params=cost['hash_columns']*cost['embedding_dim']*(streams+1)*d
        core=2*batch*tokens*layers*streams*d
        notes.append(f"{cost['table_rows']*cost['embedding_dim']:,} table parameters accessed sparsely; table storage and lookup traffic are separate from linear matmuls.")
        notes.append('Counts joint K/V projection and per-stream dot products; hashing, dequantization, normalization and gated residual arithmetic excluded.')
    elif kind=="grouped_index_attention":
        h,k,dim=cost["heads"],cost["kv_heads"],cost["head_dim"]
        ih,idim=cost["index_heads"],cost["index_head_dim"]
        weight_params=d*(2*h*dim+2*k*dim+h*dim+(ih+1)*idim)
        groups,selected=grouped_attention_pairs(tokens,past,cost["group_size"],cost["topk_groups"])
        core=batch*layers*(2*ih*idim*groups+4*h*dim*selected)
        notes.append("Logical causal index-score and selected token QK/AV pairs; dense fallback can perform additional masked work.")
        notes.append("Index group pooling, top-k, normalization, softmax, gathering and communication are excluded.")
    elif kind=="residual_streams":
        wide=d*cost["streams"]; rank=cost["bottleneck"]
        weight_params=2*wide*rank+wide*cost["streams"]
        extra_params=2*wide*rank if cost.get("final_merge") else 0
        notes.append("Independent sublayer gate projections plus optional final feature mixer; elementwise gating and RMSNorm excluded.")
    elif kind=="ngram_embedding":
        wide=d*cost["streams"]
        weight_params=cost["embedding_dim"]*(wide+d)
        conv=2*batch*tokens*layers*wide*cost["kernel"]
        core=2*batch*tokens*layers*wide
        notes.append("K/V projections, per-stream gate dot products and depthwise convolution; lexical table is accessed by row, not a dense matmul.")
    elif kind=="kda":
        h,hd,kernel=cost["heads"],cost["head_dim"],cost["kernel"]
        width=h*hd
        weight_params=4*d*width+(2*d*width if cost.get("direct_gates") else 2*(d*hd+hd*width))+d*h
        conv=2*batch*tokens*layers*3*width*kernel
        core=batch*tokens*layers*h*(7*hd*hd+2*hd)
        notes.append("Vector log-decay per key coordinate; recurrent-equivalent FLOPs and fixed FP32 state. Chunked implementation and gate/norm operations differ.")
    elif kind=="ihc":
        streams=cost["streams"]
        weight_params=2*streams*streams*d
        extra_params=streams*streams*d  # learned final head
        core=2*batch*tokens*d*streams*(layers+1)
        notes.append("Independent pre/post projection and final learned collapse; elementwise gated add excluded.")
    elif kind=="mhc":
        streams=cost["streams"]
        weight_params=(2+streams)*streams*(streams*d)
        if cost.get("final_hc_head"):
            extra_params=streams*streams*d
        core=2*batch*tokens*d*(layers*(streams+streams*streams)+(streams if cost.get("final_pre_collapse") else 0))
        notes.append("Pre-collapse and residual matrix mixing. Post gates, Sinkhorn normalization, activation and communication excluded.")
    elif kind=="compressed_dsa_indexer":
        h,hd,qr,g=(cost[key] for key in ("index_heads","index_head_dim","qrank","group_size"))
        weight_params=qr*h*hd+2*d*hd+d*h
        groups,_=grouped_attention_pairs(tokens,past,g,cost["topk_groups"])
        core=2*batch*layers*h*(hd+1)*groups
        notes.append("Logical complete-group scores; featurewise softmax pooling, masking, selection and gathering excluded.")
    elif kind=="inkling_attention":
        h,k,hd,dr,extent,kernel=(cost[key] for key in ("heads","kv_heads","head_dim","rel_dim","rel_extent","kernel"))
        weight_params=d*(3*h*hd+2*k*hd+h*(dr+1)+(2*k*kernel if cost["dynamic"] else 0))+dr*extent
        # Both local/global forms use one input-projected sink and relative-bias bank.
        # The distance-profile matrix is applied independently to every query head.
        core=4*batch*layers*h*hd*causal_pairs(tokens,past,cost.get("window"))
        core+=2*batch*tokens*layers*(h-1)*dr*extent
        conv=2*batch*tokens*layers*2*k*hd*kernel
        notes.append("Relative-bias profiles, Q/K/V and feature gate projections, KV convolution and logical AV/QK arithmetic. Softmax, clip and elementwise operations excluded.")
    elif kind=="inkling_postconv":
        weight_params=0
        conv=4*batch*tokens*layers*d*cost["kernel"]
        notes.append("Two residual depthwise short convolutions per layer visit. Attention, AttnRes and MoE counted in their own modules.")
    elif kind=="inkling_attnres":
        weight_params=0
        core=4*batch*tokens*d*cost["score_entries"]
        notes.append(f"Depth-wise read across block states; {cost['query_vectors']} learned query vectors. No persistent sequence cache.")
    elif kind=="inkling_loop_message":
        weight_params=16*d*cost["rank"]
        core=4*batch*tokens*layers*d*4*cost["bank_size"]
        notes.append("Four independent bottleneck gates per core layer, applied only after the first pass; four learned retrieval queries per core layer.")
    elif kind=="structural":
        weight_params=0
        notes.append("A detail view of arithmetic already included in another module.")
    elif kind=="gdn":
        kh,vh,k,v=cost["key_heads"],cost["value_heads"],cost["key_dim"],cost["value_dim"]
        qkv=2*kh*k+vh*v
        weight_params=d*(qkv+2*vh*v+2*vh)
        conv=2*batch*tokens*layers*qkv*cost["kernel"]
        # The four recurrent operations count decay, memory read, outer update
        # and output read. This is a recurrent-equivalent algorithmic estimate.
        core=batch*tokens*layers*vh*(7*k*v+2*v)
        notes.append("Delta core counts recurrent-equivalent arithmetic; chunked prefill/training kernel FLOPs differ.")
    elif kind=="short_conv":
        weight_params=4*d*d
        conv=2*batch*tokens*layers*d*cost["kernel"]
        notes.append("Three input projections, one output projection and causal depthwise convolution; elementwise gates excluded.")
    elif kind=="ffn":
        weight_params=cost["projections"]*d*cost["width"]
    elif kind=="moe":
        latent_dim=cost.get("latent_dim")
        expert=cost["projections"]*(latent_dim or d)*cost["width"]
        latent=2*d*latent_dim if latent_dim else 0
        shared=cost["projections"]*d*cost["shared_width"]
        router=d*cost["experts"]*cost.get("router_count",1)+(d if cost.get("shared_gate") else 0)
        weight_params=expert*cost["experts"]+shared+router+latent
        active_params=expert*cost["topk"]+shared+router+latent
        if cost.get("layer_groups"):
            groups=cost["layer_groups"]
            if sum(group["layers"] for group in groups)!=layers or parameter_layers!=layers:
                raise SpecError("Heterogeneous MoE groups must account for every independent layer")
            weight_extra=extra_params=0
            for group in groups:
                n,k,w=(group[key] for key in ("experts","topk","width"))
                routed=cost["projections"]*(latent_dim or d)*w
                base=shared+d*n*cost.get("router_count",1)+(d if cost.get("shared_gate") else 0)+latent
                weight_extra+=group["layers"]*(routed*n+base-weight_params)
                extra_params+=group["layers"]*(routed*k+base-active_params)
            notes.append("Exact per-layer expert counts and widths are summed across heterogeneous groups.")
        notes.append("Per-token active expert and router linear arithmetic; dispatch, activation and communication excluded.")
        if latent_dim:
            notes.append("Shared down/up latent projections counted once per token around routed experts.")
    elif kind=="mla":
        h,qr,kr=cost["heads"],cost["qrank"],cost["kvrank"]
        qdim=cost["nope"]+cost["rope"]
        vd=cost["value_dim"]
        q=d*qr+qr*h*qdim if qr else d*h*qdim
        def weights(nope,rope,produce):
            return q+(d*(kr+rope) if produce else 0)+kr*h*(nope+vd)+d*h*vd+(qr if cost.get("gate_from_qrank") else d)*cost.get("gate_width",0)
        weight_params=weights(cost["nope"],cost["rope"],True)
        groups=cost.get("layer_groups",[{"layers":layers}])
        if sum(group["layers"] for group in groups)!=layers:
            raise SpecError("MLA layer groups must account for all layers")
        for group in groups:
            group_weights=weights(group.get("nope",cost["nope"]),group.get("rope",cost["rope"]),group.get("kv_down_projection",True))
            extra_params+=group["layers"]*(group_weights-weight_params)
        pairs=grouped_attention_pairs(tokens,past,cost["group_size"],cost["topk_groups"])[1] if cost.get("group_size") else causal_pairs(tokens,past,cost.get("topk"))
        if cost.get("absorbed"):
            core=2*batch*layers*h*(2*kr+cost["rope"])*pairs
            notes.append("Absorbed sparse MLA: latent K/Q width kvrank+rope and latent V width kvrank; K up is absorbed into Q and V up follows attention.")
        else:
            core=2*batch*layers*h*(qdim+vd)*pairs
            notes.append("Expanded-K/V logical reference; latent-cache kernel and history expansion costs depend on implementation.")
        if any(not group.get("kv_down_projection",True) for group in groups):
            notes.append("Latent K/V reuse removes only the down-projection; each layer retains its own expansion and output projection.")
        if cost.get("topk"):
            notes.append("Selected-token sparse attention arithmetic; dense fallback and index selection can perform extra work.")
    elif kind=="per_layer_embedding":
        weight_params=3*d*cost["width"]
        notes.append("One packed embedding projection plus per-layer gate and restore projections; token table lookup and norms excluded.")
    elif kind=="block_indexer":
        h,dim=cost["index_heads"],cost["index_head_dim"]
        weight_params=d*(h+1)*dim
        core=2*batch*layers*h*dim*causal_pairs(tokens,past)
        notes.append("Logical all-key index dot products; block-max pooling, masks and Top-K selection excluded.")
    elif kind=="dsa_indexer":
        h,dim,qr=cost["index_heads"],cost["index_head_dim"],cost["qrank"]
        weight_params=qr*h*dim+d*dim+d*h
        pairs=causal_pairs(tokens,past)
        if cost.get("exclude_window"):
            pairs-=causal_pairs(tokens,past,cost["exclude_window"])
            notes.append("Index scores exclude the trailing causal window; the window is appended separately.")
        core=2*batch*layers*h*(dim+1)*pairs
        notes.append("Logical causal index scores and head-weighted reduction; selection, masking and gather excluded.")
    elif kind=="mamba":
        h,p,g,n=cost["heads"],cost["head_dim"],cost["groups"],cost["state_size"]
        inner=h*p
        channels=inner+2*g*n
        weight_params=d*(inner+channels+h)+d*inner
        conv=2*batch*tokens*layers*channels*cost["kernel"]
        core=None
        notes.append("Linear and convolution estimates only; selective scan core arithmetic is implementation-dependent.")
    else:
        return {"known":False,"reason":f"No arithmetic model for {kind}"}
    if active_params is None:
        active_params=weight_params
    projection=2*batch*tokens*(layers*active_params+extra_params)
    vha_params=0
    if cost.get("vha_rank"):
        h=cost["heads"]; width=cost.get("value_dim",cost.get("head_dim"))
        vha_params=2*h*cost["vha_rank"]
        core+=2*batch*tokens*layers*h*h*width
        notes.append("VHA uses a pre-folded dense head-mixing matrix at TP=1; learned low-rank U/V parameters counted separately. TP>1 uses low-rank projections plus all-reduce.")
    total=projection+conv+(core or 0)
    return {"known":True,"kind":kind,"layers":layers,
            "execution_variant":cost.get('decode_mode' if phase=='decode' else 'sequence_mode'),
            "linear_weight_parameters":parameter_layers*(weight_params+vha_params)+(extra_params if weight_extra is None else weight_extra),
            **({"parameter_layers":parameter_layers} if parameter_layers!=layers else {}),
            "active_linear_weights_per_token":layers*(active_params+vha_params)+extra_params,
            "linear_flops":projection,"conv_flops":conv,"core_flops":core,
            "known_forward_flops":total,"complete_forward":False,
            "estimate_scope":"Forward arithmetic, two FLOPs per multiply-accumulate",
            "notes":notes}


def resolved_shape(state,batch,length):
    cap=state["capacity"]
    visible=min(length,state["window"]) if cap=="window" else length
    def groups():
        size=state["group_size"]
        return (visible+size-1)//size if state.get("group_rounding")=="ceil" else visible//size
    return [batch if dim=="B" else visible if dim=="S" else groups() if dim=="G" else dim for dim in state["shape"]]


def state_storage(module,phase,batch,tokens,past,activation_bytes):
    records=[]
    for state in module.get("states",[]):
        layers=state.get("layer_count",module.get("cost",{}).get("layers"))
        if type(layers) is not int or layers<=0:
            raise SpecError("A state needs its exact number of participating layers")
        bytes_per_element={"fp32_reference":4,"int64":8}.get(state.get("dtype"),activation_bytes)
        before_shape=resolved_shape(state,batch,past)
        after_shape=resolved_shape(state,batch,past+tokens)
        if not all(type(dim) is int and dim>=0 for dim in before_shape+after_shape):
            raise SpecError("State shapes must resolve to integer B/S dimensions")
        mode=state.get("access",{"train":"off","prefill":"write","decode":"read_update"})[phase]
        persistent=mode not in {"off","unknown"}
        before=math.prod(before_shape)*state.get("count",1)*layers*bytes_per_element if persistent and past else 0
        after=math.prod(after_shape)*state.get("count",1)*layers*bytes_per_element if persistent else 0
        if mode=="read":
            after,after_shape=before,before_shape
        if mode=="unknown":
            before=after=None
        records.append({
            "id":state["id"],"label":state.get("label",state["id"].replace("_"," ")),"node":state["node"],"kind":state["kind"],"layers":layers,
            "capacity":state["capacity"],"window":state.get("window"),"mode":mode,
            "tensor_count":state.get("count",1),"dtype":state.get("dtype","activation"),
            "bytes_per_element":bytes_per_element,
            "shape_before":before_shape if before else None,"shape_after":after_shape if after else None,
            "bytes_before":before,"bytes_after":after,
            "logical_upper_bound":bool(state.get("logical")),"evidence":state.get("evidence",[]),
        })
    return records


def module_state_coverage(module, states):
    """Whether the specification declares the persistent-state contract."""
    if "states_complete" in module and type(module["states_complete"]) is not bool:
        raise SpecError("states_complete must be a boolean")
    if module.get("states_complete") is False:
        return {"status":"partial" if states else "unknown",
                "reason":module.get("state_coverage_note","Additional persistent buffers not modeled")}
    if "states" not in module:
        if module.get("cost",{}).get("kind") in {"ffn","moe"}:
            return {"status":"stateless","reason":"Feed-forward template has no sequence cache"}
        return {"status":"unknown","reason":"No persistent-state declaration"}
    if any(state["mode"]=="unknown" for state in states):
        return {"status":"partial","reason":"Some declared state access is unknown"}
    if not states:
        return {"status":"stateless","reason":module.get("state_coverage_note","Explicit empty state declaration")}
    return {"status":"declared","reason":module.get("state_coverage_note","State bytes estimated from declared buffers")}


def tensor_coverage(graph):
    edges=graph["edges"]
    missing=[edge["id"] for edge in edges if not edge.get("tensors")]
    return {"total_edges":len(edges),"annotated_edges":len(edges)-len(missing),
            "missing_edges":missing}


def phase_report(spec,phase,prompt_tokens=4096,batch=1,activation_bytes=2):
    if phase not in PHASES or min(prompt_tokens,batch,activation_bytes)<=0:
        raise SpecError("Invalid execution stage or dimensions")
    tokens,past=(1,prompt_tokens) if phase=="decode" else (prompt_tokens,0)
    if spec["main"].get("context") and past+tokens>spec["main"]["context"]:
        raise SpecError("Requested scenario exceeds configured context")
    result={"phase":phase,"batch":batch,"tokens":tokens,"past_tokens":past,
            "activation_bytes":activation_bytes,"execution":execution_schedule(spec["main"]),
            "modules":[],"scope":"Logical forward cost and declared persistent buffer estimates; actual allocation, activation, backward, communication and latency are excluded."}
    for module in spec["modules"]:
        cost=module_compute(module,batch,tokens,past,phase)
        states=state_storage(module,phase,batch,tokens,past,activation_bytes)
        state_coverage=module_state_coverage(module,states)
        graph=module_graph(module,3)
        links=[]
        for state in states:
            if state["mode"] in {"read","read_update"}:
                links.append({"from":"state:"+state["id"],"to":state["node"],"kind":"state_read",
                              "shape":state["shape_before"],"layers":state["layers"]})
            if state["mode"] in {"write","read_update"}:
                links.append({"from":state["node"],"to":"state:"+state["id"],"kind":"state_write",
                              "shape":state["shape_after"],"layers":state["layers"]})
        variants=module.get("cost",{}).get("layer_groups",[{"layers":module.get("cost",{}).get("layers")}])
        contracts=[]
        for variant in variants:
            context_length=past+tokens
            if phase=="decode" and variant.get("window"):
                context_length=min(context_length,variant["window"])
            if phase=="decode" and variant.get("chunk_size"):
                context_length=(context_length-1)%variant["chunk_size"]+1
            values={"B":batch,"T":tokens,"S":context_length}
            for symbol,key in (("E","experts"),("W","width")):
                if key in variant:
                    values[symbol]=variant[key]
            cost_decl=module.get('cost',{})
            if cost_decl.get('kind') in {'shared_mqa','kv_compressor','v41_indexer'} or (cost_decl.get('kind')=='structural' and 'ratio' in variant):
                ratio=variant.get('ratio',0)
                values['window']=min(context_length,cost_decl.get('window',context_length))
                if ratio:
                    values['G']=context_length//ratio
                    values['CR']=variant.get('coff',1)*ratio
                    if 'head_dim' in cost_decl:
                        values['CD']=variant.get('coff',1)*cost_decl['head_dim']
                values['N']=values['window']+(min(values['G'],cost_decl.get('index_topk',values['G'])) if ratio and variant.get('indexed',ratio==4) else values.get('G',0))
                if cost_decl.get('kind') in {'v41_indexer','structural'}:
                    values['N']=min(values['G'],cost_decl['topk'])
                elif cost_decl.get('kind')=='shared_mqa' and variant.get('indexed'):
                    values['N']=min(values['G'],cost_decl['index_topk'])
            if cost_decl.get('kind')=='v4_indexer':
                values['N']=min(context_length//cost_decl['group_size'],cost_decl['topk'])
            if module.get('cost',{}).get('group_size'):
                size=module['cost']['group_size']
                values['G']=(context_length+size-1)//size if module['cost'].get('group_rounding')=='ceil' else context_length//size
            if module.get('cost',{}).get('block_size'):
                block_size=module['cost']['block_size']
                values['NB']=(context_length+block_size-1)//block_size
            def enabled(item):
                return all(variant.get(key)==value for key,value in item.get('when',{}).items())
            edge_contracts=[]
            for edge in graph['edges']:
                if not enabled(edge):
                    continue
                tensors=[{**t,"shape":[values.get(d,d) for d in t["shape"]]}
                         for t in edge.get("tensors",[]) if enabled(t)]
                if tensors:
                    edge_contracts.append({"canonical_edge":edge["id"],"tensors":tensors})
            contracts.append({"layer_group":variant,"shape_scope":"Logical tensor contracts; backend allocation may differ",
                              "edges":edge_contracts})
        result["modules"].append({"id":module["id"],"title":module["title"],"compute":cost,
                                  "states":states,"state_coverage":state_coverage,"state_edges":links,
                                  "tensor_contracts":contracts,"tensor_coverage":tensor_coverage(graph)})
    result["known_module_flops"]=sum(m["compute"].get("known_forward_flops",0) for m in result["modules"])
    main=spec["main"]
    head_tokens=1 if main.get('logits_policy')=='last_token' else tokens
    result["lm_head_flops"]=2*batch*head_tokens*main["hidden"]*main.get("logits_vocab",main["vocab"]) if main.get("hidden") and main.get("vocab") else None
    result["logits_policy"]="Pinned inference reference computes final token only; training loss path unspecified" if main.get('logits_policy')=='last_token' else "All current tokens; serving may compute only selected logits"
    result["known_forward_flops"]=result["known_module_flops"]+(result["lm_head_flops"] or 0)
    unknown_states=[{"module":m["id"],"reason":m["state_coverage"]["reason"]}
                    for m in result["modules"] if m["state_coverage"]["status"] in {"unknown","partial"}]
    result["unresolved_state_access"]=[{"module":m["id"],"state":s["id"]}
                                      for m in result["modules"] for s in m["states"] if s["mode"]=="unknown"]
    for when in ("before","after"):
        known=sum(s[f"bytes_{when}"] or 0 for m in result["modules"] for s in m["states"])
        result[f"known_persistent_state_bytes_{when}"]=known
        result[f"persistent_state_bytes_{when}"]=None if unknown_states else known
    state_modules=[m["id"] for m in result["modules"] if m["state_coverage"]["status"] in {"stateless","declared"}]
    known_costs=[m["id"] for m in result["modules"] if m["compute"].get("known")]
    unknown_costs=[{"module":m["id"],"reason":m["compute"].get("reason","Unknown arithmetic")}
                   for m in result["modules"] if not m["compute"].get("known")]
    result["coverage"]={
        "persistent_state":{
            "status":"partial" if unknown_states and (state_modules or any(m["state_coverage"]["status"]=="partial" for m in result["modules"])) else "unknown" if unknown_states else "declared",
            "declared_modules":state_modules,"unknown_modules":unknown_states},
        "forward_cost":{
            "status":"partial" if known_costs or result["lm_head_flops"] is not None else "unknown",
            "modeled_modules":known_costs,"unknown_modules":unknown_costs,
            "complete_forward":False},
        "tensors":{
            "main":tensor_coverage(main_graph(main)),
            "modules":{m["id"]:m["tensor_coverage"] for m in result["modules"]}},
    }
    if phase=="train":
        result["training"]=deepcopy(spec["main"].get("training"))
        # Reverse dependencies denote possible adjoints, not measured saved activations.
        scopes=[("main",main_graph(spec["main"]))]+[(m["id"],module_graph(m,3)) for m in spec["modules"]]
        adjoints=[]
        for scope,graph in scopes:
            for edge in graph["edges"]:
                tensors=edge.get("tensors",[])
                continuous=[t for t in tensors if t.get('dtype') not in {'int64','int32','bool'} and t["name"] not in {"token_ids","indices","expert indices"}]
                if edge["kind"] in {"data","residual"} and (not tensors or continuous):
                    adjoints.append({"scope":scope,"from":edge["to"],"to":edge["from"],
                        "canonical_edge":edge["id"],"tensors":continuous,"status":"potential_adjoint"})
        result["backward_dependencies"]=adjoints
    return result


def pretty_bytes(amount):
    for factor,unit in ((1024**3,"GiB"),(1024**2,"MiB"),(1024,"KiB")):
        if amount>=factor:
            return f"{amount/factor:,.2f} {unit}"
    return f"{amount:,} B"


def state_bytes_label(known, incomplete):
    if not incomplete:
        return pretty_bytes(known)
    return pretty_bytes(known)+" modeled + unknown" if known else "Unknown"


def structure_signature(module):
    graph=module_graph(module,3)
    return {
        "nodes":sorted(n["id"] for n in graph["nodes"]),
        "edges":sorted((e["from"],e["to"],e["kind"]) for e in graph["edges"]),
        "states":sorted((s["kind"],s["capacity"]) for s in module.get("states",[])),
        "mechanism":module.get("cost",{}).get("kind"),
    }


def compare_models(spec,reference):
    old={m["id"]:m for m in reference["modules"]}
    current={m["id"]:m for m in spec["modules"]}
    changes={}
    for id,module in current.items():
        if id not in old:
            changes[id]="added"
        else:
            changes[id]="changed" if structure_signature(module)!=structure_signature(old[id]) else "same_topology"
            if changes[id]=="same_topology":
                a={k:v for k,v in module.get("cost",{}).items() if k!="evidence"}
                b={k:v for k,v in old[id].get("cost",{}).items() if k!="evidence"}
                if a!=b:
                    changes[id]="resized"
    return {"reference":reference["title"],"method":"Canonical node/edge and state topology comparison",
            "modules":changes,"removed":[id for id in old if id not in current],
            "current_execution":execution_schedule(spec["main"]),
            "reference_execution":execution_schedule(reference["main"])}


def overview_cost(module,level):
    """Count visible graph elements and text, including the compact details."""
    from llm_architecture_diagrams.rendering.figure import compact_detail
    view=module_graph(module,level)
    detail=compact_detail(module,level)
    detail_graph=detail.get("graph",{})
    graph_nodes=view["nodes"]+detail_graph.get("nodes",[])
    nodes=len(graph_nodes)+len(detail.get("flow",[]))
    texts=[module.get("title",""),module.get("count","")]
    texts.extend(n.get(key,"") for n in graph_nodes for key in ("label","sub"))
    texts.extend(e.get("label","") for e in view.get("edges",[])+detail_graph.get("edges",[]))
    texts.extend(detail.get("flow",[]))
    if detail.get("group_selection"):
        selection=detail["group_selection"]
        nodes+=3*(selection["tokens_per_group"]+1)
        size=selection["tokens_per_group"]
        topk=selection["max_selected_groups"]
        caption=f"Top {topk:,} groups → ≤{topk*size:,} token KV"
        if selection.get("include_tail"):
            caption+=f" + 0–{size-1} tail"
        texts.extend(["Grouped index keys (illustration)","green = selected","Index key","Token keys",caption])
    texts.extend([detail.get("title","")])
    for row in detail.get("equations",[]):
        texts.extend([row["label"],row["formula"]])
    for row in detail.get("facts",detail.get("metrics",[])):
        texts.extend([row["label"],row["value"]])
    texts.extend(line if isinstance(line,str) else line["text"] for line in detail.get("lines",[]))
    return nodes,sum(len(str(value)) for value in texts if value is not None)


def choose_overview(spec,module_budget=None,node_budget=None,text_budget=None,reference=None):
    """Preserve required source-backed mechanisms, then spend the remaining budget."""
    priorities=spec["analysis"]["module_selection"]
    required=[m for m in spec["modules"] if priorities[m["id"]].get("required",False)]
    minimum=[overview_cost(m,2) for m in required]
    minimum_nodes=sum(n for n,_ in minimum)
    minimum_text=sum(t for _,t in minimum)
    module_budget=max(2,len(required)) if module_budget is None else module_budget
    node_budget=max(30,minimum_nodes) if node_budget is None else node_budget
    text_budget=max(950,minimum_text) if text_budget is None else text_budget
    if not 0<=module_budget<=4 or min(node_budget,text_budget)<0:
        raise SpecError("Invalid information budget")
    if len(required)>module_budget or minimum_nodes>node_budget or minimum_text>text_budget:
        ids=", ".join(m["id"] for m in required)
        raise SpecError(f"Required overview modules ({ids}) need at least {len(required)} modules, "
                        f"{minimum_nodes} nodes, {minimum_text} label characters. Increase the budget or use a faithful abstraction.")
    context=spec["main"].get("context") or 4097
    prompt=max(1,min(4096,context-1))
    report=phase_report(spec,"decode" if context>1 else "prefill",prompt)
    lookup={m["id"]:m for m in report["modules"]}
    comparison=compare_models(spec,reference) if reference else None
    changes=comparison["modules"] if comparison else {}
    total_flops=max(1,report["known_module_flops"])
    total_bytes=max(1,report["known_persistent_state_bytes_after"])
    for module in spec["modules"]:
        id=module["id"]
        cost=lookup[id]
        share=cost["compute"].get("known_forward_flops",0)/total_flops
        state_share=sum(s["bytes_after"] or 0 for s in cost["states"])/total_bytes
        change=changes.get(id)
        priorities[id].update(known_compute_share=round(share,4),state_share=round(state_share,4),
                              structure_change=change,
                              priority=round(priorities[id]["score"]+.5*int(change in {"added","changed"})+.5*max(share,state_share),4))
    ranked=sorted(spec["modules"],key=lambda m:(not priorities[m["id"]].get("required",False),
                                                -priorities[m["id"]]["priority"],m["id"]))
    selected=used_nodes=used_text=0
    for module in ranked:
        id=module["id"]
        mandatory=priorities[id].get("required",False)
        chosen=None
        if (mandatory or priorities[id]["score"]>=3) and selected<module_budget:
            for level in ((2,) if mandatory else (2,1)):
                nodes,chars=overview_cost(module,level)
                if used_nodes+nodes<=node_budget and used_text+chars<=text_budget:
                    chosen=level
                    used_nodes+=nodes
                    used_text+=chars
                    selected+=1
                    break
        module["overview"]=chosen is not None
        if chosen:
            module["overview_level"]=chosen
        else:
            module.pop("overview_level",None)
        priorities[id].update(selected=chosen is not None,overview_level=chosen)
    spec["analysis"]["information_budget"]={
        "max_modules":module_budget,"max_nodes":node_budget,"max_module_label_chars":text_budget,
        "selected_modules":selected,"used_nodes":used_nodes,"used_module_label_chars":used_text,
        "required_modules":[m["id"] for m in required],
        "cost_scenario":{"phase":report["phase"],"prompt_tokens":prompt,"batch":1,"activation_bytes":2},
    }
    if comparison:
        spec["analysis"]["comparison"]=comparison
    return spec


def decode_labels(graph):
    for node in graph["nodes"]:
        for field in ("label","sub"):
            if isinstance(node.get(field),str):
                node[field]=node[field].replace("[B, T","[B, 1").replace("[B,T","[B,1")


def phase_spec(spec,report):
    """Project the canonical graph and state interfaces into a readable phase figure."""
    result=deepcopy(spec)
    phase=report["phase"]
    phase_label={"train":"Training","prefill":"Prefill","decode":"Decode"}[phase]
    result["parameter_summary"]=f"{phase_label} · B={report['batch']} · T={report['tokens']:,}"
    if phase=="decode":
        result["parameter_summary"]+=f" · past={report['past_tokens']:,}"
    main=result["main"]
    main["execution"]=execution_schedule(spec["main"])
    main["token_symbol"]="1" if phase=="decode" else "T"
    if main["kind"]=="graph" and phase=="decode":
        decode_labels(main["graph"])
    if phase=="train" and main.get("training"):
        graph=main_graph(main)
        top_output=graph["outputs"][0]
        last=next(n for n in graph["nodes"] if n["id"]==top_output)
        last.update(lane=.33,width=.52)
        rank=max(n["rank"] for n in graph["nodes"])
        graph["nodes"].extend([
            {"id":"__labels","label":"Labels [B, T]","rank":rank,"lane":.83,"width":.26,"shape":"text"},
            {"id":"__loss","label":main["training"]["loss"],"sub":"Shifted next-token targets","rank":rank+1,"lane":.5,"width":.68,"role":"key"},
            {"id":"__backward","label":"Backward → trainable parameters","rank":rank+2,"lane":.5,"width":.9,"shape":"text"},
        ])
        graph["edges"].extend([
            {"from":top_output,"to":"__loss","to_frac":.25},
            {"from":"__labels","to":"__loss","to_frac":.75},
            {"from":"__loss","to":"__backward"},
        ])
        graph["inputs"].append("__labels")
        graph["outputs"]=["__backward"]
        main.update(kind="graph",graph=graph)
    lookup={m["id"]:m for m in report["modules"]}
    visible=sum(m.get("expand",True) and m.get("overview",True) for m in result["modules"])
    for module in result["modules"]:
        info=lookup[module["id"]]
        if phase=="decode":
            decode_labels(module["graph"])
        if not info["states"]:
            continue
        for state in info["states"]:
            node=next(n for n in module["graph"]["nodes"] if n["id"]==state["node"])
            if state["kind"]=="kv":
                cache_label={"off":"Current K/V · cache off","write":"K/V cache · write",
                    "read_update":"K/V cache · read/update","read":"K/V cache · read","unknown":"K/V cache · access unknown"}[state["mode"]]
                components=node["label"].rsplit("; ",1)
                node["label"]=(components[0]+"; "+cache_label
                               if len(components)==2 and "cache" in components[-1].lower() else cache_label)
            elif state["kind"]=="recurrent":
                node["label"]=("Recurrent Delta Rule" if phase=="decode" else "Chunked Delta Rule") if module.get("cost",{}).get("kind")=="gdn" else node["label"]
            for group in module.get("abstraction",{}).get("groups",[]):
                if state["node"] in group["members"] and state["kind"]=="kv":
                    group["label"]=group["label"].split(" · cache")[0]
                    group["sub"]=group.get("sub","").replace(" · KV cache","")
                    group["sub"]+=" · "+{"off":"cache off","write":"cache write","read_update":"cache read/update",
                        "read":"cache read","unknown":"cache access unknown"}[state["mode"]]
        # Full dataflow for one key module, compact paths for hybrid models.
        if visible==1:
            module["overview_level"]=3
        facts=[]
        for state in info["states"]:
            operation={"off":"off","write":"write","read_update":"read/update","read":"read","unknown":"unknown"}[state["mode"]]
            shape=state["shape_after"]
            value="Unknown" if state["mode"]=="unknown" else "No persistent buffer" if shape is None else " × ".join(f"{x:,}" for x in shape)
            state_label={"kv":"KV cache","local_kv":"Local KV","global_kv":"Global KV",
                         "conv":"Conv state","recurrent":"Recurrent state","ple_conv":"PLE convolution history",
                         "ngram_ctx":"N-gram context IDs","ssm":"SSM recurrent state"}.get(state["id"],state["id"])
            banks=f" · {state['tensor_count']} tensors" if state["tensor_count"]>1 else ""
            facts.append({"label":state_label+" · "+operation+banks,"value":value})
        module_total=sum(s["bytes_after"] or 0 for s in info["states"])
        incomplete=info["state_coverage"]["status"] in {"unknown","partial"}
        facts.append({"label":"Persistent state · all module layers",
                      "value":state_bytes_label(module_total, incomplete)})
        module["figure_detail"]={"facts":facts}
    known_state=state_bytes_label(report["known_persistent_state_bytes_after"],
                                  report["persistent_state_bytes_after"] is None)
    result["footnote"]=(f"Training · persistent state: {known_state} · gradients follow differentiable operations"
                        if phase=="train" else
                        f"Logical persistent state: {known_state} · Excludes allocator and kernel overhead")
    validate_spec(result)
    return result


def publish_execution(spec,output,prompt_tokens=4096,batch=1,activation_bytes=2,png=True,
                      review_command=None,require_vision=False):
    if (review_command or require_vision) and not png:
        raise SpecError("Visual review requires PNG output")
    output.mkdir(parents=True,exist_ok=True)
    reports={}
    for phase in PHASES:
        report=phase_report(spec,phase,prompt_tokens,batch,activation_bytes)
        reports[phase]=report
        stage=phase_spec(spec,report)
        path=output/(phase+".svg")
        if png:
            from llm_architecture_diagrams.rendering.review import review_overview
            review=review_overview(stage,output/"reviews"/phase,path,command=review_command,
                                   require_vision=require_vision)
            report["visual_review"]={"selected":review["selected"],"metrics":review["selected_metrics"],
                                     "mode":review["mode"],"quality_status":review["quality_status"]}
        else:
            path.write_text(render(stage,"overview"),encoding="utf-8")
    (output/"execution.json").write_text(json.dumps(reports,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return reports


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--prompt-tokens",type=int,default=4096)
    parser.add_argument("--batch",type=int,default=1)
    parser.add_argument("--activation-bytes",type=int,default=2)
    parser.add_argument("--no-png",action="store_true")
    parser.add_argument("--review-command",help="Optional visual reviewer command as JSON argv")
    parser.add_argument("--require-vision",action="store_true")
    args=parser.parse_args()
    try:
        spec=json.loads(args.spec.read_text())
        validate_spec(spec)
        from llm_architecture_diagrams.rendering.review import parse_command
        command=parse_command(args.review_command) if args.review_command else None
        publish_execution(spec,args.output,args.prompt_tokens,args.batch,args.activation_bytes,not args.no_png,
                          command,args.require_vision)
        print(args.output)
    except (SpecError,ValueError,KeyError,OSError,ImportError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
