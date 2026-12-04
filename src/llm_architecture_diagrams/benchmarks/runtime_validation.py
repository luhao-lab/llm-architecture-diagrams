"""CPU verification against miniature Transformers models and operator references.

Requires an installed PyTorch and Transformers. All weights are randomly
initialized locally; no checkpoint, GPU, or network access is needed.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import json
from pathlib import Path

from llm_architecture_diagrams.execution.cost import phase_report
from llm_architecture_diagrams.core.semantic_graph import architecture_ir
from llm_architecture_diagrams.analysis.source import collect, compile_analysis


from llm_architecture_diagrams.paths import ROOT, config_path, model_directory, source_snapshot


def fixture(family):
    import torch
    if family=="qwen":
        from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM
        name,source="qwen3_8_max","modeling_qwen3_5_moe.py"
        changes=dict(vocab_size=64,hidden_size=32,num_hidden_layers=4,num_attention_heads=16,
                     num_key_value_heads=1,head_dim=8,linear_key_head_dim=8,linear_value_head_dim=8,
                     linear_num_key_heads=1,linear_num_value_heads=8,linear_conv_kernel_dim=4,
                     moe_intermediate_size=16,shared_expert_intermediate_size=16,num_experts=4,
                     num_experts_per_tok=2,layer_types=["linear_attention"]*3+["full_attention"],
                     max_position_embeddings=32,partial_rotary_factor=.25,tie_word_embeddings=False)
        options={k:v for k,v in changes.items() if k!="partial_rotary_factor"}
        options["rope_parameters"]={"rope_type":"default","rope_theta":10000.0,"partial_rotary_factor":.25}
        config=Qwen3_5MoeTextConfig(**options)
        model_type=Qwen3_5MoeForCausalLM
    elif family=="gemma":
        from transformers.models.gemma2.configuration_gemma2 import Gemma2Config
        from transformers.models.gemma2.modeling_gemma2 import Gemma2ForCausalLM
        name,source="gemma2_9b_it","modeling_gemma2.py"
        changes=dict(vocab_size=64,hidden_size=24,intermediate_size=96,num_hidden_layers=2,
                     num_attention_heads=4,num_key_value_heads=2,head_dim=8,query_pre_attn_scalar=8,
                     sliding_window=4,sliding_window_size=4,max_position_embeddings=32,
                     layer_types=["sliding_attention","full_attention"],tie_word_embeddings=True)
        config=Gemma2Config(**changes)
        model_type=Gemma2ForCausalLM
    else:
        raise ValueError(f"Unknown fixture family {family}")
    synthetic=json.loads(config_path(name).read_text())
    synthetic.update(changes)
    if "_diagram" in synthetic:
        synthetic["_diagram"]["parameters"]="Miniature random-weight CPU fixture"
    plan=json.loads((model_directory(name)/"analysis.json").read_text())
    source_path=source_snapshot(source)
    bundle=collect(synthetic,[str(source_path)],config_url="synthetic CPU fixture")
    spec=compile_analysis(bundle,plan)
    config._attn_implementation="eager"
    model=model_type(config).cpu()
    return model,spec,changes,source_path


def shape_of(value):
    import torch
    if isinstance(value,torch.Tensor):
        return list(value.shape)
    if isinstance(value,(tuple,list)) and value:
        return shape_of(value[0])
    raise AssertionError(f"Unexpected module output type {type(value).__name__}")


def bind_shape(shape,batch,tokens):
    return [batch if d=="B" else tokens if d=="T" else d for d in shape]


def runtime_paths(model,spec,family):
    hidden,vocab=spec["main"]["hidden"],spec["main"]["vocab"]
    paths={"model.embed_tokens":(["B","T",hidden],"main:embedding"),
           "model.norm":(["B","T",hidden],"main:final_norm"),
           "lm_head":(["B","T",vocab],"main:logits")}
    modules={m["id"]:m for m in spec["modules"]}
    for i,layer in enumerate(model.model.layers):
        prefix=f"model.layers.{i}"
        paths[prefix]=(["B","T",hidden],"main:decoder_layer")
        norms=["input_layernorm","post_attention_layernorm"]
        if family=="gemma":
            norms+=["pre_feedforward_layernorm","post_feedforward_layernorm"]
        for norm in norms:
            paths[prefix+"."+norm]=(["B","T",hidden],"main:"+norm)
        active=["gqa" if family=="gemma" or hasattr(layer,"self_attn") else "gdn",
                "geglu" if family=="gemma" else "moe"]
        for id in active:
            module=modules[id]
            relative=module.get("runtime_path","mlp")
            root=prefix+"."+relative
            paths[root]=(["B","T",hidden],id+":output")
            for node in module["graph"]["nodes"]:
                for contract in node.get("runtime",[]):
                    path=root+"."+contract["path"]
                    paths[path]=(contract["output"],id+":"+node["id"])
    return paths


def forward_checked(model,paths,ids,**kwargs):
    expected={}
    observations=[]
    handles=[]
    named=dict(model.named_modules())
    batch,tokens=ids.shape
    for path,(shape,canonical) in paths.items():
        if path not in named:
            raise AssertionError(f"Runtime mapping not present in installed model: {path}")
        expected[path]=bind_shape(shape,batch,tokens)
        def capture(module,args,output,path=path,canonical=canonical):
            actual=shape_of(output)
            if expected[path]!=actual:
                raise AssertionError(f"{path}: expected {expected[path]}, observed {actual}")
            observations.append({"path":path,"canonical_node":canonical,"shape":actual})
        handles.append(named[path].register_forward_hook(capture))
    try:
        output=model(ids,**kwargs)
    finally:
        for handle in handles:
            handle.remove()
    if len(observations)!=len(paths) or {o["path"] for o in observations}!=set(paths):
        raise AssertionError("Expected execution count or module path differs from canonical fixture")
    return output,observations


def cache_shapes(model,cache,family):
    records=[]
    def record(id,layer,values):
        for index,value in enumerate(values):
            if value is None:
                raise AssertionError(f"Missing runtime buffer {id} at layer {layer}")
            records.append({"state":id,"layer":layer,"bank":index,"shape":list(value.shape),"dtype":str(value.dtype)})
    if family=="qwen":
        for i,layer in enumerate(model.model.layers):
            if hasattr(layer,"linear_attn"):
                record("conv",i,[cache.conv_states[i]])
                record("recurrent",i,[cache.recurrent_states[i]])
            else:
                record("kv",i,[cache.key_cache[i],cache.value_cache[i]])
    else:
        for i,layer in enumerate(cache.layers):
            id="local_kv" if model.config.layer_types[i]=="sliding_attention" else "global_kv"
            record(id,i,[layer.keys,layer.values])
    return records


def verify_cache(records,report):
    states={s["id"]:s for m in report["modules"] for s in m["states"]}
    for id,state in states.items():
        observed=[record for record in records if record["state"]==id]
        if len(observed)!=state["tensor_count"]*state["layers"]:
            raise AssertionError(f"State bank count differs for {id}")
        for record in observed:
            actual,expected=record["shape"],state["shape_after"]
            if state["capacity"]=="window":
                # Physical dynamic-cache retention can be W-1. The diagram's
                # logical window is W including the current token.
                if len(actual)!=len(expected) or actual[:2]!=expected[:2] or actual[3:]!=expected[3:] or actual[2]>expected[2]:
                    raise AssertionError(f"Sliding cache exceeds logical window: {actual}, {expected}")
            elif actual!=expected:
                raise AssertionError(f"State {id}: expected {expected}, observed {actual}")


def verify_model(family):
    import torch
    import transformers

    torch.manual_seed(20261204)
    model,spec,config,source_path=fixture(family)
    paths=runtime_paths(model,spec,family)
    batch=2
    tokens=7
    ids=torch.randint(3,config["vocab_size"],(batch,tokens))
    model.train()
    trained,train_shapes=forward_checked(model,paths,ids,use_cache=False,labels=ids)
    if trained.past_key_values is not None or not torch.isfinite(trained.loss):
        raise AssertionError("Training must return finite loss without persistent state")
    trained.loss.backward()
    gradients=[]
    seen=set()
    for i,layer in enumerate(model.model.layers):
        weights=list(layer.parameters())
        if any(id(p) in seen for p in weights):
            raise AssertionError("Independent decoder fixture unexpectedly shares weights")
        seen.update(id(p) for p in weights)
        grads=[p.grad for p in weights if p.grad is not None]
        if not grads or not all(torch.isfinite(g).all() for g in grads) or not any(g.abs().sum()>0 for g in grads):
            raise AssertionError(f"Layer {i} has invalid gradients")
        gradients.append({"layer":i,"parameters_with_gradient":len(grads)})
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.no_grad():
        full=model(ids,use_cache=False).logits
        prefix=ids[:,:5]
        pref,pre_shapes=forward_checked(model,paths,prefix,use_cache=True)
        pre_cache=cache_shapes(model,pref.past_key_values,family)
        verify_cache(pre_cache,phase_report(spec,"prefill",5,batch,4))
        torch.testing.assert_close(pref.logits,full[:,:5],rtol=1e-4,atol=1e-5)
        cache=pref.past_key_values
        decoding=[]
        for position in range(5,tokens):
            decoded,shape_records=forward_checked(model,paths,ids[:,position:position+1],
                                                  use_cache=True,past_key_values=cache)
            cache=decoded.past_key_values
            buffers=cache_shapes(model,cache,family)
            verify_cache(buffers,phase_report(spec,"decode",position,batch,4))
            expected=full[:,position:position+1]
            torch.testing.assert_close(decoded.logits,expected,rtol=1e-4,atol=1e-5)
            decoding.append({"position":position,"max_abs_logit_error":float((decoded.logits-expected).abs().max()),
                             "shapes":shape_records,"cache":buffers})
    installed=Path(inspect.getsourcefile(type(model)))
    raw=installed.read_bytes()
    snapshot=source_path.read_bytes()
    return {
        "family":family,"status":"passed","torch_version":torch.__version__,"transformers_version":transformers.__version__,
        "fixture":config,"batch":batch,"sequence_length":tokens,
        "source_snapshot_sha256":hashlib.sha256(snapshot).hexdigest(),
        "installed_source_sha256":hashlib.sha256(raw).hexdigest(),
        "same_source_bytes":raw==snapshot,
        "scope":"Installed family implementation, synthetic dimensions and random FP32 weights; source snapshot may differ.",
        "ir_sha256":hashlib.sha256(json.dumps(architecture_ir(spec),sort_keys=True).encode()).hexdigest(),
        "training":{"loss":float(trained.loss.detach()),"shapes":train_shapes,"gradients":gradients,
                    "persistent_cache":False},
        "prefill":{"max_abs_logit_error":float((pref.logits-full[:,:5]).abs().max()),
                   "shapes":pre_shapes,"cache":pre_cache},
        "decode":decoding,
        "embedding_head_shared":model.get_input_embeddings().weight is model.get_output_embeddings().weight,
        "independent_layers":len(model.model.layers),
    }


def pinned_functions(filename,expected_hash,names,namespace):
    """Load reviewed function bodies only from an immutable public snapshot."""
    snapshot=source_snapshot(filename)
    contents=snapshot.read_bytes()
    if hashlib.sha256(contents).hexdigest()!=expected_hash:
        raise AssertionError("Pinned source changed; review before executing selected functions")
    functions=[node for node in ast.parse(contents).body if isinstance(node,ast.FunctionDef) and node.name in names]
    if {node.name for node in functions}!=set(names):
        raise AssertionError("Pinned functions missing")
    for function in functions:
        function.decorator_list=[]
    exec(compile(ast.Module(body=functions,type_ignores=[]),str(snapshot),"exec"),namespace)
    return namespace


def verify_delta_rule():
    import torch
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        torch_recurrent_gated_delta_rule,torch_chunk_gated_delta_rule,
    )
    torch.manual_seed(11)
    b,t,kh,h,k,v=2,7,2,6,4,5
    raw_q=torch.randn(b,t,kh,k)
    raw_key=torch.randn(b,t,kh,k)
    q=raw_q.repeat_interleave(h//kh,dim=2)
    key=raw_key.repeat_interleave(h//kh,dim=2)
    value=torch.randn(b,t,h,v)
    g=-torch.rand(b,t,h)
    beta=torch.rand(b,t,h)
    initial=torch.randn(b,h,k,v)
    qn=q*torch.rsqrt((q*q).sum(-1,keepdim=True)+1e-6)/k**.5
    kn=key*torch.rsqrt((key*key).sum(-1,keepdim=True)+1e-6)
    state=initial.clone()
    outputs=[]
    for i in range(t):
        faded=state*g[:,i].exp()[...,None,None]
        correction=value[:,i]-torch.einsum("bhk,bhkv->bhv",kn[:,i],faded)
        state=faded+beta[:,i][...,None,None]*torch.einsum("bhk,bhv->bhkv",kn[:,i],correction)
        outputs.append(torch.einsum("bhk,bhkv->bhv",qn[:,i],state))
    reference=torch.stack(outputs,dim=1)
    r,rs=torch_recurrent_gated_delta_rule(q,key,value,g,beta,initial.clone(),True,True)
    c,cs=torch_chunk_gated_delta_rule(q,key,value,g,beta,chunk_size=4,initial_state=initial.clone(),
                                     output_final_state=True,use_qk_l2norm_in_kernel=True)
    for actual,expected in ((r,reference),(rs,state),(c,reference),(cs,state)):
        torch.testing.assert_close(actual,expected,rtol=1e-4,atol=1e-5)
    # Execute only the three reviewed mathematical functions from the
    # immutable public snapshot, without importing its model/decorators.
    expected_hash="5b94f3aabcb4602c6ce5c96b915b2ac058c74038bcb21d327499b5a00e17a2ae"
    names={"l2norm","torch_chunk_gated_delta_rule","torch_recurrent_gated_delta_rule"}
    namespace=pinned_functions("modeling_qwen3_5_moe.py",expected_hash,names,
                {"torch":torch,"F":torch.nn.functional,"is_torchdynamo_exporting":lambda:False})
    pr,prs=namespace["torch_recurrent_gated_delta_rule"](raw_q,raw_key,value,g,beta,
                                                        initial.clone(),True,True)
    pc,pcs=namespace["torch_chunk_gated_delta_rule"](raw_q,raw_key,value,g,beta,chunk_size=4,
                initial_state=initial.clone(),output_final_state=True,use_qk_l2norm_in_kernel=True)
    for actual,expected in ((pr,reference),(prs,state),(pc,reference),(pcs,state)):
        torch.testing.assert_close(actual,expected,rtol=1e-4,atol=1e-5)
    return {"status":"passed","shape":list(reference.shape),"state_shape":list(state.shape),
            "recurrent_max_abs_error":float((r-reference).abs().max()),
            "chunk_max_abs_error":float((c-reference).abs().max()),
            "state_max_abs_error":float((cs-state).abs().max()),
            "pinned_source_sha256":expected_hash,
            "pinned_recurrent_max_abs_error":float((pr-reference).abs().max()),
            "pinned_chunk_max_abs_error":float((pc-reference).abs().max()),
            "pinned_state_max_abs_error":float((pcs-state).abs().max()),
            "scope":"Grouped Q/K and V heads, nonzero initial state, decay before correction, sequence not divisible by chunk size; pinned source function bodies and installed fallback."}


def verify_gemma_attention():
    import torch
    from types import SimpleNamespace
    from typing import Optional, Tuple
    expected_hash="79611ed9e2e55a2106c4c07da56d35cec98f919ea616bcfe14c9ecd3b8939b06"
    namespace=pinned_functions("modeling_gemma2.py",expected_hash,{"repeat_kv","eager_attention_forward"},
                  {"torch":torch,"nn":torch.nn,"Optional":Optional,"Tuple":Tuple})
    torch.manual_seed(19)
    b,h,kv,t,s,d=2,4,2,3,7,8
    query=torch.randn(b,h,t,d)*8
    key=torch.randn(b,kv,s,d)*8
    value=torch.randn(b,kv,s,d)
    module=SimpleNamespace(head_dim=d,num_key_value_groups=h//kv,training=False)
    errors={}
    for window in (None,4):
        positions=torch.arange(s-t,s)[:,None]
        keys=torch.arange(s)[None,:]
        valid=keys<=positions
        if window:
            valid &= keys>positions-window
        mask=torch.zeros(t,s).masked_fill(~valid,float("-inf"))[None,None]
        scores=(query @ key.repeat_interleave(h//kv,dim=1).transpose(-1,-2))/d**.5
        weights=(50*torch.tanh(scores/50)+mask).softmax(-1)
        reference=(weights@value.repeat_interleave(h//kv,dim=1)).transpose(1,2)
        actual,attention=namespace["eager_attention_forward"](module,query,key,value,mask,scaling=d**-.5,softcap=50)
        torch.testing.assert_close(actual,reference,rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(attention,weights,rtol=1e-5,atol=1e-6)
        errors["local" if window else "global"]=float((actual-reference).abs().max())
    return {"status":"passed","pinned_source_sha256":expected_hash,"output_shape":[b,t,h,d],
            "max_abs_errors":errors,"scope":"Pinned eager GQA, soft-cap before causal/local mask, unequal Q/KV head counts."}


def verify_indexed_attention():
    import torch
    torch.manual_seed(13)
    b,t,h,k,dim,top=2,6,4,2,8,3
    q=torch.randn(b,h,t,dim)
    key=torch.randn(b,k,t,dim).repeat_interleave(h//k,dim=1)
    value=torch.randn(b,k,t,dim).repeat_interleave(h//k,dim=1)
    index=torch.full((b,t,top),-1,dtype=torch.long)
    for i in range(t):
        positions=torch.randperm(i+1)[:top]
        index[:,i,:len(positions)]=positions
    mask=torch.zeros(b,t,t,dtype=torch.bool)
    for i in range(t):
        for j in range(b):
            mask[j,i,index[j,i][index[j,i]>=0]]=True
    logits=q@key.transpose(-1,-2)/dim**.5
    dense=(logits.masked_fill(~mask[:,None],float("-inf")).softmax(-1))@value
    ix=index.clamp_min(0)[:,None,:,:,None].expand(b,h,t,top,dim)
    selected_key=torch.gather(key[:, :,None].expand(b,h,t,t,dim),3,ix)
    selected_value=torch.gather(value[:, :,None].expand(b,h,t,t,dim),3,ix)
    selected=(q[...,None,:]*selected_key).sum(-1)/dim**.5
    gathered=(selected.masked_fill(index[:,None]<0,float("-inf")).softmax(-1)[...,None]*selected_value).sum(-2)
    torch.testing.assert_close(gathered,dense,rtol=1e-5,atol=1e-6)
    return {"status":"passed","output_shape":list(gathered.shape),"indices_shape":list(index.shape),
            "max_abs_error":float((gathered-dense).abs().max()),
            "scope":"Synthetic supplied causal indices, ragged selection, grouped query heads; upstream indexer excluded."}


def verify_shared_loop():
    import torch
    from llm_architecture_diagrams.adapters.builders import shared_loop
    torch.manual_seed(17)
    module=shared_loop(8,2,3)
    layers=torch.nn.ModuleList([torch.nn.Linear(8,8,bias=False) for _ in range(2)])
    calls=[]
    handles=[layer.register_forward_hook(lambda m,a,o:calls.append(id(m))) for layer in layers]
    x=torch.randn(2,5,8)
    z=x
    for _ in range(module["execution"]["rounds"]):
        for layer in layers:
            z=z+layer(z)
    z.square().mean().backward()
    for handle in handles:
        handle.remove()
    assert len(calls)==module["execution"]["executed_layers"]
    assert len(set(calls))==module["execution"]["independent_parameter_layers"]
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in layers.parameters())
    return {"status":"passed","parameter_layers":len(set(calls)),"executed_layers":len(calls),
            "output_shape":list(z.shape),"scope":"Synthetic shared residual block, backprop through all executions."}


def main():
    import torch
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    result={"models":{family:verify_model(family) for family in ("qwen","gemma")},
            "operators":{"delta_rule":verify_delta_rule(),"gemma_attention":verify_gemma_attention(),
                         "indexed_attention":verify_indexed_attention(),
                         "shared_loop":verify_shared_loop()}}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(args.output)


if __name__=="__main__":
    main()
