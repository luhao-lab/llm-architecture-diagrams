"""Cross-check source-reviewed diagrams with actual miniature Transformers execution.

The fixtures use initialized random weights, no checkpoint downloads. Results
identify the installed implementation version and do not claim production parity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


from llm_architecture_diagrams.paths import ROOT, BENCHMARKS, config_path
FIXTURES={
    'qwen3_4b':'qwen3', 'qwen3_30b_a3b':'qwen3_moe', 'mistral_7b_v03':'mistral',
    'mixtral_8x7b':'mixtral', 'gpt_oss_20b':'gpt_oss', 'glm_4_5':'glm4_moe',
    'minimax_m2_5':'minimax_m2', 'phi_4':'phi3', 'deepseek_v3_2':'deepseek_v32', 'glm_5':'glm_moe_dsa',
    'granite_4_1_30b':'granite', 'seed_oss_36b':'seed_oss',
}


def miniature_config(slug):
    config=json.loads(config_path(slug).read_text())
    for key in ('_diagram','quantization_config','torch_dtype','dtype','architectures','auto_map','_name_or_path','rope_scaling','rope_parameters','attn_type_list','max_window_layers'):
        config.pop(key,None)
    family=config['model_type']
    config.update(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                  num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=32,
                  bos_token_id=1,eos_token_id=2,pad_token_id=0,attention_dropout=0.0,
                  tie_word_embeddings=False,use_cache=True)
    for field in ('num_experts','num_local_experts','n_routed_experts'):
        if field in config: config[field]=4
    if 'num_experts_per_tok' in config: config['num_experts_per_tok']=2
    if 'experts_per_token' in config: config['experts_per_token']=2
    if 'moe_intermediate_size' in config:config['moe_intermediate_size']=16
    if 'first_k_dense_replace' in config:config['first_k_dense_replace']=1
    if 'n_group' in config:config.update(n_group=1,topk_group=1)
    if family=='gpt_oss':config.update(sliding_window=4,layer_types=['sliding_attention','full_attention'],rope_parameters={'rope_type':'default','rope_theta':10000.})
    if family=='minimax_m2':config.update(rotary_dim=4,attn_type_list=[1,1])
    if family in {'deepseek_v32','glm_moe_dsa'}:
        config.update(q_lora_rank=16,kv_lora_rank=8,qk_nope_head_dim=4,qk_rope_head_dim=4,v_head_dim=8,
                      num_key_value_heads=4,index_n_heads=2,index_head_dim=8,index_topk=3,head_dim=4,qk_head_dim=8,
                      rope_parameters={'rope_type':'default','rope_theta':10000.})
    return config


def extract_tensors(value):
    import torch
    if isinstance(value,torch.Tensor):return [value]
    if isinstance(value,(tuple,list)):
        return [tensor for item in value for tensor in extract_tensors(item)]
    return []


def projection_expectations(config):
    d,q,kv,hd=(config[k] for k in ('hidden_size','num_attention_heads','num_key_value_heads','head_dim'))
    family=config['model_type']
    if family in {'deepseek_v32','glm_moe_dsa'}:
        return {'q_a_proj':config['q_lora_rank'],'q_b_proj':q*(config['qk_nope_head_dim']+config['qk_rope_head_dim']),
                'kv_a_proj_with_mqa':config['kv_lora_rank']+config['qk_rope_head_dim'],
                'kv_b_proj':q*(config['qk_nope_head_dim']+config['v_head_dim']),'o_proj':d}
    if family=='phi3':return {'qkv_proj':(q+2*kv)*hd,'o_proj':d}
    return {'q_proj':q*hd,'k_proj':kv*hd,'v_proj':kv*hd,'o_proj':d}


def check_fixture(slug):
    import torch
    from transformers import AutoConfig,AutoModelForCausalLM
    torch.manual_seed(37)
    config=miniature_config(slug);family=config['model_type'];values={k:v for k,v in config.items() if k!='model_type'}
    try:
        cfg=AutoConfig.for_model(family,**values)
    except ValueError as exc:
        if 'Unrecognized model identifier' in str(exc):
            return {'status':'unavailable','family':family,'error':'Installed Transformers version does not register this model type.'}
        raise
    cfg._attn_implementation='eager'
    model=AutoModelForCausalLM.from_config(cfg).cpu().float().eval()
    # Use known real projections and compare their observed outputs with config facts.
    attn=model.model.layers[0].self_attn; observed={}; handles=[]
    from llm_architecture_diagrams.adapters.builders import from_config
    metadata=json.loads(config_path(slug).read_text()).get("_diagram",{})
    spec=from_config({**config,"_diagram":metadata})
    attention=next(module for module in spec['modules'] if module['id'] in {'gqa','mla'})
    diagram_contracts={item['path']:item['output'][-1] for node in attention['graph']['nodes'] for item in node.get('runtime',[])}
    expectations=projection_expectations(config)
    assert diagram_contracts==expectations,(diagram_contracts,expectations)
    for name,width in expectations.items():
        mod=getattr(attn,name)
        def capture(module,args,output,name=name,width=width):
            output=extract_tensors(output)[0]
            if output.shape[-1]!=width:raise AssertionError(f'{name}: expected {width}, observed {output.shape}')
            observed[name]=list(output.shape)
        handles.append(mod.register_forward_hook(capture))
    ids=torch.tensor([[1,5,11,17,19,23]])
    try:
        with torch.no_grad():
            full=model(input_ids=ids,use_cache=False).logits
            prefix=model(input_ids=ids[:,:-1],use_cache=True)
            nxt=model(input_ids=ids[:,-1:],past_key_values=prefix.past_key_values,use_cache=True)
            assert tuple(nxt.logits.shape)==(1,1,64)
            assert tuple(full.shape)==(1,6,64)
            err=(full[:,-1:]-nxt.logits).abs().max().item()
            torch.testing.assert_close(full[:,-1:],nxt.logits,rtol=2e-3,atol=2e-4)
    finally:
        for h in handles:h.remove()
    model.train();model.zero_grad(set_to_none=True)
    loss=model(input_ids=ids,labels=ids,use_cache=False).loss;loss.backward()
    grad=model.get_input_embeddings().weight.grad
    assert grad is not None and torch.isfinite(grad).all() and torch.isfinite(loss)
    # Capture a real PyTorch Export graph rather than synthesizing graph metadata.
    first_name=next(iter(expectations)); projection=getattr(attn,first_name)
    exported=torch.export.export(projection,(torch.zeros(1,3,projection.in_features),))
    ops=[]
    for node in exported.graph_module.graph.nodes:
        val=node.meta.get('val'); shape=list(val.shape) if hasattr(val,'shape') else None
        ops.append({'op':node.op,'target':str(node.target),'shape':shape})
    torch.testing.assert_close(exported.module()(torch.zeros(1,3,projection.in_features)),projection(torch.zeros(1,3,projection.in_features)))
    return {'status':'passed','family':family,'projection_widths':expectations,'observed_projection_shapes':observed,
            'full_logits_shape':list(full.shape),'decode_logits_shape':list(nxt.logits.shape),'max_decode_abs_error':err,
            'training_loss':float(loss.detach()),'finite_input_embedding_gradient':True,
            'exported_projection':first_name,'export_graph':ops}


def run(output, selected=None):
    import torch, transformers
    torch.set_num_threads(1)
    from llm_architecture_diagrams.evidence.architecture import benchmark_binding
    results={}
    for slug in selected or FIXTURES:
        # Transformers may compile helpers even when attention uses eager mode.
        # Independent architectures must not consume each other's Dynamo cache.
        torch.compiler.reset()
        try:results[slug]=check_fixture(slug)
        except Exception as e:results[slug]={'status':'failed','family':FIXTURES[slug],'error':f'{type(e).__name__}: {e}'}
        results[slug]['binding']=benchmark_binding(slug,ROOT)
        print(slug,results[slug]['status'],results[slug].get('error',''),flush=True)
    report={'benchmark_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'scope':'Random-weight miniature official Transformers classes; installed implementation version. Projection shapes, full vs cached decode logits, training input gradient, exported projection. No production latency, full checkpoint, kernel, or pinned-source equivalence claim.',
            'torch':torch.__version__,'transformers':transformers.__version__,'models':results,
            'passed':sum(r['status']=='passed' for r in results.values()),'total':len(results)}
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2)+'\n');return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'output/runtime.json');p.add_argument('--models',nargs='+',choices=FIXTURES);a=p.parse_args();r=run(a.output,a.models)
    if any(item['status']=='failed' for item in r['models'].values()):raise SystemExit(1)
