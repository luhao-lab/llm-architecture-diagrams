"""Reduced frozen-image reconstruction of pinned frontier inference contracts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from llm_architecture_diagrams.benchmarks.expanded import oracle
from llm_architecture_diagrams.benchmarks.heldout_expanded import candidate
from llm_architecture_diagrams.benchmarks.heldout_recurrent import linear
from llm_architecture_diagrams.benchmarks.heldout_sharing import compare_tensors
from llm_architecture_diagrams.evidence.architecture import benchmark_binding
from llm_architecture_diagrams.paths import BENCHMARKS, ROOT

COHORT=BENCHMARKS/'diagram_to_code/frontier'


def kimi_router_case(forward,case):
    b,t,d,e,k=case['dims'];x=torch.randn(b,t,d);w=torch.randn(e,d)*.2;bias=torch.randn(e)*case['bias_scale'];scale=2.446
    ns=oracle('kimi_linear',methods={('KimiMoEGate','forward'):'route'})
    layer=SimpleNamespace(weight=w,e_score_correction_bias=bias,num_experts=e,top_k=k,num_expert_group=1,topk_group=1,
        moe_router_activation_func='sigmoid',moe_renormalize=True,routed_scaling_factor=scale,training=False)
    expected_ids,expected_weights=ns['route'](layer,x)
    actual_ids,actual_weights=forward(x,w,bias,k,scale)
    # The source requests unsorted Top-K; compare the selected expert/weight mapping.
    def ordered(ids,weights):
        order=ids.argsort(-1);return ids.gather(-1,order),weights.gather(-1,order)
    return compare_tensors(ordered(actual_ids.reshape(-1,k),actual_weights.reshape(-1,k)),ordered(expected_ids,expected_weights))


def kimi_mla_case(forward,case):
    b,t,d,h,nope,shared,vd,kr,past=case['dims'];qdim=nope+shared;eps=1e-6
    x=torch.randn(b,t,d,requires_grad=True);q=torch.randn(h*qdim,d)*.2;kv=torch.randn(kr+shared,d)*.2;kv_up=torch.randn(h*(nope+vd),kr)*.3
    gain=torch.rand(kr)+.5;out=torch.randn(d,h*vd)*.3
    prev_k=torch.randn(b,h,past,qdim) if past else None;prev_v=torch.randn(b,h,past,vd) if past else None
    mask=torch.zeros(b,1,t,past+t).masked_fill(torch.arange(past+t)[None,None,None,:]>past+torch.arange(t)[None,None,:,None],float('-inf'))
    ns=oracle('kimi_linear',{'eager_attention_forward','repeat_kv'},{('KimiMLAAttention','forward'):'attn',('KimiRMSNorm','forward'):'norm'})
    class Cache:
        def __init__(self):self.k,self.v=prev_k,prev_v
        def update(self,k,v,*args,**kwargs):
            self.k=torch.cat((self.k,k),2) if self.k is not None else k
            self.v=torch.cat((self.v,v),2) if self.v is not None else v
            return self.k,self.v
    cache=Cache();norm=lambda y:ns['norm'](SimpleNamespace(variance_epsilon=eps,weight=gain),y)
    layer=SimpleNamespace(config=SimpleNamespace(_attn_implementation='eager'),layer_idx=0,q_head_dim=qdim,
        qk_nope_head_dim=nope,qk_rope_head_dim=shared,v_head_dim=vd,kv_lora_rank=kr,num_key_value_groups=1,
        training=False,attention_dropout=0.,scaling=qdim**-.5,q_proj=linear(q),kv_a_proj_with_mqa=linear(kv),kv_a_layernorm=norm,
        kv_b_proj=linear(kv_up),o_proj=linear(out))
    expected=ns['attn'](layer,x,mask,past_key_values=cache)
    actual=forward(x,q,kv,kv_up,gain,out,h,nope,shared,vd,eps,mask,prev_k,prev_v)
    return compare_tensors(actual,(expected,cache.k,cache.v),(x,))


def sense_mhc_case(forward,case):
    b,t,h,d=case['dims'];steps=case['steps'];pre_scale=case['pre_scale'];x=(torch.randn(b,t,h,d)*case['scale']).requires_grad_()
    w=torch.randn((2+h)*h,h*d)*.2;bias=torch.randn((2+h)*h)*.3;core_w=torch.randn(d,d)*.3
    def core(y):return torch.tanh(F.linear(y,core_w))
    ns=oracle('sensenova_loop_9b',{'sinkhorn'},{('MHCRouter','forward'):'route',('MHCRouter','merge'):'merge'})
    layer=SimpleNamespace(weight=w,bias=bias,streams=h,iterations=steps,fixed_identity=False,pre_scale=pre_scale)
    branch,post,mix=ns['route'](layer,x)
    expected=ns['merge'](x,core(branch),post,mix)
    return compare_tensors(forward(x,w,bias,steps,pre_scale,core),(branch,post,mix,expected),(x,))


def compressor_case(forward,case):
    b,total,d,r=case['dims'];coff=2 if r==4 else 1;prefix=case['prefix'];slug=case.get('model','deepseek_v4_flash')
    values=torch.randn(b,total,coff*d);logits=torch.randn_like(values)*case['scale'];ape=torch.randn(r,coff*d)*.2
    ns=oracle(slug,methods={('Compressor','forward'):'compress',('Compressor','overlap_transform'):'overlap'})
    # Test the pool and cache state before norm/rotary/quantization; source projections supplied as tensors.
    ns.update(apply_rotary_emb=lambda *a,**k:None,act_quant=lambda *a,**k:None,scale_fmt=None,scale_dtype=torch.float32)
    layer=SimpleNamespace(compress_ratio=r,overlap=coff==2,head_dim=d,rope_head_dim=0,rotate=False,ape=ape,
        norm=lambda x:x,kv_cache=torch.zeros(b,total//r+1,d),kv_state=torch.zeros(b,coff*r,coff*d),
        score_state=torch.full((b,coff*r,coff*d),float('-inf')),freqs_cis=torch.zeros(total,d))
    layer.overlap_transform=lambda x,*a:ns['overlap'](layer,x,*a)
    actual_state=torch.zeros_like(layer.kv_state);actual_scores=torch.full_like(layer.score_state,float('-inf'))
    actual_blocks=[];expected_blocks=[];lengths=[prefix]+[1]*(total-prefix);pos=0;max_error=0.
    for t in lengths:
        v=values[:,pos:pos+t];g=logits[:,pos:pos+t]
        layer.wkv=lambda x:v.clone();layer.wgate=lambda x:g.clone()
        expected=ns['compress'](layer,torch.zeros(b,t,1),pos)
        actual,actual_state,actual_scores=forward(v,g,ape,r,actual_state,actual_scores,pos)
        if expected is None:expected=torch.empty(b,0,d)
        torch.testing.assert_close(actual,expected,atol=5e-6,rtol=5e-5)
        pos+=t
        # Unused/stale fixed slots are irrelevant. Compare the live prior full group and incomplete current suffix.
        live=list(range(r)) if coff==2 and pos>=r else []
        offset=r if coff==2 else 0;live+=list(range(offset,offset+pos%r))
        if live:
            torch.testing.assert_close(actual_state[:,live],layer.kv_state[:,live]);torch.testing.assert_close(actual_scores[:,live],layer.score_state[:,live])
        if actual.numel():
            max_error=max(max_error,float((actual-expected).abs().max()));actual_blocks.append(actual);expected_blocks.append(expected)
    total_actual=torch.cat(actual_blocks,1);total_expected=torch.cat(expected_blocks,1)
    torch.testing.assert_close(total_actual,total_expected,atol=5e-6,rtol=5e-5)
    torch.testing.assert_close(total_actual,layer.kv_cache[:,:total//r],atol=5e-6,rtol=5e-5)
    return {'max_abs_error':max_error,'completed_slots':total//r,'continuation_matches':True}


def v4_moe_case(forward,case):
    slug=case.get('model','deepseek_v4_flash');b,t,d,e,w,k=case['dims'];x=torch.randn(b,t,d)*case['scale'];cap=2.;scale=1.5
    ids=torch.randint(0,13,(b,t));table=torch.stack([torch.randperm(e)[:k] for _ in range(13)]) if case['hash'] else None
    router_w=torch.randn(e,d)*.2;bias=None if table is not None else torch.randn(e)*.3
    gw,uw,dw=torch.randn(e,w,d)*.5,torch.randn(e,w,d)*.5,torch.randn(e,d,w)*.3
    sg,su,sd=torch.randn(w,d)*.5,torch.randn(w,d)*.5,torch.randn(d,w)*.3
    ns=oracle(slug,methods={('Gate','forward'):'route',('Expert','forward'):'expert',('MoE','forward'):'moe'})
    ns.update(linear=lambda x,w,bias=None:F.linear(x,w,bias),world_size=1)
    route=SimpleNamespace(weight=router_w,bias=bias,score_func='sqrtsoftplus',topk=k,route_scale=scale,hash=table is not None,tid2eid=table)
    def expert(g,u,dn):
        layer=SimpleNamespace(w1=linear(g),w3=linear(u),w2=linear(dn),swiglu_limit=cap)
        return lambda y,weights=None:ns['expert'](layer,y,weights)
    layer=SimpleNamespace(dim=d,n_routed_experts=e,experts_start_idx=0,experts_end_idx=e,
        gate=lambda y,input_ids:ns['route'](route,y,input_ids),experts=[expert(gw[i],uw[i],dw[i]) for i in range(e)],shared_experts=expert(sg,su,sd))
    expected=ns['moe'](layer,x,ids);expected_w,expected_ids=ns['route'](route,x.reshape(-1,d),ids.flatten())
    actual=forward(x,ids,router_w,bias,table,gw,uw,dw,sg,su,sd,k,scale,cap)
    return compare_tensors(actual,(expected,expected_ids.reshape(b,t,k).long(),expected_w.reshape(b,t,k)))


RUNNERS={'kimi_router':kimi_router_case,'kimi_mla':kimi_mla_case,'sense_mhc':sense_mhc_case,'v4_compressor':compressor_case,'v4_moe':v4_moe_case}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def run(output):
    torch.set_num_threads(1);protocol=json.loads((COHORT/'protocol.json').read_text())
    if sha(Path(__file__))!=protocol['oracle_sha256']:raise ValueError('Frozen oracle changed')
    results=[];bindings={};hashes={}
    for key,entry in protocol['cases'].items():
        if sha(COHORT/'images'/entry['image'])!=entry['image_sha256']:raise ValueError(f'{key}: frozen image changed')
        binding=benchmark_binding(entry['model'],ROOT)
        if binding!=entry['binding']:raise ValueError(f'{key}: model binding changed')
        bindings[key]=binding;hashes[key]=sha(COHORT/'candidates'/f'{key}.py');fn=candidate(COHORT/'candidates',key)
        for case in entry['tests']:
            if 'model' in case and benchmark_binding(case['model'],ROOT)!=case['binding']:raise ValueError('Related model binding changed')
            torch.manual_seed(case['seed'])
            try:result={'passed':True,**RUNNERS[key](fn,case)}
            except Exception as exc:result={'passed':False,'error':f'{type(exc).__name__}: {exc}'}
            results.append({'mechanism':key,'case':case['label'],'model':case.get('model',entry['model']),**result})
            print(key,case['label'],result['passed'],result.get('error',''),flush=True)
    report={'scope':'Frozen-image CPU reconstruction against pinned forward arithmetic. Compressor tests supply projected values and skip postpool norm/rotary/QAT. Inference-only router/dispatch tests exclude gradients.',
        'torch':torch.__version__,'oracle_sha256':protocol['oracle_sha256'],'protocol_sha256':sha(COHORT/'protocol.json'),
        'candidate_sha256':hashes,'bindings':bindings,'cases':results,'passed':sum(r['passed'] for r in results),'total':len(results)}
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2)+'\n');return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=ROOT/'output/heldout_frontier.json')
    report=run(parser.parse_args().output)
    if report['passed']!=report['total']:raise SystemExit(1)
