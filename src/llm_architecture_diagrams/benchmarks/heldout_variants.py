"""Frozen-image reconstruction of five variant-specific computation contracts."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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

COHORT = BENCHMARKS/'diagram_to_code/variants'


def ihc_case(forward, case):
    b,t,n,d=case['dims'];eps=1e-6;norm_eps=1e-5;mag=case['magnitude']
    x=(torch.randn(b,t,n,d)*case['scale']).requires_grad_()
    w=torch.randn(2*n,n*d)*.2;base=torch.randn(2*n)*.3;scale=torch.rand(2)*.7
    head_w=torch.randn(n,n*d)*.2;head_base=torch.randn(n)*.3;head_scale=torch.tensor([.8]);core_w=torch.randn(d,d)*.3
    def core(y):return torch.tanh(F.linear(y,core_w))
    ns=oracle('hy4',methods={('HYV4VLHyperConnection','forward'):'hc',('HYV4VLUnweightedRMSNorm','forward'):'norm',('HYV4VLHyperHead','forward'):'head'})
    ns['maybe_autocast']=torch.autocast
    norm=lambda y:ns['norm'](SimpleNamespace(variance_epsilon=norm_eps),y)
    layer=SimpleNamespace(hc_mult=n,hc_eps=eps,fn=w,base=base,scale=scale,input_norm=norm,hc_post_magnitude=mag)
    post,collapsed=ns['hc'](layer,x)
    updated=(post.float().unsqueeze(-1)*core(collapsed).float().unsqueeze(-2)+x.float()).to(x.dtype)
    head=SimpleNamespace(hc_fn=head_w,hc_base=head_base,hc_scale=head_scale,input_norm=norm,eps=eps)
    final=ns['head'](head,updated)
    actual=forward(x,w,base,scale,head_w,head_base,head_scale,eps,norm_eps,mag,core)
    return compare_tensors(actual,(collapsed,post,updated,final),(x,))


def ling_moe_case(forward,case):
    slug=case.get('model','ling_3_1_flash');b,t,d,e,w,sw,groups,topgroups,k=case['dims'];scale=2.5
    cap,shared_cap=case['caps'];x=(torch.randn(b,t,d)*case['scale']).requires_grad_()
    router_w=torch.randn(e,d)*.2;bias=torch.randn(e)*.5
    gw,uw,dw=torch.randn(e,w,d)*.5,torch.randn(e,w,d)*.5,torch.randn(e,d,w)*.3
    sg,su,sd=torch.randn(sw,d)*.5,torch.randn(sw,d)*.5,torch.randn(d,sw)*.3
    ns=oracle(slug,methods={('BailingMoeV3Gate','forward'):'route',('BailingMoeV3Gate','group_limited_topk'):'select',('BailingMoeV3MLP','forward'):'mlp',('BailingMoeV3SparseMoeBlock','forward'):'moe'})
    route=SimpleNamespace(weight=router_w,expert_bias=bias,n_group=groups,topk_group=topgroups,num_experts=e,top_k=k,routed_scaling_factor=scale)
    route.group_limited_topk=lambda s:ns['select'](route,s)
    def expert(g,u,dn,limit):
        layer=SimpleNamespace(gate_proj=linear(g),up_proj=linear(u),down_proj=linear(dn),act_fn=F.silu,swiglu_limit=limit)
        return lambda y:ns['mlp'](layer,y)
    layer=SimpleNamespace(gate=lambda y:ns['route'](route,y),num_experts_per_tok=k,training=True,
                          experts=[expert(gw[i],uw[i],dw[i],cap) for i in range(e)],shared_experts=expert(sg,su,sd,shared_cap),config=SimpleNamespace(num_shared_experts=1))
    expected,(_,ids)=ns['moe'](layer,x);_,weights,_=ns['route'](route,x)
    actual=forward(x,router_w,bias,gw,uw,dw,sg,su,sd,groups,topgroups,k,scale,cap,shared_cap)
    return compare_tensors(actual,(expected,ids,weights.reshape(b,t,k)),(x,))


def ling_mla_case(forward,case):
    slug=case.get('model','ling_3_1_flash');b,t,d,h,nope,rope,vd,kr,qr,past=case['dims'];qdim=nope+rope
    x=torch.randn(b,t,d,requires_grad=True);eps=1e-6
    q=torch.randn((qr or h*qdim),d)*.2;q_up=torch.randn(h*qdim,qr)*.2 if qr else None
    q_gain=torch.rand(qr)+.5 if qr else None;kv=torch.randn(kr+rope,d)*.2;kv_up=torch.randn(h*(nope+vd),kr)*.3
    kv_gain=torch.rand(kr)+.5;gate=torch.randn(h,d)*.3;out=torch.randn(d,h*vd)*.3
    angles=torch.randn(b,t,rope//2);cos=torch.cat((angles,angles),-1).cos();sin=torch.cat((angles,angles),-1).sin()
    prev_k=torch.randn(b,h,past,qdim) if past else None;prev_v=torch.randn(b,h,past,vd) if past else None
    mask=torch.zeros(b,1,t,past+t).masked_fill(torch.arange(past+t)[None,None,None,:]>past+torch.arange(t)[None,None,:,None],float('-inf'))
    ns=oracle(slug,{'eager_attention_forward','repeat_kv2','apply_rotary_pos_emb_interleave','rotate_half'},{('BailingMoeV3MultiLatentAttention','forward'):'attn',('BailingMoeV3RMSNorm','forward'):'norm'})
    # The independently reconstructed interface receives the model's rotary transform callback.
    rope_fn=lambda q0,k0:ns['apply_rotary_pos_emb_interleave'](q0,k0,cos,sin)
    class Cache:
        def __init__(self): self.k,self.v=prev_k,prev_v
        def update(self,k,v,*args,**kwargs):
            self.k=torch.cat((self.k,k),2) if self.k is not None else k
            self.v=torch.cat((self.v,v),2) if self.v is not None else v
            return self.k,self.v
    cache=Cache()
    norm=lambda g:lambda y:ns['norm'](SimpleNamespace(variance_epsilon=eps,weight=g),y)
    layer=SimpleNamespace(config=SimpleNamespace(rope_interleave=True,_attn_implementation='eager'),layer_idx=0,q_lora_rank=qr or None,
        qk_head_dim=qdim,qk_nope_head_dim=nope,qk_rope_head_dim=rope,v_head_dim=vd,kv_lora_rank=kr,num_heads=h,
        num_key_value_groups=1,attention_dropout=0.,training=False,scaling=qdim**-.5,gated_attention_proj_granularity_type='head_wise',
        q_proj=linear(q),q_a_proj=linear(q),q_b_proj=linear(q_up) if qr else None,q_a_layernorm=norm(q_gain) if qr else None,
        kv_a_proj_with_mqa=linear(kv),kv_b_proj=linear(kv_up),kv_a_layernorm=norm(kv_gain),g_proj=linear(gate),dense=linear(out))
    expected,_,_=ns['attn'](layer,x,(cos,sin),mask,past_key_values=cache)
    actual=forward(x,q,q_up,q_gain,kv,kv_up,kv_gain,gate,out,h,nope,rope,vd,eps,rope_fn,mask,prev_k,prev_v)
    return compare_tensors(actual,(expected,cache.k,cache.v),(x,))


def bolt_case(forward,case):
    b,t,d,e,w,sw,k,latent=case['dims'];scale=5.;x=torch.randn(b,t,d,requires_grad=True)
    router_w=torch.randn(e,d)*.3;bias=torch.randn(e)*.3;latent_in=torch.randn(latent,d)*.3;latent_out=torch.randn(d,latent)*.3
    up=torch.randn(e,w,latent)*.3;down=torch.randn(e,latent,w)*.3;shared_up=torch.randn(sw,d)*.3;shared_down=torch.randn(d,sw)*.3
    ns=oracle('nemotron_3_5_bolt',methods={('NemotronHTopkRouter','get_topk_indices'):'select',('NemotronHTopkRouter','forward'):'route',('NemotronHMLP','forward'):'mlp',('NemotronHMoE','moe'):'dispatch',('NemotronHMoE','forward'):'moe'})
    cfg=SimpleNamespace(hidden_size=d);route=SimpleNamespace(config=cfg,weight=router_w,e_score_correction_bias=bias,n_routed_experts=e,n_group=1,topk_group=1,top_k=k,norm_topk_prob=True,routed_scaling_factor=scale)
    route._maintain_float32_expert_bias=lambda:None;route.get_topk_indices=lambda scores:ns['select'](route,scores)
    class Expert:
        def __init__(self,u,dn):self.up_proj=linear(u);self.down_proj=linear(dn);self.act_fn=lambda x:F.relu(x).square()
        def __call__(self,y):return ns['mlp'](self,y)
    layer=SimpleNamespace(gate=lambda y:ns['route'](route,y),experts=[Expert(up[i],down[i]) for i in range(e)],shared_experts=Expert(shared_up,shared_down),
        fc1_latent_proj=linear(latent_in),fc2_latent_proj=linear(latent_out))
    layer.moe=lambda y,ids,weights:ns['dispatch'](layer,y,ids,weights)
    expected=ns['moe'](layer,x)
    actual=forward(x,router_w,bias,latent_in,latent_out,up,down,shared_up,shared_down,k,scale)
    return compare_tensors(actual,expected,(x,))


def phi_case(forward,case):
    b,t,h,kv,d,rot=case['dims'];original=case['original'];target=case['target'];theta=10000.
    q=torch.randn(b,h,t,d,requires_grad=True);k=torch.randn(b,kv,t,d,requires_grad=True)
    short=(torch.rand(rot//2)+.5).tolist();long=(torch.rand(rot//2)*5+2).tolist()
    positions=torch.arange(case['offset'],case['offset']+t)[None].expand(b,-1);seq_len=case.get('seq_len')
    ns=oracle('phi_4_multimodal',{'rotate_half','apply_rotary_pos_emb'},{('Phi4MMLongRoPEScaledRotaryEmbedding','forward'):'rope'})
    ns['math']=math
    layer=SimpleNamespace(dim=rot,short_factor=short,long_factor=long,original_max_position_embeddings=original,max_position_embeddings=target,base=theta)
    cos,sin=ns['rope'](layer,q,positions,seq_len)
    q1,k1=ns['apply_rotary_pos_emb'](q,k,cos,sin)
    actual=forward(q,k,positions,short,long,original,target,theta,seq_len)
    return compare_tensors(actual,(q1,k1,cos,sin),(q,k))


RUNNERS={'ihc':ihc_case,'ling_moe':ling_moe_case,'ling_mla':ling_mla_case,'bolt_moe':bolt_case,'longrope':phi_case}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def run(output):
    torch.set_num_threads(1)
    protocol=json.loads((COHORT/'protocol.json').read_text())
    if sha(Path(__file__))!=protocol['oracle_sha256']:raise ValueError('Frozen oracle changed')
    results=[];bindings={};hashes={}
    for key,entry in protocol['cases'].items():
        if sha(COHORT/'images'/entry['image'])!=entry['image_sha256']:raise ValueError(f'{key}: frozen image changed')
        binding=benchmark_binding(entry['model'],ROOT)
        if binding!=entry['binding']:raise ValueError(f'{key}: model binding changed')
        for case in entry['tests']:
            if 'model' in case and benchmark_binding(case['model'],ROOT)!=case['binding']:raise ValueError('Related model binding changed')
        bindings[key]=binding;hashes[key]=sha(COHORT/'candidates'/f'{key}.py');fn=candidate(COHORT/'candidates',key)
        for case in entry['tests']:
            torch.manual_seed(case['seed'])
            try:result={'passed':True,**RUNNERS[key](fn,case)}
            except Exception as error:result={'passed':False,'error':f'{type(error).__name__}: {error}'}
            results.append({'mechanism':key,'case':case['label'],'model':case.get('model',entry['model']),**result})
            print(key,case['label'],result['passed'],result.get('error',''),flush=True)
    report={'scope':'Frozen-image CPU reconstructions against pinned source methods; supplied rotary/core callbacks isolate the tested contracts.',
            'torch':torch.__version__,'oracle_sha256':protocol['oracle_sha256'],'protocol_sha256':sha(COHORT/'protocol.json'),
            'candidate_sha256':hashes,'bindings':bindings,'cases':results,'passed':sum(r['passed'] for r in results),'total':len(results)}
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=ROOT/'output/heldout_variants.json')
    report=run(parser.parse_args().output)
    if report['passed']!=report['total']:raise SystemExit(1)
