"""Reduced mathematical oracles for blind diagram-to-code reconstruction.

The oracles follow the pinned Qwen4 text forward and use synthetic tensors,
not checkpoint weights or optimized kernels. Candidate files come from independent
readers given only a rendered mechanism image and a function signature.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F


def norm(x, weight, eps, zero_centered=True):
    scale=1+weight if zero_centered else weight
    return x*torch.rsqrt(x.square().mean(dim=-1,keepdim=True)+eps)*scale


def hc_ref(h,w,f,eps=1e-6,final=False):
    n,d=h.shape[-2:]
    hn=norm(h,w['norm'].view(n,d),eps).flatten(-2)
    gates=torch.sigmoid(F.linear(F.silu(F.linear(hn,w['down'])/n),w['up']))
    m=(gates*hn).view(*h.shape).mean(dim=-2)
    if final:return m
    a=2*torch.sigmoid(F.linear(hn,w['inject'])/n)
    return h+a.unsqueeze(-1)*f(m).unsqueeze(-2)


def gdn_ref(x,w,kh,vh,kd,vd,eps=1e-6):
    b,t,d=x.shape
    mixed=F.linear(x,w['qkv']).transpose(1,2)
    c=mixed.shape[1]; kernel=w['conv'].shape[-1]
    mixed=F.silu(F.conv1d(F.pad(mixed,(kernel-1,0)),w['conv'],groups=c)).transpose(1,2)
    q,k,v=mixed.split([kh*kd,kh*kd,vh*vd],dim=-1)
    q=q.view(b,t,kh,kd).repeat_interleave(vh//kh,dim=2)
    k=k.view(b,t,kh,kd).repeat_interleave(vh//kh,dim=2)
    v=v.view(b,t,vh,vd)
    q=q*torch.rsqrt(q.square().sum(-1,keepdim=True)+eps)/math.sqrt(kd)
    k=k*torch.rsqrt(k.square().sum(-1,keepdim=True)+eps)
    decay=torch.exp(-w['A_log'].exp()*F.softplus(F.linear(x,w['a'])+w['dt_bias']))
    beta=F.linear(x,w['b']).sigmoid()
    state=x.new_zeros(b,vh,kd,vd);ys=[]
    for i in range(t):
        q_i,k_i,v_i=q[:,i],k[:,i],v[:,i]
        state=state*decay[:,i,:,None,None]
        prediction=torch.einsum('bhk,bhkv->bhv',k_i,state)
        error=beta[:,i,:,None]*(v_i-prediction)
        state=state+torch.einsum('bhk,bhv->bhkv',k_i,error)
        ys.append(torch.einsum('bhk,bhkv->bhv',q_i,state))
    gate=F.linear(x,w['z']).view(b,t,vh,vd).sigmoid()
    y=norm(torch.stack(ys,1),w['norm'],eps,False)*gate
    return F.linear(y.flatten(-2),w['out']),state


def rope(x,cos,sin):
    r=cos.shape[-1]; rotated=x[...,:r]
    left,right=rotated.chunk(2,-1)
    shifted=torch.cat((-right,left),-1)
    return torch.cat((rotated*cos.unsqueeze(-2)+shifted*sin.unsqueeze(-2),x[...,r:]),-1)


def qsa_ref(x,w,cos,sin,qh,kvh,ih,group,topk,eps=1e-6):
    b,t,d=x.shape; hd=w['k'].shape[0]//kvh; idim=w['index_qk'].shape[0]//(ih+1)
    q,gate=F.linear(x,w['q']).reshape(b,t,qh,hd*2).chunk(2,-1)
    q=rope(norm(q,w['q_norm'],eps),cos,sin)
    k=rope(norm(F.linear(x,w['k']).reshape(b,t,kvh,hd),w['k_norm'],eps),cos,sin)
    v=F.linear(x,w['v']).reshape(b,t,kvh,hd)
    raw_iq,raw_ik=F.linear(x,w['index_qk']).split([ih*idim,idim],dim=-1)
    iq=rope(norm(raw_iq.view(b,t,ih,idim),w['index_q_norm'],eps),cos,sin)
    complete=t//group
    ik=raw_ik[:,:complete*group].reshape(b,complete,group,idim).mean(2)
    ik=rope(norm(ik,w['index_k_norm'],eps).unsqueeze(2),cos[:,:complete*group:group],sin[:,:complete*group:group]).squeeze(2)
    all_y=[];all_indices=[]
    for batch in range(b):
        ys=[];indices=[]
        for i in range(t):
            count=(i+1)//group
            scores=torch.einsum('hd,gd->hg',iq[batch,i],ik[batch,:count]).relu().sum(0)/math.sqrt(idim)
            group_ids=scores.topk(min(topk,count)).indices
            positions=(group_ids[:,None]*group+torch.arange(group)).reshape(-1)
            tail=torch.arange(count*group,i+1)
            chosen=torch.cat((positions,tail)).long()
            indices.append(F.pad(chosen,(0,topk*group+group-1-chosen.numel()),value=-1))
            kb=k[batch,chosen].repeat_interleave(qh//kvh,dim=1)
            vb=v[batch,chosen].repeat_interleave(qh//kvh,dim=1)
            logits=torch.einsum('hd,lhd->hl',q[batch,i],kb)/math.sqrt(hd)
            ys.append(torch.einsum('hl,lhd->hd',logits.softmax(-1),vb))
        all_y.append(torch.stack(ys));all_indices.append(torch.stack(indices))
    out=torch.stack(all_y)*gate.sigmoid()
    return F.linear(out.flatten(-2),w['o']),torch.stack(all_indices)


def ple_ref(h,ids,w,multipliers,primes,offsets,eos_id,heads_per_order,dilation,eps=1e-6):
    b,t,n,d=h.shape;orders=len(multipliers)
    table_rows=[]
    for bi in range(b):
        start=0; tokens=ids[bi].tolist(); per_token=[]
        for ti,token in enumerate(tokens):
            rows=[];mixed=token*int(multipliers[0])
            for j in range(1,orders):
                prev=tokens[ti-j] if ti-j>=start else eos_id
                mixed ^= prev*int(multipliers[j])
                for head in range(heads_per_order):
                    ind=(j-1)*heads_per_order+head
                    rows.append(mixed%int(primes[ind])+int(offsets[ind]))
            per_token.append(rows)
            if token==eos_id:start=ti+1
        table_rows.append(per_token)
    rows=torch.tensor(table_rows,dtype=torch.long)
    lexical=w['table'][rows].flatten(-2)
    q=norm(h,w['norm_query'].view(n,d),eps)
    k=norm(F.linear(lexical,w['key']).view(b,t,n,d),w['norm_key'].view(n,d),eps)
    v=F.linear(lexical,w['value'])
    score=(q*k).sum(-1,keepdim=True)/math.sqrt(d)
    gate=(score.sign()*score.abs().clamp_min(1e-6).sqrt()).sigmoid()
    u=gate*v.unsqueeze(-2)
    normalized=norm(u,w['norm_conv'].view(n,d),eps).flatten(-2).transpose(1,2)
    history=(w['conv'].shape[-1]-1)*dilation
    conv=F.silu(F.conv1d(F.pad(normalized,(history,0)),w['conv'],dilation=dilation,groups=n*d)).transpose(1,2).reshape_as(h)
    return h+u+conv,rows


def moe_ref(x,w,topk,normalize):
    shape=x.shape; flat=x.flatten(0,1); results=[]
    def expert(token,gate_up,down):
        g,u=F.linear(token,gate_up).chunk(2,dim=-1)
        return F.linear(F.silu(g)*u,down)
    for token in flat:
        probs=F.linear(token,w['router']).float().softmax(0)
        values,inds=probs.topk(topk)
        if normalize:values=values/values.sum()
        routed=sum(values[j]*expert(token,w['gate_up'][i],w['down'][i]) for j,i in enumerate(inds))
        shared=expert(token,w['shared_gate_up'],w['shared_down'])*F.linear(token,w['shared_gate']).sigmoid()
        results.append(routed+shared)
    return torch.stack(results).reshape(shape)


def load_candidate(path):
    locator=importlib.util.spec_from_file_location('atlas_candidate_'+path.stem,path)
    module=importlib.util.module_from_spec(locator);locator.loader.exec_module(module)
    return module


def cases(name):
    """Yield independently generated reduced scenarios, including boundary cases."""
    for seed in range(3):
        torch.manual_seed(712+seed)
        rand=lambda *shape: torch.randn(*shape)*.3
        if name=='hc':
            n,d,r=4,6+seed,3; h=rand(2,3,n,d).requires_grad_()
            w={'norm':rand(n*d),'down':rand(r,n*d),'up':rand(n*d,r),'inject':rand(n,n*d)}
            fw=rand(d,d); f=lambda m:F.linear(m,fw)
            yield f'hc_{seed}',h,(w,f),hc_ref,'hc_forward',False
            yield f'final_{seed}',h,(w,),lambda h,w:hc_ref(h,w,None,final=True),'hc_final',False
        elif name=='gdn':
            d,kh,vh,kd,vd,t=7,2,4,4,3,1+seed*3; x=rand(2,t,d).requires_grad_();c=2*kh*kd+vh*vd
            w={'qkv':rand(c,d),'z':rand(vh*vd,d),'a':rand(vh,d),'b':rand(vh,d),'conv':rand(c,1,3),
               'norm':1+rand(vd),'out':rand(d,vh*vd),'A_log':rand(vh),'dt_bias':rand(vh)}
            yield f'gdn_{seed}',x,(w,kh,vh,kd,vd),gdn_ref,'gdn_forward',True
        elif name=='qsa':
            d,qh,kvh,ih,hd,idim,t=8,4,2,2,4,6,1+3*seed; x=rand(2,t,d).requires_grad_()
            angles=torch.randn(2,t,1).repeat(1,1,2);cos,sin=angles.cos(),angles.sin()
            w={'q':rand(2*qh*hd,d),'k':rand(kvh*hd,d),'v':rand(kvh*hd,d),'o':rand(d,qh*hd),
               'q_norm':rand(hd),'k_norm':rand(hd),'index_qk':rand((ih+1)*idim,d),'index_q_norm':rand(idim),'index_k_norm':rand(idim)}
            yield f'qsa_{seed}',x,(w,cos,sin,qh,kvh,ih,2,2),qsa_ref,'qsa_forward',True
        elif name=='ple':
            n,d,t,heads,hd=4,5,7,2,3; h=rand(2,t,n,d).requires_grad_(); emb=4*hd
            ids=torch.tensor([[2,3,0,7,1,9,8],[0,1,6,2,3,0,4]]) if seed!=1 else torch.randint(1,10,(2,t))
            mult=torch.tensor([3,5,7]);primes=torch.tensor([11,13,17,19]);offsets=torch.tensor([0,11,24,41])
            w={'table':rand(60,hd),'key':rand(n*d,emb),'value':rand(d,emb),'norm_query':rand(n*d),
               'norm_key':rand(n*d),'norm_conv':rand(n*d),'conv':rand(n*d,1,3)}
            yield f'ple_{seed}',h,(ids,w,mult,primes,offsets,0,heads,3),ple_ref,'ple_forward',True
        elif name=='moe':
            d,e,i,si=6,5,4,3;x=rand(2,4,d).requires_grad_()
            w={'router':rand(e,d),'gate_up':rand(e,2*i,d),'down':rand(e,d,i),'shared_gate_up':rand(2*si,d),
               'shared_down':rand(d,si),'shared_gate':rand(1,d)}
            for normalize in (False,True):
                yield f'moe_{seed}_{normalize}',x,(w,2,normalize),moe_ref,'moe_forward',False
        else:raise ValueError(name)


def equal(a,b,index=False,unordered=False):
    if a.shape!=b.shape:return False,None
    if index:
        if unordered:a,b=a.sort(dim=-1).values,b.sort(dim=-1).values
        return bool(torch.equal(a,b)),0 if torch.equal(a,b) else None
    return bool(torch.allclose(a,b,atol=2e-5,rtol=2e-5)),float((a-b).abs().max().detach())


def grade(folder):
    result={};torch.set_num_threads(1)
    for name in ('hc','gdn','qsa','ple','moe'):
        path=folder/(name+'.py');module=load_candidate(path);records=[]
        for label,x,args,reference,entry,tuple_out in cases(name):
            checks={};errors={}
            expected=reference(x,*args);expected_y=expected[0] if tuple_out else expected
            try:
                got=getattr(module,entry)(x,*args);got_y=got[0] if tuple_out else got
                checks['output'],errors['output']=equal(got_y,expected_y)
                if tuple_out:
                    checks['state_or_indices'],errors['state_or_indices']=equal(got[1],expected[1],index=name in {'qsa','ple'},unordered=name=='qsa')
                g_expected=torch.autograd.grad(expected_y.square().sum(),x,retain_graph=True)[0]
                g_got=torch.autograd.grad(got_y.square().sum(),x,retain_graph=True)[0]
                checks['input_gradient'],errors['input_gradient']=equal(g_got,g_expected)
            except Exception as exc:
                checks['exception']=False;errors['exception']=str(exc)
            records.append({'case':label,'checks':checks,'max_abs_error':errors,'passed':all(checks.values())})
        result[name]={'cases':records,'passed':sum(r['passed'] for r in records),'total':len(records)}
    return {'scope':'Reduced unpadded mathematical forward; PLE EOS boundaries; both router normalization settings; input gradients and selected indices/state; supplied synthetic weights. No production kernels, checkpoint values, MTP or distributed execution.',
            'modules':result,'passed':sum(v['passed'] for v in result.values()),'total':sum(v['total'] for v in result.values())}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--candidate-dir',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();report=grade(args.candidate_dir);args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
    for name,stage in report['modules'].items():print(f'{name}: {stage["passed"]}/{stage["total"]}')
    print(f'{report["passed"]}/{report["total"]} reduced reference cases passed')


if __name__=='__main__':main()
