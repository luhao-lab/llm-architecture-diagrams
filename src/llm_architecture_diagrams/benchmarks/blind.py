"""Reproduce independent, image-only reconstructions against reviewed source snapshots.

The reduced contracts use random CPU tensors. The source oracle runs the relevant
pure PyTorch functions directly from the pinned snapshots, without model weights
or optional fused kernels. Projection/RoPE are supplied inputs for the attention
and indexer tests; the Mamba test starts after convolution.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from llm_architecture_diagrams.paths import ROOT, BENCHMARKS, source_snapshot
SOURCE_REVISION='ec9fd15da16b732438520fad3acdf891c33ea282'


def source_functions(file, names, methods=None, *, sha256=None):
    """Extract pure fallback functions/methods, dropping optional kernel decorators."""
    tree=ast.parse(source_snapshot(file,sha256=sha256).read_text())
    functions=[]
    for node in tree.body:
        if isinstance(node,ast.FunctionDef) and node.name in names:
            node.decorator_list=[]
            functions.append(node)
        if isinstance(node,ast.ClassDef):
            for method in node.body:
                key=(node.name,getattr(method,'name',None))
                if methods and key in methods:
                    method.name=methods[key];method.decorator_list=[]
                    functions.append(method)
    namespace={'torch':torch,'nn':torch.nn,'F':F}
    for fn in functions:
        fn.returns=None
        for arg in ast.walk(fn.args):
            if isinstance(arg,ast.arg):arg.annotation=None
    exec(compile(ast.Module(body=functions,type_ignores=[]),file,'exec'),namespace)
    return namespace


def candidate(path, name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.forward


def sink_reference(q,k,v,sink,mask,scale):
    fn=source_functions('modeling_gpt_oss.py',{'repeat_kv','eager_attention_forward'})['eager_attention_forward']
    module=SimpleNamespace(num_key_value_groups=q.shape[1]//k.shape[1],sinks=sink,training=False)
    return fn(module,q,k,v,mask,scale)[0]


def indexer_scores(q,k,weights,valid_mask):
    scores=F.relu(torch.matmul(q.float(),k.transpose(-1,-2).float().unsqueeze(1))*q.shape[-1]**-.5)
    weights=weights.float()*q.shape[-2]**-.5
    return torch.matmul(weights.unsqueeze(-2),scores).squeeze(-2).masked_fill(~valid_mask,float('-inf'))


def indexer_reference(q,k,weights,valid_mask,topk):
    select=source_functions('modeling_deepseek_v32.py',{'select_topk_indices'})['select_topk_indices']
    scores=indexer_scores(q,k,weights,valid_mask)
    indices=select(scores,topk)
    return F.pad(indices,(0,topk-indices.shape[-1]),value=-1)


def router_reference(x,router_w,correction,gate,up,down,shared_gate,shared_up,shared_down,topk,scale):
    fn=source_functions('modeling_glm_moe_dsa.py',set(),{
        ('GlmMoeDsaTopkRouter','forward'):'router',('GlmMoeDsaExperts','forward'):'experts'})
    e,d=router_w.shape
    router=SimpleNamespace(hidden_dim=d,weight=router_w,e_score_correction_bias=correction,
                           num_group=1,num_experts=e,topk_group=1,top_k=topk,
                           norm_topk_prob=True,routed_scaling_factor=scale)
    _,weights,indices=fn['router'](router,x)
    expert=SimpleNamespace(num_experts=e,gate_up_proj=torch.cat((gate,up),dim=1),down_proj=down,act_fn=F.silu)
    routed=fn['experts'](expert,x.reshape(-1,d),indices,weights).reshape_as(x)
    shared=F.linear(F.silu(F.linear(x,shared_gate))*F.linear(x,shared_up),shared_down)
    return routed+shared,indices.reshape(*x.shape[:-1],topk),weights.reshape(*x.shape[:-1],topk)


def mamba_reference(x,b,c,dt,a_log,skip,dt_bias,z,norm_weight,initial_state,eps):
    fn=source_functions('modeling_nemotron_h.py',{'pad_tensor_by_size','reshape_into_chunks','segment_sum','mamba2_chunk_scan'},
                        {('NemotronHRMSNormGated','forward'):'norm'})
    y,state=fn['mamba2_chunk_scan'](x,dt,-a_log.exp(),b,c,chunk_size=4,D=skip,dt_bias=dt_bias,
                                  initial_states=initial_state,dt_softplus=True,return_final_states=True)
    channels=x.shape[-2]*x.shape[-1]
    norm=SimpleNamespace(group_size=channels//b.shape[2],variance_epsilon=eps,weight=norm_weight)
    return fn['norm'](norm,y.reshape(*y.shape[:2],channels),z.reshape(*z.shape[:2],channels)).reshape_as(x),state


def tensor_comparison(actual, expected, tolerance=2e-5):
    if actual.shape!=expected.shape:
        return False,None
    if not actual.is_floating_point():
        return bool(torch.equal(actual,expected)),None
    error=(actual-expected).abs().max().item()
    return bool(torch.allclose(actual,expected,atol=tolerance,rtol=tolerance)),error if torch.isfinite(torch.tensor(error)) else None


def ordered_router(result):
    output,ids,weights=result
    ids,order=ids.sort(dim=-1)
    return output,ids,weights.gather(-1,order)


def indexer_equivalent(actual, expected, args):
    """Top-k ties may select different physical indices with identical scores."""
    if actual.shape!=expected.shape or actual.is_floating_point():
        return False,None
    scores=indexer_scores(*args[:4]);length=scores.shape[-1]
    if not bool(((actual>=-1)&(actual<length)).all()):
        return False,None
    actual=actual.long();expected=expected.long()
    ordered=actual.sort(dim=-1).values
    if bool(((ordered[...,1:]==ordered[...,:-1])&(ordered[...,1:]>=0)).any()):
        return False,None
    if not bool((args[3].gather(-1,actual.clamp_min(0))|(actual<0)).all()):
        return False,None
    selected=scores.gather(-1,actual.clamp_min(0)).masked_fill(actual<0,float('-inf')).sort(dim=-1).values
    reference=scores.gather(-1,expected.clamp_min(0)).masked_fill(expected<0,float('-inf')).sort(dim=-1).values
    return bool(torch.allclose(selected,reference,atol=2e-5,rtol=2e-5)),None


def evaluate_case(name, fn, reference, args, differentiable):
    def run(call):
        inputs=[a.detach().clone().requires_grad_(i in differentiable) if isinstance(a,torch.Tensor) else a
                for i,a in enumerate(args)]
        outputs=call(*inputs)
        if name=='router':outputs=ordered_router(outputs)
        if isinstance(outputs,torch.Tensor):outputs=(outputs,)
        gradients=()
        if differentiable:
            loss=sum(o.square().mean() for o in outputs if o.is_floating_point())
            gradients=torch.autograd.grad(loss,[inputs[i] for i in differentiable],allow_unused=True)
        return outputs,gradients
    try:
        expected,grad_expected=run(reference)
        actual,grad_actual=run(fn)
        output_checks=[indexer_equivalent(a,b,args) if name=='indexer' else tensor_comparison(a,b) for a,b in zip(actual,expected)]
        gradient_checks=[tensor_comparison(a,b) if a is not None and b is not None else (a is b,None)
                         for a,b in zip(grad_actual,grad_expected)]
        checks={'output':len(actual)==len(expected) and all(a for a,_ in output_checks),
                'gradient':len(grad_actual)==len(grad_expected) and all(a for a,_ in gradient_checks)}
        return {'passed':all(checks.values()),'checks':checks,
                'max_abs_error':{'output':[error for _,error in output_checks],'gradient':[error for _,error in gradient_checks]}}
    except Exception as exc:
        return {'passed':False,'error':f'{type(exc).__name__}: {exc}'}


def cases():
    random=torch.randn
    for case,b,t,s,h,kv in [('full',1,4,4,4,2),('cached',2,2,7,6,2),('masked',1,2,3,4,1),('unmasked',1,3,5,4,2)]:
        mask=torch.zeros(b,1,t,s).masked_fill(torch.arange(s)[None,None,None,:]>torch.arange(s-t,s)[None,None,:,None],-torch.inf)
        if case=='cached':mask.masked_fill_(torch.arange(s)[None,None,None,:]<torch.arange(s-t,s)[None,None,:,None]-2,-torch.inf)
        if case=='masked':mask[:,:,-1,:]=float('-inf')
        if case=='unmasked':mask=None
        yield 'sink',case,(random(b,h,t,4),random(b,kv,s,4),random(b,kv,s,4),random(h),mask,.5),(0,1,2,3)
    for case,b,t,s,k in [('causal',1,5,5,3),('cached',2,2,9,4),('short',1,2,2,5),('empty',1,2,5,3)]:
        mask=(torch.arange(s)[None,None,:]<=torch.arange(s-t,s)[None,:,None]).expand(b,-1,-1).clone()
        if case=='empty':mask[:,-1]=False
        yield 'indexer',case,(random(b,t,3,4),random(b,s,4),random(b,t,3),mask,k),()
    for case,b,t,d,e,i,k in [('normal',2,3,5,6,4,2),('single',1,1,4,4,3,1),('larger',1,4,6,8,5,3),('tiny_scores',1,1,4,4,3,2)]:
        x=random(b,t,d);router=random(e,d);bias=random(e)
        if case=='tiny_scores':x=torch.ones(b,t,d);router=torch.full((e,d),-25.)
        args=(x,router,bias,random(e,i,d),random(e,i,d),random(e,d,i),random(i,d),random(i,d),random(d,i),k,2.5)
        yield 'router',case,args,(0,1,3,4,5,6,7,8)
    for case,b,t,h,d,g,n in [('zero',1,4,4,3,2,5),('cached',2,1,4,3,2,5),('multi_chunk',1,7,6,2,3,4),('one_group',1,3,4,3,1,5)]:
        state=None if case=='zero' else random(b,h,d,n)
        args=(random(b,t,h,d),random(b,t,g,n),random(b,t,g,n),random(b,t,h),random(h),random(h),random(h),random(b,t,h,d),random(h*d),state,1e-6)
        yield 'mamba',case,args,tuple(range(10 if state is not None else 9))


def benchmark(directory, router_candidate=None):
    torch.manual_seed(20261204)
    torch.set_num_threads(1)
    references={'sink':sink_reference,'indexer':indexer_reference,'router':router_reference,'mamba':mamba_reference}
    results={name:[] for name in references}
    paths={name:directory/(name+'.py') for name in references}
    if router_candidate:
        paths['router']=router_candidate
    functions={name:candidate(paths[name],name) for name in references}
    for name,label,args,differentiable in cases():
        result=evaluate_case(name,functions[name],references[name],args,differentiable)
        results[name].append({'case':label,**result})
    return {'scope':'Independent image-only reduced FP32 cases, using pinned PyTorch fallback math. No production weights, fused kernels, packed sequences or full checkpoint equivalence.',
            'source_revision':SOURCE_REVISION,'torch':torch.__version__,
            'mechanisms':{name:{'passed':sum(c['passed'] for c in items),'total':len(items),'cases':items,
                                'candidate_sha256':hashlib.sha256(paths[name].read_bytes()).hexdigest()}
                          for name,items in results.items()},
            'passed':sum(c['passed'] for items in results.values() for c in items),'total':sum(map(len,results.values()))}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate-dir',type=Path,default=BENCHMARKS/'diagram_to_code/cross_family/round1')
    parser.add_argument('--router-candidate',type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'output/blind_multifamily.json')
    args=parser.parse_args();report=benchmark(args.candidate_dir,args.router_candidate)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(f"{report['passed']}/{report['total']} reduced cases passed")
