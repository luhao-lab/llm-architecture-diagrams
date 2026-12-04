"""Frozen image-only mechanism reconstruction tests against pinned forward code."""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from llm_architecture_diagrams.benchmarks.expanded import oracle, attention_math
from llm_architecture_diagrams.paths import BENCHMARKS, ROOT

COHORT=BENCHMARKS/'diagram_to_code/expanded'


def candidate(directory,key):
    path=directory/(key+'.py')
    spec=importlib.util.spec_from_file_location(key,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.forward


def comparison(actual,expected,inputs):
    if not isinstance(actual,(tuple,list)) or len(actual)!=len(expected):
        raise AssertionError('Return tuple differs from protocol')
    for left,right in zip(actual,expected):
        torch.testing.assert_close(left,right,atol=5e-6,rtol=5e-5)
    actual_loss=sum(item.square().mean() for item in actual)
    expected_loss=sum(item.square().mean() for item in expected)
    actual_grad=torch.autograd.grad(actual_loss,inputs,retain_graph=True)
    expected_grad=torch.autograd.grad(expected_loss,inputs)
    for left,right in zip(actual_grad,expected_grad):
        torch.testing.assert_close(left,right,atol=5e-6,rtol=5e-5)
    return {'max_abs_error':max(float((left-right).abs().max().detach()) for left,right in zip(actual,expected)),
            'gradient_max_abs_error':max(float((left-right).abs().max().detach()) for left,right in zip(actual_grad,expected_grad))}


def delta_case(forward,case):
    source=oracle('olmicro_2_7b',{'l2norm','torch_recurrent_gated_delta_rule'})['torch_recurrent_gated_delta_rule']
    batch,tokens,heads,kdim,vdim=case['dims']
    q=torch.randn(batch,tokens,heads,kdim)*(1e-6 if case['near_zero'] else 1.)
    q.requires_grad_()
    k=torch.randn_like(q)*(1e-6 if case['near_zero'] else 1.)
    v=torch.randn(batch,tokens,heads,vdim)
    g=-F.softplus(torch.randn(batch,tokens,heads));b=torch.randn(batch,tokens,heads)
    initial=torch.randn(batch,heads,kdim,vdim)*.2 if case['initial'] else None
    expected=source(q,k,v,g,2*b.sigmoid(),initial,True,True)
    actual=forward(q,k,v,g,b,initial)
    result=comparison(actual,expected,(q,))
    if tokens>1:
        prefix,history=forward(q[:,:-1],k[:,:-1],v[:,:-1],g[:,:-1],b[:,:-1],initial)
        last,state=forward(q[:,-1:],k[:,-1:],v[:,-1:],g[:,-1:],b[:,-1:],history)
        torch.testing.assert_close(torch.cat([prefix,last],1),expected[0],atol=5e-6,rtol=5e-5)
        torch.testing.assert_close(state,expected[1],atol=5e-6,rtol=5e-5)
    return result


def conv_case(forward,case):
    batch,tokens,d,kernel=case['dims']
    x=torch.randn(batch,tokens,d,requires_grad=True)
    wp=torch.randn(3*d,d)*.2; wc=torch.randn(d,1,kernel)*.2; wo=torch.randn(d,d)*.2
    ns=oracle('lfm3_1_7b',methods={('Lfm3ShortConv','forward'):'forward',('Lfm3ShortConv','_conv'):'conv_ref'})
    ns.update(apply_mask_to_padding_states=lambda hidden_states,attention_mask:hidden_states,
              can_use_lfm3_conv=lambda *_:False)
    def conv(value):
        return F.conv1d(value,wc,padding=kernel-1,groups=d)[...,:value.shape[-1]]
    layer=SimpleNamespace(in_proj=lambda value:F.linear(value,wp),out_proj=lambda value:F.linear(value,wo),
        conv_kernel_size=kernel,layer_idx=0,conv=SimpleNamespace(weight=wc),bias=False,_conv=conv)
    expected=ns['forward'](layer,x)
    B,C,z=F.linear(x,wp).transpose(1,2).chunk(3,1)
    expected_history=F.pad(B*z,(kernel-1,0))[...,-(kernel-1):]
    actual=forward(x,wp,wc,wo,None)
    result=comparison(actual,(expected,expected_history),(x,))
    if tokens>1:
        prefix,history=forward(x[:,:-1],wp,wc,wo,None)
        tail,state=forward(x[:,-1:],wp,wc,wo,history)
        torch.testing.assert_close(torch.cat([prefix,tail],1),expected,atol=5e-6,rtol=5e-5)
        torch.testing.assert_close(state,expected_history,atol=5e-6,rtol=5e-5)
    return result


def gemma_case(forward,case):
    batch,tokens,d,qheads,kvheads,hd=case['dims']
    x=torch.randn(batch,tokens,d,requires_grad=True)
    wq=torch.randn(qheads*hd,d)*.2;wk=torch.randn(kvheads*hd,d)*.2;wo=torch.randn(d,qheads*hd)*.2
    qgain=torch.rand(hd)+.5;kgain=torch.rand(hd)+.5
    ns=oracle('gemma4_31b',{'rotate_half','apply_rotary_pos_emb'},{('Gemma4TextAttention','forward'):'forward'})
    captured={}
    def backend(module,q,k,v,mask,**kw):
        captured['key'],captured['value']=k,v
        return attention_math(q,k,v,kw['scaling']),None
    ns.update(ALL_ATTENTION_FUNCTIONS=SimpleNamespace(get_interface=lambda *_:backend),eager_attention_forward=backend)
    rms=lambda value,gain=1:value*torch.rsqrt(value.square().mean(-1,keepdim=True)+1e-6)*gain
    layer=SimpleNamespace(head_dim=hd,q_proj=lambda x:F.linear(x,wq),k_proj=lambda x:F.linear(x,wk),v_proj=None,
        o_proj=lambda x:F.linear(x,wo),q_norm=lambda v:rms(v,qgain),k_norm=lambda v:rms(v,kgain),v_norm=rms,
        is_kv_shared_layer=False,store_full_length_kv=False,config=SimpleNamespace(_attn_implementation='eager'),
        training=False,scaling=1.,attention_dropout=0.,sliding_window=None,layer_idx=0)
    theta=torch.arange(tokens,dtype=x.dtype).reshape(1,tokens,1).expand(batch,tokens,hd)*.21
    if case['partial']:
        theta=theta.clone();theta[...,hd//2:]=0.
    cos,sin=theta.cos(),theta.sin()
    y=ns['forward'](layer,x,(cos,sin),None,shared_kv_states={})[0]
    expected=(y,captured['key'],captured['value'])
    actual=forward(x,wq,wk,wo,qgain,kgain,cos,sin)
    return comparison(actual,expected,(x,))


RUNNERS={'olmicro_delta':delta_case,'lfm3_conv':conv_case,'gemma_global':gemma_case}


def run(output,directory=COHORT/'candidates'):
    protocol=json.loads((COHORT/'protocol.json').read_text())
    results=[]
    for key,entry in protocol['cases'].items():
        img=COHORT/'images'/entry['image']
        if hashlib.sha256(img.read_bytes()).hexdigest()!=entry['image_sha256']:
            raise ValueError(f'{key}: frozen diagram digest mismatch')
        fn=candidate(directory,key)
        for case in entry['tests']:
            torch.manual_seed(case['seed'])
            try:
                row={'passed':True,**RUNNERS[key](fn,case)}
            except Exception as error:
                row={'passed':False,'error':f'{type(error).__name__}: {error}'}
            results.append({'mechanism':key,'case':case['label'],**row})
            print(key,case['label'],row['passed'],flush=True)
    report={'scope':'Clean-room candidate implementations received only a frozen mechanism image and tensor interface. Pinned-source reduced CPU output, gradient and applicable decode-state checks.',
            'torch':torch.__version__,'cases':results,'passed':sum(r['passed'] for r in results),'total':len(results)}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'output/heldout_expanded.json')
    p.add_argument('--candidate-dir',type=Path,default=COHORT/'candidates')
    a=p.parse_args();torch.set_num_threads(1)
    r=run(a.output,a.candidate_dir)
    if r['passed']!=r['total']:raise SystemExit(1)
