"""Reduced source-parity checks for newly reviewed mechanisms.

The pinned forward is extracted without importing model weights or hardware
kernels. The mathematical counterpart uses small CPU tensors. These are
source-parity checks; the existing independent image-only benchmark is separate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from llm_architecture_diagrams.benchmarks.blind import source_functions
from llm_architecture_diagrams.paths import ROOT
from llm_architecture_diagrams.registry.catalog import read_json


def oracle(slug,names=(),methods=None):
    evidence=read_json(ROOT/'data/models'/slug/'evidence.json')['source_snapshot']
    return source_functions(Path(evidence['path']).name,set(names),methods,sha256=evidence['sha256'])


def compare(actual, expected, x):
    torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-5)
    left=torch.autograd.grad(actual.square().mean(),x,retain_graph=True)[0]
    right=torch.autograd.grad(expected.square().mean(),x)[0]
    torch.testing.assert_close(left,right,atol=2e-6,rtol=2e-5)
    return {'output_shape':list(actual.shape),'max_abs_error':float((actual-expected).abs().max().detach()),
            'gradient_max_abs_error':float((left-right).abs().max().detach())}


def granite():
    forward=oracle('granite_4_1_30b',methods={('GraniteDecoderLayer','forward'):'forward'})['forward']
    x=torch.randn(2,3,8,requires_grad=True)
    norm=lambda v: v*torch.rsqrt(v.square().mean(-1,keepdim=True)+1e-5)
    p=torch.randn(8,8)*.2
    a=lambda v: torch.tanh(v@p)
    m=lambda v: F.silu(v@p)
    scale=.175
    layer=SimpleNamespace(input_layernorm=norm,post_attention_layernorm=norm,
        self_attn=lambda hidden_states,**kwargs:(a(hidden_states),None),mlp=m,residual_multiplier=scale)
    expected=x+scale*a(norm(x));expected=expected+scale*m(norm(expected))
    return compare(forward(layer,x),expected,x)


def seed():
    forward=oracle('seed_oss_36b',methods={('SeedOssMLP','forward'):'forward'})['forward']
    x=torch.randn(2,4,8,requires_grad=True)
    gate,up,down=(torch.nn.Linear(8,12,bias=False),torch.nn.Linear(8,12,bias=False),torch.nn.Linear(12,8,bias=False))
    layer=SimpleNamespace(gate_proj=gate,up_proj=up,down_proj=down,act_fn=F.silu,residual_dropout=.1,training=True)
    torch.manual_seed(412)
    actual=forward(layer,x)
    torch.manual_seed(412)
    expected=F.dropout(F.linear(F.silu(F.linear(x,gate.weight))*F.linear(x,up.weight),down.weight),p=.1,training=True)
    return compare(actual,expected,x)


def router(slug,kind):
    prefix='AfmoeTokenChoiceRouter' if kind=='trinity' else 'Cohere2MoeTopKRouter'
    forward=oracle(slug,methods={(prefix,'forward'):'forward'})['forward']
    x=torch.randn(2,3,6,requires_grad=True)
    gate=torch.nn.Linear(6,8,bias=False)
    if kind=='trinity':
        bias=torch.randn(8)*.1
        layer=SimpleNamespace(gate=gate,top_k=3,route_scale=2.448)
        _,actual,ids=forward(layer,x,bias)
        scores=F.linear(x.reshape(-1,6),gate.weight).sigmoid()
        expected_ids=(scores+bias).topk(3,dim=-1).indices
        selected=scores.gather(-1,expected_ids)
        expected=2.448*selected/(selected.sum(-1,keepdim=True)+1e-20)
    else:
        layer=SimpleNamespace(weight=gate.weight,top_k=3,expert_selection_fn='sigmoid',norm_topk_prob=True)
        _,actual,ids=forward(layer,x.reshape(-1,6))
        logits=F.linear(x.reshape(-1,6),gate.weight)
        selected,expected_ids=logits.topk(3,dim=-1)
        expected=selected.sigmoid()
        expected=expected/expected.sum(-1,keepdim=True)
    torch.testing.assert_close(ids,expected_ids)
    return compare(actual,expected,x)


def olmicro_delta():
    forward=oracle('olmicro_2_7b',{'l2norm','torch_recurrent_gated_delta_rule'})['torch_recurrent_gated_delta_rule']
    q=torch.randn(1,4,2,3,requires_grad=True)
    k=torch.randn_like(q);v=torch.randn(1,4,2,5)
    g=-F.softplus(torch.randn(1,4,2));beta=2*torch.sigmoid(torch.randn(1,4,2))
    initial=torch.randn(1,2,3,5)*.2
    actual,state=forward(q,k,v,g,beta,initial,True,True)
    current=initial
    outputs=[]
    for index in range(q.shape[1]):
        qt=q[:,index];kt=k[:,index]
        qt=qt/(qt.square().sum(-1,keepdim=True)+1e-6).sqrt()/q.shape[-1]**.5
        kt=kt/(kt.square().sum(-1,keepdim=True)+1e-6).sqrt()
        current=g[:,index,:,None,None].exp()*current
        delta=beta[:,index,:,None]*(v[:,index]-torch.einsum('bhk,bhkv->bhv',kt,current))
        current=current+torch.einsum('bhk,bhv->bhkv',kt,delta)
        outputs.append(torch.einsum('bhk,bhkv->bhv',qt,current))
    expected=torch.stack(outputs,1)
    torch.testing.assert_close(state,current,atol=2e-6,rtol=2e-5)
    result=compare(actual,expected,q)
    # A separately evaluated last decode token must match the sequence path.
    prefix,prefix_state=forward(q[:,:-1],k[:,:-1],v[:,:-1],g[:,:-1],beta[:,:-1],initial,True,True)
    last,decoded_state=forward(q[:,-1:],k[:,-1:],v[:,-1:],g[:,-1:],beta[:,-1:],prefix_state,True,True)
    torch.testing.assert_close(last,actual[:,-1:]);torch.testing.assert_close(decoded_state,state)
    result['cached_decode_state_matches']=True
    return result


def lfm():
    ns=oracle('lfm3_1_7b',methods={('Lfm3ShortConv','forward'):'forward',('Lfm3ShortConv','_conv'):'conv_ref'})
    ns.update(apply_mask_to_padding_states=lambda hidden_states,attention_mask:hidden_states,
              can_use_lfm3_conv=lambda *_:False)
    x=torch.randn(2,9,4,requires_grad=True)
    proj=torch.nn.Linear(4,12,bias=False);out=torch.nn.Linear(4,4,bias=False)
    conv=torch.nn.Conv1d(4,4,7,padding=6,groups=4,bias=False)
    layer=SimpleNamespace(in_proj=proj,out_proj=out,conv=conv,conv_kernel_size=7,layer_idx=0,bias=False)
    layer._conv=lambda value:ns['conv_ref'](layer,value)
    actual=ns['forward'](layer,x)
    b,c,z=F.linear(x,proj.weight).transpose(1,2).chunk(3,1)
    windows=F.pad(b*z,(6,0)).unfold(-1,7,1)
    expected=F.linear((c*torch.einsum('bdtk,dk->bdt',windows,conv.weight[:,0])).transpose(1,2),out.weight)
    result=compare(actual,expected,x)
    result['last_token_history']=6
    return result


def attention_math(q,k,v,scale):
    k=k.repeat_interleave(q.shape[1]//k.shape[1],dim=1)
    v=v.repeat_interleave(q.shape[1]//v.shape[1],dim=1)
    scores=(q@k.transpose(-1,-2))*scale
    causal=torch.ones(scores.shape[-2:],dtype=torch.bool).tril()
    probs=torch.softmax(scores.masked_fill(~causal,float('-inf')),dim=-1)
    return (probs@v).transpose(1,2)


def gemma(slug,prefix):
    ns=oracle(slug,{'rotate_half','apply_rotary_pos_emb'}, {(prefix+'TextAttention','forward'):'forward'})
    # The attention call receives the projected and transformed tensors from the
    # pinned class. A simple mathematical causal backend is supplied in both paths.
    backend=lambda module,q,k,v,attention_mask,**kw:(attention_math(q,k,v,kw['scaling']),None)
    ns.update(ALL_ATTENTION_FUNCTIONS=SimpleNamespace(get_interface=lambda *_:backend),eager_attention_forward=backend)
    x=torch.randn(1,5,8,requires_grad=True);qheads,kvheads,hd=4,2,4
    qproj=torch.nn.Linear(8,qheads*hd,bias=False);kproj=torch.nn.Linear(8,kvheads*hd,bias=False)
    oproj=torch.nn.Linear(qheads*hd,8,bias=False)
    qgain=torch.rand(hd)+.5;kgain=torch.rand(hd)+.5
    rms=lambda value,gain=1:value*torch.rsqrt(value.square().mean(-1,keepdim=True)+1e-6)*gain
    layer=SimpleNamespace(head_dim=hd,q_proj=qproj,k_proj=kproj,v_proj=None,o_proj=oproj,
        q_norm=lambda value:rms(value,qgain),k_norm=lambda value:rms(value,kgain),v_norm=rms,
        is_kv_shared_layer=False,store_full_length_kv=False,config=SimpleNamespace(_attn_implementation='eager'),
        training=False,scaling=1.,attention_dropout=0.,sliding_window=None,layer_idx=0)
    theta=torch.arange(5,dtype=x.dtype).view(1,5,1)*.17
    cos=theta.cos().expand(1,5,hd);sin=theta.sin().expand(1,5,hd)
    actual=ns['forward'](layer,x,(cos,sin),None,shared_kv_states={})[0]
    def rotate(value):
        left,right=value.chunk(2,-1)
        return value*cos.unsqueeze(2)+torch.cat([-right,left],-1)*sin.unsqueeze(2)
    q=rotate(rms(F.linear(x,qproj.weight).reshape(1,5,qheads,hd),qgain)).transpose(1,2)
    raw=F.linear(x,kproj.weight).reshape(1,5,kvheads,hd)
    k=rotate(rms(raw,kgain)).transpose(1,2)
    v=rms(raw).transpose(1,2)
    expected=F.linear(attention_math(q,k,v,1.).reshape(1,5,-1),oproj.weight)
    result=compare(actual,expected,x)
    result['separate_transformed_key_value']=not torch.allclose(k,v)
    assert result['separate_transformed_key_value']
    return result


def muse():
    ns=oracle('muse_glimmer',methods={('MuseGlimmerTextAttention','forward'):'forward'})
    backend=lambda module,q,k,v,attention_mask,**kw:(attention_math(q,k,v,kw['scaling']),None)
    ns.update(ALL_ATTENTION_FUNCTIONS=SimpleNamespace(get_interface=lambda *_:backend),eager_attention_forward=backend)
    x=torch.randn(1,5,8,requires_grad=True);qheads,kvheads,hd=4,2,4
    qproj,kproj,vproj,gate,oproj=(torch.nn.Linear(8,qheads*hd,bias=False),torch.nn.Linear(8,kvheads*hd,bias=False),
        torch.nn.Linear(8,kvheads*hd,bias=False),torch.nn.Linear(8,qheads*hd,bias=False),torch.nn.Linear(qheads*hd,8,bias=False))
    norm=lambda value:value*torch.rsqrt(value.square().mean(-1,keepdim=True)+1e-5)
    layer=SimpleNamespace(head_dim=hd,q_proj=qproj,k_proj=kproj,v_proj=vproj,gate_proj=gate,o_proj=oproj,
        qk_norm=norm,qk_scale_factor=3.87,config=SimpleNamespace(_attn_implementation='eager'),training=False,
        scaling=hd**-.5,attention_dropout=0.,sliding_window=None,layer_idx=0)
    actual=ns['forward'](layer,x,None,None)[0]
    q=norm(qproj(x).reshape(1,5,qheads,hd).transpose(1,2))*3.87
    k=norm(kproj(x).reshape(1,5,kvheads,hd).transpose(1,2))
    v=vproj(x).reshape(1,5,kvheads,hd).transpose(1,2)
    expected=oproj(attention_math(q,k,v,hd**-.5).reshape(1,5,-1)*gate(x).sigmoid())
    return compare(actual,expected,x)


CHECKS={
    'granite_4_1_30b':granite,'seed_oss_36b':seed,'trinity_large':lambda:router('trinity_large','trinity'),
    'command_a_plus':lambda:router('command_a_plus','cohere'),'olmicro_2_7b':olmicro_delta,'lfm3_1_7b':lfm,
    'gemma4_31b':lambda:gemma('gemma4_31b','Gemma4'),'gemma4_12b':lambda:gemma('gemma4_12b','Gemma4Unified'),
    'muse_glimmer':muse,
}


def run(output):
    torch.set_num_threads(1)
    from llm_architecture_diagrams.evidence.architecture import benchmark_binding
    results={}
    for slug,check in CHECKS.items():
        torch.manual_seed(39)
        snapshot=read_json(ROOT/'data/models'/slug/'evidence.json')['source_snapshot']
        try:
            result=check()
            results[slug]={'passed':True,'source_sha256':snapshot['sha256'],**result}
        except Exception as error:
            results[slug]={'passed':False,'source_sha256':snapshot['sha256'],'error':f'{type(error).__name__}: {error}'}
        results[slug]['binding']=benchmark_binding(slug,ROOT)
        print(slug,results[slug]['passed'],results[slug].get('error',''),flush=True)
    report={'benchmark_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'scope':'Reduced mathematical source-parity, input gradients and selected cached state checks. Source was read; no independent image-only or hardware-kernel claim.',
            'torch':torch.__version__,'models':results,'passed':sum(item['passed'] for item in results.values()),'total':len(results)}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'output/expanded_reference.json')
    report=run(parser.parse_args().output)
    if report['passed']!=report['total']:
        raise SystemExit(1)
