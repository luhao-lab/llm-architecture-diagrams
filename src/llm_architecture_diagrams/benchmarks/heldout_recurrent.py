"""Frozen-image reconstruction of depth recurrence and hybrid model operators."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from llm_architecture_diagrams.benchmarks.blind import source_functions
from llm_architecture_diagrams.benchmarks.expanded import oracle
from llm_architecture_diagrams.benchmarks.heldout_expanded import candidate
from llm_architecture_diagrams.benchmarks.heldout_sharing import compare_tensors
from llm_architecture_diagrams.evidence.architecture import benchmark_binding
from llm_architecture_diagrams.paths import BENCHMARKS, ROOT

COHORT = BENCHMARKS/'diagram_to_code/recurrent'


def linear(weight):
    m=torch.nn.Linear(weight.shape[-1],weight.shape[0],bias=False)
    m.weight=torch.nn.Parameter(weight,requires_grad=False)
    return m


def gate_case(forward,case):
    b,t,d,r=case['dims'];eps=1e-6
    x=(torch.randn(b,t,d)*case['scale']).requires_grad_();msg=torch.randn_like(x).requires_grad_()
    wd=torch.randn(r,2*d)*.4;wf=torch.randn(d,r)*case['gate_scale'];wg=torch.randn(d,r)*case['gate_scale']
    ns=oracle('inkling_2_mini',methods={('Inkling2LoopMessageGate','forward'):'gate',('Inkling2LoopUnweightedRMSNorm','forward'):'norm'})
    norm=lambda y:ns['norm'](SimpleNamespace(variance_epsilon=eps),y)
    layer=SimpleNamespace(norm=norm,down_proj=linear(wd),forget_gate_proj=linear(wf),message_gate_proj=linear(wg))
    expected=ns['gate'](layer,x,msg)
    return compare_tensors(forward(x,msg,wd,wf,wg,eps),expected,(x,msg))


def residual_case(forward,case):
    b,t,m,d,q=case['dims'];slug=case.get('model','inkling_2_mini');prefix='Inkling2Loop' if slug.endswith('mini') else 'Inkling2'
    bank=torch.randn(b,t,m,d).requires_grad_();partial=(torch.randn(b,t,d)*case['scale']).requires_grad_();query=(torch.randn(q,d)*.4).requires_grad_();eps=1e-6
    ns=oracle(slug,{'repeat_kv','eager_attention_forward'},{(prefix+'BlockAttentionResidual','forward'):'read',(prefix+'UnweightedRMSNorm','forward'):'norm'})
    ns['ALL_ATTENTION_FUNCTIONS']=SimpleNamespace(get_interface=lambda *_:ns['eager_attention_forward'])
    layer=SimpleNamespace(norm=lambda y:ns['norm'](SimpleNamespace(variance_epsilon=eps),y),query=query.squeeze(0) if q==1 else query,
                   config=SimpleNamespace(_attn_implementation='eager'),num_key_value_groups=1,training=False)
    expected=torch.stack(ns['read'](layer,bank,partial),dim=-2)
    return compare_tensors(forward(bank,partial,query,eps),expected,((partial,query) if m==0 else (bank,partial,query)))


def loop_case(forward,case):
    b,t,d,total,start,end,passes,block=case['dims'];x=torch.randn(b,t,d,requires_grad=True)
    slots=[]
    def layer_fn(index,hidden,bank,messages,slot):
        result=hidden*(.55+.025*index)+bank.sum(-2)*.03
        if messages is not None:result=result+messages.sum(-2)*.07
        return result
    def message_fn(previous_bank,previous_partial,index):
        return (previous_bank.sum(-2)+previous_partial).unsqueeze(-2)*torch.arange(1,5,dtype=x.dtype).view(1,1,4,1)*(.02+.005*index)
    def final_fn(bank,partial):return partial+bank.sum(-2)*.1
    class Layer:
        def __init__(self,index):
            self.index=index;self.is_block_boundary=index%block==0;self.attention_type='sliding_attention'
        def __call__(self,hidden,bank,messages=None,cache_offset=0,**kwargs):
            slot=self.index+cache_offset;slots.append(slot)
            return layer_fn(self.index,hidden,bank,messages,slot)
    ns=oracle('inkling_2_mini',methods={('Inkling2LoopTextModel','forward'):'model'})
    ns.update(copy=copy,get_relative_distance=lambda *a,**kw:None,MoeModelOutputWithPast=SimpleNamespace)
    cache=SimpleNamespace(layers=list(range(total)))
    cfg=SimpleNamespace(num_hidden_layers=total,loop_layer_index_start=start,loop_layer_index_end=end,loop_num_passes=passes)
    model=SimpleNamespace(config=cfg,layers=[Layer(i) for i in range(total)],message_input=message_fn,
                          final_input=lambda bank,partial:(final_fn(bank,partial),),norm=lambda x:x)
    expected=ns['model'](model,inputs_embeds=x,position_ids=torch.arange(t)[None],cache=cache,
                 attention_mask={'sliding_attention':None,'linear_attention':None,'full_attention':None}).last_hidden_state
    actual=forward(x,start,end,total,passes,block,layer_fn,message_fn,final_fn)
    return compare_tensors(actual,(expected,torch.tensor(slots,dtype=torch.int64)),(x,))


def kda_case(forward,case):
    b,t,h,hd,vd=case['dims'];q=(torch.randn(b,t,h,hd)*case['scale']).requires_grad_();k=(torch.randn_like(q)*case['scale']).requires_grad_()
    v=torch.randn(b,t,h,vd,requires_grad=True);f=torch.randn(b,t,h,hd,requires_grad=True);beta=torch.randn(b,t,h,requires_grad=True)
    a=torch.randn(h)*.2;dt=torch.randn(h*hd)*.2;initial=torch.randn(b,h,hd,vd)*.1 if case['initial'] else None;lower=-5.
    ns=oracle('glm_5_3_flash',{'l2norm','recurrent_kimi_delta_attention'},{('Glm5NextTextForgetGate','forward'):'forget'})
    layer=SimpleNamespace(head_dim=hd,num_heads=h,dt_bias=dt,A_log=a,safe_gate_lower_bound=lower,f_a_proj=lambda x:x,f_b_proj=lambda x:f.reshape(b,t,h*hd))
    g=ns['forget'](layer,torch.zeros(b,t,hd));expected=ns['recurrent_kimi_delta_attention'](q,k,v,g,beta.sigmoid(),initial,True,True)
    actual=forward(q,k,v,f,beta,a,dt,initial,lower)
    result=compare_tensors(actual,expected,(q,k,v,f,beta))
    if t>1:
        prefix,state=forward(q[:,:-1],k[:,:-1],v[:,:-1],f[:,:-1],beta[:,:-1],a,dt,initial,lower)
        last,state=forward(q[:,-1:],k[:,-1:],v[:,-1:],f[:,-1:],beta[:,-1:],a,dt,state,lower)
        torch.testing.assert_close(torch.cat([prefix,last],1),expected[0],atol=5e-6,rtol=5e-5)
        torch.testing.assert_close(state,expected[1],atol=5e-6,rtol=5e-5)
    return result


def mhc_case(forward,case):
    b,t,h,d,n_iters=case['dims'];eps=1e-6;norm_eps=1e-5
    x=(torch.randn(b,t,h,d)*case['scale']).requires_grad_();size=(2+h)*h
    w=torch.randn(size,h*d)*.2;base=torch.randn(size)*.3;scale=torch.rand(3)*.7;core_weight=torch.randn(d,d)*.3
    def core(y):return torch.tanh(F.linear(y,core_weight))
    ns=oracle('glm_5_3_flash',methods={('Glm5NextTextHyperConnection','forward'):'hc',('Glm5NextTextUnweightedRMSNorm','forward'):'norm'})
    layer=SimpleNamespace(hc_mult=h,hc_sinkhorn_iters=n_iters,hc_eps=eps,fn=w,base=base,scale=scale,
                            input_norm=lambda y:ns['norm'](SimpleNamespace(variance_epsilon=norm_eps),y))
    post,comb,collapsed=ns['hc'](layer,x)
    result=post.to(x.dtype).unsqueeze(-1)*core(collapsed).unsqueeze(-2)+torch.matmul(comb.to(x.dtype).transpose(-1,-2),x)
    return compare_tensors(forward(x,w,base,scale,n_iters,eps,norm_eps,core),(collapsed,post,comb,result),(x,))


def index_case(forward,case):
    b,t,h,hd=case['dims'];g=case['group'];budget=case['budget'];ape=torch.randn(g,hd)*.3
    ns=oracle('glm_5_3_flash',{'prepare_compression_groups','select_compression_indices','select_topk_indices'},{('Glm5NextTextIndexer','forward'):'index'})
    cache_record=next(x for x in json.loads((ROOT/'data/models/glm_5_3_flash/evidence.json').read_text())['supplemental_snapshots'] if x['path'].endswith('cache_utils.py'))
    cache_update=source_functions('cache_utils.py',set(),{('DynamicCompressedLayer','update_compressed_states'):'update'},sha256=cache_record['sha256'])['update']
    class Cache:
        record_past=False
        def __init__(self):self.compressed_states={};self.compression_tails={}
        def get_compression_tail(self,*a):return self.compression_tails.get('indexer')
        def update_compressed_states(self,states,*args,**kwargs):
            _,counts,length=args
            return cache_update(self,states,counts,length,**kwargs)
    cache=Cache()
    class Weights:
        weight=torch.empty(1)
        def __init__(self,value):self.value=value
        def __call__(self,x):return self.value
    def inputs(length):return (torch.randn(b,length,h,hd),torch.randn(b,length,hd),torch.randn(b,length,hd),torch.randn(b,length,h))
    def reference(q,k,gates,w,counts):
        length=q.shape[1]
        layer=SimpleNamespace(index_kpool=g,index_kpool_always_select_tail=True,layer_idx=0,n_heads=h,head_dim=hd,index_topk=budget,
            wq_b=lambda x:q.reshape(b,length,h*hd),wk=lambda x:k,k_norm=lambda x:x,index_kpool_compress_gate=torch.eye(hd),
            index_kpool_compress_ape=ape,softmax_scale=hd**-.5,weights_proj=Weights(w))
        return ns['index'](layer,gates,torch.zeros(b,length,hd),counts,cache)
    prior_bank=prior_tail=None
    if case.get('prefix'):
        prefix=case['prefix'];p=inputs(prefix);reference(*p,torch.arange(prefix+1)[None].expand(b,-1))
        prior_bank=cache.compressed_states['indexer'].clone();prior_tail=cache.compression_tails['indexer'].clone()
    q,k,gates,w=inputs(t)
    counts=torch.tensor(case['counts'],dtype=torch.long)
    if not case.get('packed'):counts=counts[None].expand(b,-1).contiguous()
    expected=reference(q,k,gates,w,counts)
    actual,bank,tail=forward(q,k,gates,ape,w,counts,budget,g,prior_bank,prior_tail)
    # Only completed group keys are visible and the raw tail must be retained.
    complete=int(counts[..., -1].max())//g
    return compare_tensors((actual,bank[:,:complete],tail),(expected,cache.compressed_states['indexer'][:,:complete],cache.compression_tails['indexer']))


RUNNERS={'message_gate':gate_case,'attnres':residual_case,'loop':loop_case,'kda':kda_case,'mhc':mhc_case,'compressed_indexer':index_case}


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
    report={'scope':'Frozen-image CPU reconstructions against pinned source methods; outputs, discrete IDs, states and applicable gradients.',
            'torch':torch.__version__,'oracle_sha256':protocol['oracle_sha256'],'protocol_sha256':sha(COHORT/'protocol.json'),
            'bindings':bindings,'candidate_sha256':hashes,'cases':results,'passed':sum(c['passed'] for c in results),'total':len(results)}
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2)+'\n');return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'output/heldout_recurrent.json')
    report=run(p.parse_args().output)
    if report['passed']!=report['total']:raise SystemExit(1)
