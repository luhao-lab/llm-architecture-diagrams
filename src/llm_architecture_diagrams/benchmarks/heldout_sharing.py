"""Frozen-image reconstruction of layer embeddings, shared caches and sparse indexers."""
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
from llm_architecture_diagrams.evidence.architecture import benchmark_binding
from llm_architecture_diagrams.paths import BENCHMARKS, ROOT

COHORT=BENCHMARKS/'diagram_to_code/sharing'


def rms(x,gain,eps):
    return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+eps)*gain


def compare_tensors(actual,expected,inputs=()):
    if not isinstance(actual,(tuple,list)):
        actual=(actual,)
    if not isinstance(expected,(tuple,list)):
        expected=(expected,)
    if len(actual)!=len(expected):
        raise AssertionError('Output arity differs')
    for a,b in zip(actual,expected):
        torch.testing.assert_close(a,b,atol=5e-6,rtol=5e-5)
    error=max(float((a-b).abs().max().detach()) for a,b in zip(actual,expected))
    result={'max_abs_error':error}
    if inputs:
        aloss=sum(x.square().mean() for x in actual if x.is_floating_point())
        bloss=sum(x.square().mean() for x in expected if x.is_floating_point())
        ga=torch.autograd.grad(aloss,inputs,retain_graph=True)
        gb=torch.autograd.grad(bloss,inputs)
        for a,b in zip(ga,gb):
            torch.testing.assert_close(a,b,atol=5e-6,rtol=5e-5)
        result['gradient_max_abs_error']=max(float((a-b).abs().max().detach()) for a,b in zip(ga,gb))
    return result


def gemma_ple_case(forward,case):
    b,t,d,l,p=case['dims'];i=case['layer']
    embed=torch.randn(b,t,d,requires_grad=True)
    x=torch.randn(b,t,d,requires_grad=True)
    bank=torch.randn(b,t,l,p)*.6 if case['token'] else None
    w=torch.randn(l*p,d)*.3;gain=torch.rand(p)+.4
    gate=torch.randn(p,d)*.3;restore=torch.randn(d,p)*.3;post_gain=torch.rand(d)+.4
    eps=1e-6
    ns=oracle('gemma4_e4b',methods={('Gemma4TextModel','project_per_layer_inputs'):'project',
                                   ('Gemma4TextDecoderLayer','forward'):'layer'})
    model=SimpleNamespace(hidden_size_per_layer_input=p,config=SimpleNamespace(num_hidden_layers=l),
        per_layer_model_projection=lambda x:F.linear(x,w),per_layer_model_projection_scale=d**-.5,
        per_layer_projection_norm=lambda x:rms(x,gain,eps),per_layer_input_scale=2**-.5)
    expected_bank=ns['project'](model,embed,bank)
    identity=lambda x:x
    layer=SimpleNamespace(input_layernorm=identity,self_attn=lambda hidden_states,**kw:(torch.zeros_like(hidden_states),None),
        post_attention_layernorm=identity,pre_feedforward_layernorm=identity,mlp=torch.zeros_like,
        enable_moe_block=False,post_feedforward_layernorm=identity,hidden_size_per_layer_input=p,
        per_layer_input_gate=lambda x:F.linear(x,gate),act_fn=lambda x:F.gelu(x,approximate='tanh'),
        per_layer_projection=lambda x:F.linear(x,restore),post_per_layer_input_norm=lambda x:rms(x,post_gain,eps),layer_scalar=1.)
    expected=ns['layer'](layer,x,expected_bank[:,:,i,:])
    actual=forward(embed,bank,w,gain,x,i,gate,restore,post_gain,eps)
    return compare_tensors(actual,(expected_bank,expected),(embed,x))


def gemma_kv_case(forward,case):
    b,t,s,h,kv,hd,d=case['dims']
    q=torch.randn(b,t,h,hd,requires_grad=True)
    k=torch.randn(b,kv,s,hd);v=torch.randn_like(k)
    gain=torch.rand(hd)+.5;wo=torch.randn(d,h*hd)*.3
    pos=torch.arange(s-t,s).float()[None,:,None].expand(b,t,hd)*.15
    cos,sin=pos.cos(),pos.sin()
    mask=torch.zeros(b,1,t,s)
    for i in range(t):
        mask[:,:,i,s-t+i+1:]=float('-inf')
        if case['window']:
            left=max(0,s-t+i-case['window']+1)
            mask[:,:,i,:left]=float('-inf')
    ns=oracle('gemma4_e4b',{'rotate_half','apply_rotary_pos_emb','repeat_kv','eager_attention_forward'},
              {('Gemma4TextAttention','forward'):'forward'})
    ns['ALL_ATTENTION_FUNCTIONS']=SimpleNamespace(get_interface=lambda *_:ns['eager_attention_forward'])
    layer=SimpleNamespace(head_dim=hd,q_proj=lambda _:q.reshape(b,t,h*hd),q_norm=lambda x:rms(x,gain,1e-6),
        o_proj=lambda x:F.linear(x,wo),is_kv_shared_layer=True,store_full_length_kv=False,layer_type='local',
        config=SimpleNamespace(_attn_implementation='eager'),training=False,attention_dropout=0.,
        sliding_window=case['window'],scaling=1.,num_key_value_groups=h//kv)
    expected=ns['forward'](layer,torch.zeros(b,t,d),(cos,sin),mask,{'local':(k,v)})[0]
    actual=forward(q,k,v,gain,cos,sin,mask,wo,1e-6)
    return compare_tensors(actual,expected,(q,))


def mimo_case(forward,case):
    b,t,s,h,kv,hd,vd,d=case['dims']
    q=torch.randn(b,h,t,hd,requires_grad=True)
    k=torch.randn(b,kv,s,hd);v=torch.randn(b,kv,s,vd)
    sink=torch.randn(h)*.5 if case['sink'] else None
    wo=torch.randn(d,h*vd)*.3;mask=torch.zeros(b,1,t,s)
    for i in range(t):
        mask[:,:,i,s-t+i+1:]=float('-inf')
        if case['window']:
            mask[:,:,i,:max(0,s-t+i-case['window']+1)]=float('-inf')
    ns=oracle(case['model'],{'repeat_kv','eager_attention_forward'},
              {('MiMoV2Attention','_forward_attention'):'forward'})
    ns['ALL_ATTENTION_FUNCTIONS']=SimpleNamespace(get_interface=lambda *_:ns['eager_attention_forward'])
    ns['apply_rotary_pos_emb']=lambda q,k,*_:(q,k)
    layer=SimpleNamespace(v_scale=case['value_scale'],rope_dim=hd,head_dim=hd,
        attention_sink_bias=sink,scaling=hd**-.5,num_key_value_groups=h//kv,
        training=False,attention_dropout=0.,config=SimpleNamespace(_attn_implementation='eager'),
        sliding_window=case['window'],is_causal=True,o_proj=lambda x:F.linear(x,wo))
    expected=ns['forward'](layer,q,k,v,(b,t),(None,None),mask)
    actual=forward(q,k,v,sink,mask,case['value_scale'],wo)
    return compare_tensors(actual,expected,(q,))


def mistral_index_case(forward,case):
    b,t,h,hd,s=case['dims'];budget=case['topk']
    q=torch.randn(b,t,h,hd);k=torch.randn(b,s,hd);w=torch.randn(b,t,h)
    counts=torch.tensor(case['counts'],dtype=torch.long).expand(b,-1).contiguous()
    ns=oracle('mistral_large_4',{'select_indexer_tokens','select_topk_indices'},
              {('MistralLarge4TextIndexer','forward'):'forward'})
    ns['prepare_indexer_keys']=lambda x,mask:k
    class Weights:
        weight=torch.empty(1)
        def __call__(self,x):return w
    layer=SimpleNamespace(q_input_norm=lambda x:x,wq_b=lambda _:q.reshape(b,t,h*hd),n_heads=h,head_dim=hd,
        softmax_scaling=lambda x,*a,**kw:x,wk=lambda _:torch.zeros(b,t,hd),
        k_norm=lambda x:x,use_rope=False,weights_proj=Weights(),softmax_scale=hd**-.5,index_topk=budget)
    expected=ns['forward'](layer,torch.zeros(b,t,hd),(None,None),torch.arange(t)[None],counts)
    actual=forward(q,k,w,counts,budget)
    return compare_tensors(actual,expected)


def mistral_reuse_case(forward,case):
    b,t,s,h,hd,r,v=case['dims'];rope=case['rope'];nope=hd-rope
    q=torch.randn(b,h,t,hd,requires_grad=True)
    latent=torch.randn(b,1,s,r,requires_grad=True)
    krot=torch.randn(b,1,s,rope)
    w=torch.randn(h*(nope+v),r)*.3
    pos=torch.arange(s-t,s).expand(b,t)
    scale=torch.rand(h)*.5;bias=torch.rand(h)+.5
    ns=oracle('mistral_large_4',methods={('MistralLarge4TextAttention','expand_kv'):'expand',
                                        ('MistralLarge4TextSoftmaxScaling','forward'):'scale'})
    layer=SimpleNamespace(kv_b_proj=lambda x:F.linear(x,w),qk_nope_head_dim=nope,v_head_dim=v,qk_rope_head_dim=rope)
    key,value=ns['expand'](layer,latent,krot)
    qscaled=ns['scale'](SimpleNamespace(scale=scale,bias=bias),q,pos,True)
    actual=forward(q,latent,krot,w,nope,v,pos,scale,bias)
    return compare_tensors(actual,(qscaled,key,value),(q,latent))


def minimax_index_case(forward,case):
    b,t,s,h,hd=case['dims'];block=case['block'];budget=case['topk']
    q=torch.randn(b,h,t,hd);k=torch.randn(b,1,s,hd)
    counts=torch.tensor(case['counts'],dtype=torch.long).expand(b,-1).contiguous()
    ns=oracle(case['model'],{'select_topk_indices'},{('MiniMaxM3VLIndexer','forward'):'forward'})
    ns['apply_rotary_pos_emb']=lambda q,k,*_:(q,k)
    cache=SimpleNamespace(update_compressed_states=lambda *_:k.squeeze(1))
    layer=SimpleNamespace(q_proj=lambda _:q.transpose(1,2).reshape(b,t,h*hd),k_proj=lambda _:k[:,:,s-t:,:].transpose(1,2).reshape(b,t,hd),
        q_norm=lambda x:x,k_norm=lambda x:x,head_dim=hd,num_heads=h,block_size=block,topk_blocks=budget,
        local_blocks=1,layer_idx=0,config=SimpleNamespace(_attn_implementation='eager'))
    expected=ns['forward'](layer,torch.zeros(b,t,hd),(torch.ones(1,1,hd),torch.zeros(1,1,hd)),counts,cache)
    actual=forward(q,k,counts,block,budget,1)
    return compare_tensors(actual,expected)


RUNNERS={'gemma_ple':gemma_ple_case,'gemma_kv':gemma_kv_case,'mimo_sink':mimo_case,
    'mistral_index':mistral_index_case,'mistral_reuse':mistral_reuse_case,'minimax_index':minimax_index_case}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(output):
    torch.set_num_threads(1)
    protocol=json.loads((COHORT/'protocol.json').read_text())
    if sha(Path(__file__))!=protocol['oracle_sha256']:
        raise ValueError('Frozen sharing oracle changed')
    results=[];bindings={};hashes={}
    for key,entry in protocol['cases'].items():
        if sha(COHORT/'images'/entry['image'])!=entry['image_sha256']:
            raise ValueError(f'{key}: frozen image changed')
        binding=benchmark_binding(entry['model'],ROOT)
        if binding!=entry['binding']:
            raise ValueError(f'{key}: model contract changed')
        for case in entry['tests']:
            if 'model' in case and benchmark_binding(case['model'],ROOT)!=case['binding']:
                raise ValueError(f'{key}/{case["label"]}: model contract changed')
        bindings[key]=binding;hashes[key]=sha(COHORT/'candidates'/f'{key}.py')
        fn=candidate(COHORT/'candidates',key)
        for case in entry['tests']:
            torch.manual_seed(case['seed'])
            try:result={'passed':True,**RUNNERS[key](fn,case)}
            except Exception as error:result={'passed':False,'error':f'{type(error).__name__}: {error}'}
            results.append({'mechanism':key,'case':case['label'],'model':case.get('model',entry['model']),**result})
            print(key,case['label'],result['passed'],result.get('error',''),flush=True)
    report={'scope':'Frozen-image CPU reconstructions compared with pinned forward methods, selected IDs and applicable input gradients.',
        'torch':torch.__version__,'oracle_sha256':protocol['oracle_sha256'],'protocol_sha256':sha(COHORT/'protocol.json'),
        'bindings':bindings,'candidate_sha256':hashes,'cases':results,'passed':sum(c['passed'] for c in results),'total':len(results)}
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'output/heldout_sharing.json')
    report=run(p.parse_args().output)
    if report['passed']!=report['total']:
        raise SystemExit(1)
