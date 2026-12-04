"""Frozen-image CPU reconstruction against DeepSeek V4.1 reference arithmetic."""
from __future__ import annotations

import argparse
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

SLUG='deepseek_v4_1_flash'
COHORT=BENCHMARKS/'diagram_to_code/v41'


def hash_case(forward,case):
    b,total,ngram,heads,layers=case['dims'];prefix=case['prefix']
    ids=torch.randint(0,30,(b,total));token_map=torch.randint(0,20,(30,));mult=torch.randint(1,10000,(layers,ngram))*2+1
    primes=torch.arange(101,101+layers*(ngram-1)*heads).reshape(layers,ngram-1,heads)
    flat=primes.reshape(layers,-1);offsets=flat.cumsum(-1)-flat;pad=3
    mask=torch.rand(b,total)>.30 if case['masked'] else None
    snapshot=next(x for x in json.loads((ROOT/'data/models'/SLUG/'evidence.json').read_text())['supplemental_snapshots'] if x['path'].endswith('/engram.py'))
    ns=source_functions('engram.py',set(),{('NgramHashState','forward'):'hash'},sha256=snapshot['sha256'])
    layer=SimpleNamespace(token_map=token_map,multipliers=mult,primes=primes,offsets=offsets,pad_id=pad,DEAD=-1,layout=SimpleNamespace(max_ngram_size=ngram),cache=torch.zeros(b,total,dtype=torch.long))
    history=torch.zeros_like(layer.cache);start=0
    for length in [prefix]+[1]*(total-prefix):
        x=ids[:,start:start+length];m=mask[:,start:start+length] if mask is not None else None
        expected=ns['hash'](layer,x,start,m)
        actual,history=forward(x,token_map,mult,primes,offsets,pad,history,start,m)
        torch.testing.assert_close(actual,expected);torch.testing.assert_close(history,layer.cache)
        start+=length
    return {'history_matches':True,'positions':total,'hash_columns':(ngram-1)*heads}


def engram_case(forward,case):
    b,t,h,d,cols,emb=case['dims'];eps=1e-20
    x=(torch.randn(b,t,h,d)*case['scale']).requires_grad_();ids=torch.randint(0,23,(b,t,cols));table=torch.randn(23,emb)
    w=torch.randn((h+1)*d,cols*emb)*.4;qg=torch.rand(h,d)+.1;kg=torch.rand(h,d)+.1
    mask=torch.rand(b,t)>.4 if case['masked'] else None
    ns=oracle(SLUG,methods={('Engram','forward'):'engram'})
    layer=SimpleNamespace(hc_mult=h,dim=d,eps=eps,clamp_value=1e-6,q_weight=qg,k_weight=kg,
        embed=lambda i:F.embedding(i,table),wkv=lambda z:F.linear(z,w))
    expected=ns['engram'](layer,x,ids,mask)
    actual=forward(x,ids,table,w,qg,kg,eps,mask)
    return compare_tensors(actual,expected,(x,))


def sinkhorn_kernel(mixes,scale,bias,n,steps,eps):
    # Exact arithmetic from the pinned hc_split_sinkhorn_kernel: replace the
    # GPU kernel with row/column reductions to isolate Block.forward on CPU.
    pre,post,comb=mixes.split([n,n,n*n],dim=-1);bp,bq,bc=bias.split([n,n,n*n])
    pre=torch.sigmoid(pre*scale[0]+bp)+eps;post=2*torch.sigmoid(post*scale[1]+bq)
    comb=(comb*scale[2]+bc).unflatten(-1,(n,n)).softmax(-1)+eps
    comb=comb/(comb.sum(-2,keepdim=True)+eps)
    for _ in range(steps-1):
        comb=comb/(comb.sum(-1,keepdim=True)+eps)
        comb=comb/(comb.sum(-2,keepdim=True)+eps)
    return pre,post,comb


def mhc_case(forward,case):
    b,t,n,d=case['dims'];steps=case['steps'];norm_eps=1e-20;hc_eps=1e-6
    x=(torch.randn(b,t,n,d)*case['scale']).requires_grad_()
    prev=torch.rand(b,t,n) if case['nonidentity'] else F.one_hot(torch.zeros(b,t,dtype=torch.long),n).float()
    cnt=(2+n)*n;wa,wf=torch.randn(cnt,n*d)*.3,torch.randn(cnt,n*d)*.3;ba,bf=torch.randn(cnt)*.2,torch.randn(cnt)*.2
    sa,sf=torch.rand(3)+.1,torch.rand(3)+.1;u,v=torch.randn(d,d)*.3,torch.randn(d,d)*.3
    def attn(x):return torch.tanh(F.linear(x,u))
    def ffn(x):return F.silu(F.linear(x,v))
    ns=oracle(SLUG,methods={('Block','forward'):'block',('Block','hc_mixes'):'mixes',('Block','hc_pre'):'pre',('Block','hc_post'):'post'})
    ns['hc_split_sinkhorn']=sinkhorn_kernel
    layer=SimpleNamespace(hc_mult=n,hc_sinkhorn_iters=steps,hc_eps=hc_eps,norm_eps=norm_eps,
        hc_attn_fn=wa,hc_attn_scale=sa,hc_attn_base=ba,hc_ffn_fn=wf,hc_ffn_scale=sf,hc_ffn_base=bf,
        attn_norm=lambda x:x,ffn_norm=lambda x:x,attn=lambda x,*_:attn(x),ffn=lambda x,*_:ffn(x))
    layer.hc_mixes=lambda *args:ns['mixes'](layer,*args);layer.hc_pre=lambda *args:ns['pre'](layer,*args);layer.hc_post=lambda *args:ns['post'](layer,*args)
    expected=ns['block'](layer,x,0,prev,None)
    actual=forward(x,prev,wa,sa,ba,wf,sf,bf,steps,norm_eps,hc_eps,attn,ffn)
    return compare_tensors(actual,expected,(x,))


def indexer_case(forward,case):
    b,t,h,d,ratio,start,k,block,top_blocks=case['dims'];end=start+t;g=end//ratio;offset=case['offset']
    q=torch.randn(b,t,h,d);key=torch.randn(b,g,d);w=torch.randn(b,t,h)
    mode=case['mode'];candidate_mask=None
    ns=oracle(SLUG,{'select_candidate_blocks'},{('Indexer','forward'):'index'})
    if mode=='reindex':
        lens=end//ratio if start else (torch.arange(1,t+1)//ratio).unsqueeze(-1)
        source_scores=torch.randn(b,t,g)
        if not start:source_scores.masked_fill_(torch.arange(g)>=lens,-torch.inf)
        candidate_mask=ns['select_candidate_blocks'](source_scores,lens,top_blocks,block)
    shared=SimpleNamespace(index_k=key,candidates=candidate_mask)
    ns.update(shared_attn=shared,world_size=1,apply_rotary_emb=lambda *a:None,fp4_act_quant=lambda *a:None,fp4_block_size=32)
    layer=SimpleNamespace(freqs_cis=torch.zeros(end,d),compress_ratio=ratio,rope_head_dim=0,index_topk=k,owns_k=False,
        is_candidate_source=mode=='source',uses_candidates=mode=='reindex',candidate_topk_blocks=top_blocks,candidate_block_size=block,
        n_heads=h,n_local_heads=h,index_head_dim=d,softmax_scale=d**-.5,wq_b=lambda x:q.flatten(-2).clone(),weights_proj=lambda x:w.clone())
    expected=ns['index'](layer,torch.zeros(b,t,1),torch.zeros(b,t,1),None,start,offset)
    actual,mask=forward(q,key,w,ratio,start,k,offset,block,top_blocks,mode,candidate_mask)
    torch.testing.assert_close(actual,expected)
    if shared.candidates is None:
        assert mask is None
    else:
        torch.testing.assert_close(mask,shared.candidates)
    return {'indices_match':True,'candidate_mask_matches':True}


def compressor_case(forward,case):
    b,total,d,r=case['dims'];prefix=case['prefix'];eps=1e-20
    v=torch.randn(b,total,d);s=torch.randn_like(v)*case['scale'];gain=torch.rand(d)+.3
    ns=oracle(SLUG,methods={('Compressor','forward'):'pool',('RMSNorm','forward'):'norm'})
    kv=torch.zeros(b,r,d) if r>1 else None;score=torch.full((b,r,d),-torch.inf) if r>1 else None
    layer=SimpleNamespace(compress_ratio=r,kv_state=kv.clone() if kv is not None else None,score_state=score.clone() if score is not None else None,
        norm=lambda x:ns['norm'](SimpleNamespace(eps=eps,weight=gain),x))
    start=0;max_error=0.
    for t in [prefix]+[1]*(total-prefix):
        values,logits=v[:,start:start+t],s[:,start:start+t]
        layer.wkv=lambda x:values.clone();layer.wgate=lambda x:logits.clone()
        expected=ns['pool'](layer,torch.zeros(b,t,1),start)
        actual,kv,score=forward(values,logits if r>1 else None,r,kv,score,start,gain,eps)
        if expected is None:assert actual is None
        else:
            torch.testing.assert_close(actual,expected,atol=5e-6,rtol=5e-5);max_error=max(max_error,float((actual-expected).abs().max()))
        start+=t
        if r>1 and start%r:
            live=slice(0,start%r);torch.testing.assert_close(kv[:,live],layer.kv_state[:,live]);torch.testing.assert_close(score[:,live],layer.score_state[:,live])
        if r==1:assert kv is None and score is None
    return {'max_abs_error':max_error,'continuation_matches':True}


RUNNERS={'engram_hash':hash_case,'engram_write':engram_case,'single_pass_mhc':mhc_case,'hierarchical_indexer':indexer_case,'compressor':compressor_case}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def run(output):
    torch.set_num_threads(1);protocol=json.loads((COHORT/'protocol.json').read_text());identity=benchmark_binding(SLUG,ROOT)
    if sha(Path(__file__))!=protocol['oracle_sha256']:raise ValueError('Frozen oracle changed')
    results=[];bindings={};hashes={}
    for key,entry in protocol['cases'].items():
        if entry['binding']!=identity or sha(COHORT/'images'/entry['image'])!=entry['image_sha256']:raise ValueError(f'{key}: frozen evidence changed')
        bindings[key]=identity;hashes[key]=sha(COHORT/'candidates'/f'{key}.py');fn=candidate(COHORT/'candidates',key)
        for case in entry['tests']:
            torch.manual_seed(case['seed'])
            try:result={'passed':True,**RUNNERS[key](fn,case)}
            except Exception as exc:result={'passed':False,'error':f'{type(exc).__name__}: {exc}'}
            results.append({'model':SLUG,'mechanism':key,'case':case['label'],**result})
            print(key,case['label'],result['passed'],result.get('error',''),flush=True)
    report={'scope':'Reduced image-only CPU reconstruction. Preprojected floating tensors isolate index and compressor arithmetic; kernel Sinkhorn is CPU mathematical replacement; Engram reads predequantized rows.',
        'torch':torch.__version__,'oracle_sha256':protocol['oracle_sha256'],'protocol_sha256':sha(COHORT/'protocol.json'),'candidate_sha256':hashes,'bindings':bindings,'cases':results,'passed':sum(r['passed'] for r in results),'total':len(results)}
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2)+'\n');return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=ROOT/'output/heldout_v41.json')
    report=run(parser.parse_args().output)
    if report['passed']!=report['total']:raise SystemExit(1)
