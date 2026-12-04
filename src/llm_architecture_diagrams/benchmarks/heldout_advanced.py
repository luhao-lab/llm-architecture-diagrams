"""Independent frozen-image tests for newly reviewed text-backbone operators."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from llm_architecture_diagrams.benchmarks.expanded import oracle, compare
from llm_architecture_diagrams.benchmarks.heldout_expanded import candidate
from llm_architecture_diagrams.evidence.architecture import benchmark_binding
from llm_architecture_diagrams.paths import BENCHMARKS, ROOT

COHORT=BENCHMARKS/'diagram_to_code/advanced'


def compare_many(actual, expected, x):
    for left,right in zip(actual,expected):
        torch.testing.assert_close(left,right,atol=5e-6,rtol=5e-5)
    left=torch.autograd.grad(sum(t.square().mean() for t in actual),x,retain_graph=True)[0]
    right=torch.autograd.grad(sum(t.square().mean() for t in expected),x)[0]
    torch.testing.assert_close(left,right,atol=5e-6,rtol=5e-5)
    return {'max_abs_error':max(float((a-b).abs().max().detach()) for a,b in zip(actual,expected)),
            'gradient_max_abs_error':float((left-right).abs().max().detach())}


def mistral_case(forward,case):
    b,t,r,h,n,v,rope=case['dims']
    x=torch.randn(b,1,t,r,requires_grad=True)
    kr=torch.randn(b,1,t,rope)
    w=torch.randn(h*(n+v),r)*.4
    pos=torch.tensor([case['start']+i for i in range(t)]).expand(b,t)
    ns=oracle('mistral_small_4',{'get_llama_4_attn_scale'},{('Mistral4Attention','expand_kv'):'expand'})
    layer=SimpleNamespace(kv_b_proj=lambda x:F.linear(x,w),qk_nope_head_dim=n,v_head_dim=v,qk_rope_head_dim=rope)
    k,value=ns['expand'](layer,x,kr)
    s=ns['get_llama_4_attn_scale'](pos,.1,8)
    actual=forward(x,kr,w,n,v,pos,.1,8)
    return compare_many(actual,(k,value,s),x)


def llama_router(weight,k):
    path=ROOT/json.loads((ROOT/'data/models/llama_4_maverick/evidence.json').read_text())['source_snapshot']['path']
    node=next(node for node in ast.parse(path.read_text()).body if isinstance(node,ast.ClassDef) and node.name=='Llama4Router')
    node.decorator_list=[]
    namespace={'torch':torch,'nn':torch.nn}
    exec(compile(ast.Module(body=[node],type_ignores=[]),path.name,'exec'),namespace)
    router=namespace['Llama4Router'](SimpleNamespace(hidden_size=weight.shape[1],num_local_experts=weight.shape[0],num_experts_per_tok=k))
    with torch.no_grad():router.weight.copy_(weight)
    return router


def llama_case(forward,case):
    b,t,d,w,e,k=case['dims']
    x=torch.randn(b,t,d,requires_grad=True)
    router=torch.randn(e,d)*case['router_scale']
    gate_up=torch.randn(e,d,2*w)*.3;down=torch.randn(e,w,d)*.3
    sg,su,sd=torch.randn(w,d)*.3,torch.randn(w,d)*.3,torch.randn(d,w)*.3
    ns=oracle('llama_4_maverick',methods={('Llama4TextMoe','forward'):'moe',
        ('Llama4TextExperts','forward'):'experts',('Llama4TextMLP','forward'):'mlp'})
    ex=SimpleNamespace(gate_up_proj=gate_up,down_proj=down,hidden_size=d,act_fn=F.silu)
    sh=SimpleNamespace(gate_proj=lambda x:F.linear(x,sg),up_proj=lambda x:F.linear(x,su),
        down_proj=lambda x:F.linear(x,sd),activation_fn=F.silu)
    layer=SimpleNamespace(hidden_dim=d,router=llama_router(router,k),
        experts=lambda x:ns['experts'](ex,x),shared_expert=lambda x:ns['mlp'](sh,x))
    expected=ns['moe'](layer,x)[0].view_as(x)
    return compare(forward(x,router,gate_up,down,sg,su,sd,k),expected,x)


def gemma_case(forward,case):
    b,t,d,e,k=case['dims']
    x=torch.randn(b,t,d,requires_grad=True)*case['x_scale']
    weight=torch.randn(e,d)*.5;scale=torch.rand(d)+.4;gain=torch.rand(e)+.5
    eps=1e-6
    ns=oracle('gemma4_26b_a4b',methods={('Gemma4TextRouter','forward'):'router'})
    layer=SimpleNamespace(norm=lambda x:x*torch.rsqrt(x.square().mean(-1,keepdim=True)+eps),
        scale=scale,scalar_root_size=d**-.5,proj=lambda x:F.linear(x,weight),
        config=SimpleNamespace(top_k_experts=k),per_expert_scale=gain)
    _,expected,ids=ns['router'](layer,x.reshape(-1,d))
    actual,selected=forward(x,weight,scale,gain,eps,k)
    torch.testing.assert_close(selected,ids)
    return compare(actual,expected,x)


def ergo_case(forward,case):
    b,t,d=case['dims']
    x=torch.randn(b,t,d,requires_grad=True);res=torch.randn_like(x)
    weight=torch.randn(d)*case['weight_scale']
    fn=oracle('amazon_ergo',methods={('ErgoResidualGate','forward'):'gate'})['gate']
    expected=fn(SimpleNamespace(weight=weight),x,res)
    return compare(forward(x,res,weight),expected,x)


def nemotron_case(forward,case):
    b,t,d,r,w,e,k=case['dims']
    slug=case['model']
    x=torch.randn(b,t,d,requires_grad=True)
    router=torch.randn(e,d)*.3;bias=torch.randn(e)*.2
    lp=torch.randn(r,d)*.3;lo=torch.randn(d,r)*.3
    if r==d:
        lp=torch.eye(d);lo=torch.eye(d)
    eu=torch.randn(e,w,r)*.35;ed=torch.randn(e,r,w)*.35
    su,sd=torch.randn(w+1,d)*.3,torch.randn(d,w+1)*.3
    ns=oracle(slug,methods={('NemotronHMoE','forward'):'moe',('NemotronHTopkRouter','forward'):'router',
        ('NemotronHExperts','forward'):'experts',('NemotronHMLP','forward'):'mlp'})
    relu2=lambda x:F.relu(x).square()
    router_layer=SimpleNamespace(hidden_dim=d,weight=router,e_score_correction_bias=bias,top_k=k,
        num_group=1,num_experts=e,topk_group=1,norm_topk_prob=True,routed_scaling_factor=case['scale'])
    experts=SimpleNamespace(num_experts=e,up_proj=eu,down_proj=ed,act_fn=relu2)
    shared=SimpleNamespace(up_proj=lambda x:F.linear(x,su),down_proj=lambda x:F.linear(x,sd),act_fn=relu2)
    layer=SimpleNamespace(gate=lambda x:ns['router'](router_layer,x),
        fc1_latent_proj=lambda x:F.linear(x,lp),fc2_latent_proj=lambda x:F.linear(x,lo),
        experts=lambda x,ids,p:ns['experts'](experts,x,ids,p),shared_experts=lambda x:ns['mlp'](shared,x))
    expected=ns['moe'](layer,x)
    actual=forward(x,router,bias,lp,lo,eu,ed,su,sd,k,case['scale'])
    return compare(actual,expected,x)


RUNNERS={'mistral_mla':mistral_case,'llama_moe':llama_case,'gemma_router':gemma_case,
         'ergo_gate':ergo_case,'nemotron_latent':nemotron_case}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(output):
    torch.set_num_threads(1)
    protocol=json.loads((COHORT/'protocol.json').read_text())
    if sha(Path(__file__))!=protocol['oracle_sha256']:
        raise ValueError('Frozen advanced oracle changed')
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
        bindings[key]=binding
        hashes[key]=sha(COHORT/'candidates'/f'{key}.py')
        fn=candidate(COHORT/'candidates',key)
        for case in entry['tests']:
            torch.manual_seed(case['seed'])
            try:
                result={'passed':True,**RUNNERS[key](fn,case)}
            except Exception as error:
                result={'passed':False,'error':f'{type(error).__name__}: {error}'}
            results.append({'mechanism':key,'case':case['label'],'model':case.get('model',entry['model']),**result})
            print(key,case['label'],result['passed'],result.get('error',''),flush=True)
    report={'scope':'Frozen-image clean-room code; reduced CPU outputs, routing IDs and input gradients against pinned source methods.',
        'torch':torch.__version__,'oracle_sha256':protocol['oracle_sha256'],'protocol_sha256':sha(COHORT/'protocol.json'),
        'bindings':bindings,'candidate_sha256':hashes,'cases':results,'passed':sum(c['passed'] for c in results),'total':len(results)}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'output/heldout_advanced.json')
    report=run(p.parse_args().output)
    if report['passed']!=report['total']:
        raise SystemExit(1)
