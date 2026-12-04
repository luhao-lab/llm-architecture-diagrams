"""Score image-only control flow reconstructions against pinned block forwards."""
import argparse
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from llm_architecture_diagrams.benchmarks.blind import ROOT, SOURCE_REVISION, source_functions, tensor_comparison
from llm_architecture_diagrams.paths import BENCHMARKS, model_directory


class Norm:
    def __init__(self, label, trace):
        self.weight=torch.tensor(1.)
        self.label=label;self.trace=trace

    def __call__(self,x):
        self.trace.append(self.label)
        return x*torch.rsqrt(x.square().mean(dim=-1,keepdim=True)+.2)


def operation(label,offset,trace):
    def apply(x,*args):
        trace.append((label,*args))
        return torch.tanh(x+offset)*.035
    return apply


def cases(model):
    config=json.loads((model_directory(model)/'config.raw.json').read_text())
    if model=='gpt_oss_20b':
        schedule=config['layer_types']
        source=source_functions('modeling_gpt_oss.py',set(),{('GptOssDecoderLayer','forward'):'layer'})['layer']
        def reference(x,layer,kind):
            entry=SimpleNamespace(input_layernorm=layer['attention_norm'],post_attention_layernorm=layer['ffn_norm'],
                                  self_attn=lambda hidden_states,**kwargs:(layer['attention'](hidden_states,kind),None),
                                  mlp=lambda h:(layer['ffn'](h),None))
            return source(entry,x)
        def layers(trace):
            return [{'attention_norm':Norm(f'{i}:attention_norm',trace),'attention':operation(f'{i}:attention',i/30,trace),
                     'ffn_norm':Norm(f'{i}:ffn_norm',trace),'ffn':operation(f'{i}:ffn',-i/30,trace)} for i in range(len(schedule))]
        name='gptoss_backbone'
    else:
        schedule=[{'M':'mamba','*':'attention','E':'moe'}[code] for code in config['hybrid_override_pattern']]
        source=source_functions('modeling_nemotron_h.py',set(),{('NemotronHBlock','forward'):'layer'})['layer']
        def reference(x,layer,kind):
            block_type={'mamba':'linear_attention','attention':'full_attention','moe':'moe'}[kind]
            def mixer(hidden_states,**kwargs):
                output=layer['op'](hidden_states,kind)
                return (output,None) if kind=='attention' else output
            return source(SimpleNamespace(norm=layer['norm'],block_type=block_type,mixer=mixer),x)
        def layers(trace):
            return [{'norm':Norm(f'{i}:norm',trace),'op':operation(f'{i}:op',i/60,trace)} for i in range(len(schedule))]
        name='nemotron_backbone'
    path=BENCHMARKS/'diagram_to_code/cross_family/round1'/f'{name}.py'
    spec=importlib.util.spec_from_file_location(name,path);candidate=importlib.util.module_from_spec(spec);spec.loader.exec_module(candidate)
    results={'schedule':candidate.schedule()==schedule,'layers':len(schedule),'cases':[]}
    for batch,tokens in ((1,1),(2,4)):
        table=torch.randn(11,5);head=torch.randn(7,5);ids=torch.randint(11,(batch,tokens))
        def run(blind):
            trace=[];local=table.clone().requires_grad_();weights=head.clone().requires_grad_()
            block_layers=layers(trace)
            def embedding(indices):trace.append('embedding');return local[indices]
            def lm_head(x):trace.append('head');return torch.nn.functional.linear(x,weights)
            norm=Norm('final_norm',trace)
            if blind:out=candidate.forward(ids,embedding,block_layers,norm,lm_head)
            else:
                x=embedding(ids)
                for layer,kind in zip(block_layers,schedule):x=reference(x,layer,kind)
                out=lm_head(norm(x))
            gradients=torch.autograd.grad(out.square().mean(),(local,weights))
            return out,gradients,trace
        reference_out,reference_grad,reference_trace=run(False)
        actual,grad,trace=run(True)
        outputs,error=tensor_comparison(actual,reference_out)
        gradient=all(tensor_comparison(a,b)[0] for a,b in zip(grad,reference_grad))
        checks={'output':outputs,'gradient':gradient,'execution_order':trace==reference_trace}
        results['cases'].append({'batch':batch,'tokens':tokens,'checks':checks,'max_abs_error':error,'passed':all(checks.values())})
    return results


if __name__=='__main__':
    torch.manual_seed(20261204);torch.set_num_threads(1)
    models={name:cases(name) for name in ('gpt_oss_20b','nemotron_3_nano')}
    report={'scope':'Image-only backbone schedule, residual control flow, callable operation order and gradients. Stub operators, no real attention/cache or checkpoint values.',
            'source_revision':SOURCE_REVISION,'models':models,
            'passed':sum(r['schedule']+sum(c['passed'] for c in r['cases']) for r in models.values()),
            'total':sum(1+len(r['cases']) for r in models.values())}
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'output/blind_backbone.json')
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(f"{report['passed']}/{report['total']} backbone checks passed")
