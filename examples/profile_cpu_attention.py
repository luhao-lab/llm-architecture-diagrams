"""Record a tiny measured CPU attention trace with PyTorch profiler.

Run from the repository root after installing the package with its numerical extras.
"""
import argparse
import json
from pathlib import Path
import torch
from torch.profiler import profile, record_function, ProfilerActivity
from llm_architecture_diagrams.rendering.atlas import parse_chrome_trace, render_trace, save_view


def capture(output):
    output.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(11)
    torch.set_num_threads(1)
    x=torch.randn(1,128,64); w=torch.randn(64,192)
    with torch.no_grad():
        for _ in range(3):
            q,k,v=(x@w).chunk(3,dim=-1)
            torch.nn.functional.scaled_dot_product_attention(q[:,None],k[:,None],v[:,None],is_causal=True)
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            with record_function('Toy prefill (128 tokens)'):
                with record_function('QKV projection'):q,k,v=(x@w).chunk(3,dim=-1)
                with record_function('Causal attention'):
                    torch.nn.functional.scaled_dot_product_attention(q[:,None],k[:,None],v[:,None],is_causal=True)
            with record_function('Toy decode (1 token)'):
                with record_function('QKV projection'):q1,k1,v1=(x[:,:1]@w).chunk(3,dim=-1)
                with record_function('Append KV'):
                    k2=torch.cat([k,k1],dim=1);v2=torch.cat([v,v1],dim=1)
                with record_function('Read KV'):
                    torch.nn.functional.scaled_dot_product_attention(q1[:,None],k2[:,None],v2[:,None])
    path=output/'cpu_trace.json';prof.export_chrome_trace(str(path))
    events=parse_chrome_trace(json.loads(path.read_text()),'user_annotation')
    review=save_view(render_trace(events,'Measured toy CPU attention · B=1 · D=64 · T=128 · PyTorch profiler'),output/'trace_demo.svg')
    (output/'validation.json').write_text(json.dumps({'torch':torch.__version__,'device':'CPU','scope':'Toy attention, not production LLM timing','events':events,'review':review},indent=2)+'\n')
    if review['quality']=='failed':raise RuntimeError('Trace figure has geometry defects')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);capture(p.parse_args().output)
