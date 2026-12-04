"""Reduced frozen-image reconstruction checks for source-reviewed mechanisms."""
from __future__ import annotations

import argparse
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

COHORT = BENCHMARKS / 'diagram_to_code/contracts'


def granite_case(forward, case):
    b, t, d = case['dims']
    x = torch.randn(b, t, d, requires_grad=True)
    wa, wf = torch.randn(d, d)*.2, torch.randn(d, d)*.2
    norm1 = lambda v: v*torch.rsqrt(v.square().mean(-1, keepdim=True)+1e-5)
    norm2 = lambda v: v*torch.rsqrt(v.square().mean(-1, keepdim=True)+1e-5)*.7
    attn = lambda v: torch.tanh(v @ wa)
    mlp = lambda v: F.silu(v @ wf)
    scale = case['scale']
    layer = SimpleNamespace(input_layernorm=norm1, post_attention_layernorm=norm2,
                            self_attn=lambda hidden_states, **kwargs: (attn(hidden_states), None),
                            mlp=mlp, residual_multiplier=scale)
    source = oracle('granite_4_1_30b', methods={('GraniteDecoderLayer', 'forward'): 'forward'})['forward']
    return compare(forward(x, norm1, norm2, attn, mlp, scale), source(layer, x), x)


def trinity_case(forward, case):
    b, t, d, e, topk = case['dims']
    x = torch.randn(b, t, d, requires_grad=True)
    weight = torch.randn(e, d)*case['weight_scale']
    bias = torch.randn(e)*case['bias_scale']
    scale = case['scale']
    layer = SimpleNamespace(gate=lambda v: F.linear(v, weight), top_k=topk, route_scale=scale)
    source = oracle('trinity_large', methods={('AfmoeTokenChoiceRouter', 'forward'): 'forward'})['forward']
    _, expected, ids = source(layer, x, bias)
    actual, picked = forward(x, weight, bias, topk, scale)
    torch.testing.assert_close(picked, ids)
    return compare(actual, expected, x)


RUNNERS = {'granite_block': granite_case, 'trinity_router': trinity_case}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(output, directory=COHORT/'candidates'):
    torch.set_num_threads(1)
    protocol = json.loads((COHORT/'protocol.json').read_text())
    if sha(Path(__file__)) != protocol['oracle_sha256']:
        raise ValueError('Frozen oracle changed')
    results = []
    bindings = {}
    candidate_hashes = {}
    for key, entry in protocol['cases'].items():
        image = COHORT/'images'/entry['image']
        if sha(image) != entry['image_sha256']:
            raise ValueError(f'{key}: frozen image changed')
        binding = benchmark_binding(entry['model'], ROOT)
        if binding != entry['binding']:
            raise ValueError(f'{key}: model contract changed; create a new benchmark round')
        bindings[key] = binding
        candidate_hashes[key] = sha(directory/(key+'.py'))
        fn = candidate(directory, key)
        for case in entry['tests']:
            torch.manual_seed(case['seed'])
            try:
                result = {'passed': True, **RUNNERS[key](fn, case)}
            except Exception as error:
                result = {'passed': False, 'error': f'{type(error).__name__}: {error}'}
            results.append({'mechanism': key, 'case': case['label'], **result})
            print(key, case['label'], result['passed'], flush=True)
    report = {'scope': 'Frozen-image independent reconstruction. Pinned CPU source outputs, selection IDs and input gradients.',
              'torch': torch.__version__, 'oracle_sha256': protocol['oracle_sha256'],
              'protocol_sha256': sha(COHORT/'protocol.json'), 'bindings': bindings,
              'candidate_sha256': candidate_hashes, 'cases': results,
              'passed': sum(case['passed'] for case in results), 'total': len(results)}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'output/heldout_contracts.json')
    args = parser.parse_args()
    report = run(args.output)
    if report['passed'] != report['total']:
        raise SystemExit(1)
