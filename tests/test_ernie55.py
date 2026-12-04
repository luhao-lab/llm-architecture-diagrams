"""Fixed ERNIE checkpoint schedule, state geometry and reduced source checks."""
import ast
from collections import Counter
from types import SimpleNamespace
import unittest

from llm_architecture_diagrams.execution.cost import causal_pairs, module_compute, phase_report
from llm_architecture_diagrams.paths import ROOT, source_snapshot
from llm_architecture_diagrams.registry.catalog import load_model_spec, read_json
from llm_architecture_diagrams.rendering.atlas import render_mechanism
from llm_architecture_diagrams.rendering.review import ambiguous_rails, wire_intrusions

try:
    import torch
except ImportError:
    torch = None


class Ernie55Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = load_model_spec(read_json(ROOT/'data/models/ernie_5_5_flash/model.json'))
        cls.modules = {m['id']:m for m in cls.spec['modules']}

    def test_target_schedule_and_cache_ownership(self):
        exe = self.spec['main']['execution']
        self.assertEqual(exe['executed_layers'], 43)
        self.assertEqual(Counter(exe['layer_types']), {'hca':37, 'dsa':6})
        self.assertEqual([i for i,x in enumerate(exe['layer_types']) if x=='dsa'],[7,14,21,28,35,42])
        self.assertEqual(Counter(exe['ffn_types']), {'dense':1, 'moe':42})
        self.assertEqual(self.modules['mhc']['cost']['layers'],86)
        for past,groups in [(126,0),(127,1),(128,1),(255,2)]:
            states={s['id']:s for m in phase_report(self.spec,'decode',past)['modules'] for s in m['states']}
            self.assertEqual(states['global']['shape_after'],[1,groups,512] if groups else None)
            self.assertEqual(states['global']['bytes_after'],37*groups*512*2)
            self.assertEqual(states['global']['layers'],37)
            self.assertEqual(states['local']['shape_after'],[1,min(128,past+1),512])
            self.assertEqual(states['latent']['shape_after'],[1,past+1,576])
            self.assertEqual(states['latent']['layers'],6)
            self.assertEqual(states['index_k']['shape_after'],[1,past+1,128])
            self.assertEqual(states['index_k']['layers'],6)

    def test_arithmetic_split_router_absorption_and_window(self):
        h,hd,k,w,d,latent=64,128,10,2048,4096,2048
        cost=module_compute(self.modules['indexer'],1,1,127,'decode')
        self.assertEqual(cost['core_flops'],0)
        cost=module_compute(self.modules['indexer'],1,1,2048,'decode')
        self.assertEqual(cost['core_flops'],2*6*h*(hd+1)*(2049-128))
        mla=module_compute(self.modules['dsa'],1,1,4096,'decode')
        self.assertEqual(mla['core_flops'],2*6*h*(2*512+64)*causal_pairs(1,4096,2176)+2*6*h*h*256)
        moe=module_compute(self.modules['moe'],1,1,0,'prefill')
        base=2*d*512+2*d*latent+3*d*w
        self.assertEqual(moe['active_linear_weights_per_token'],42*(base+3*latent*w*k))
        self.assertEqual(moe['linear_weight_parameters'],42*(base+3*latent*w*512))

    def test_render_mechanisms_and_tensor_contracts(self):
        for m in self.spec['modules']:
            with self.subTest(module=m['id']):
                _,geom,_=render_mechanism(self.spec,m)
                self.assertEqual(wire_intrusions(geom),[])
                self.assertEqual(ambiguous_rails(geom),[])
        for phase in ('prefill','decode'):
            for m in phase_report(self.spec,phase,127)['modules']:
                for group in m['tensor_contracts']:
                    for edge in group['edges']:
                        for t in edge['tensors']:
                            self.assertTrue(all(isinstance(x,int) for x in t['shape']),(m['id'],t))

    @unittest.skipIf(torch is None, 'PyTorch is required for CPU parity')
    def test_cpu_split_router_exact_source(self):
        src=source_snapshot('ernie5_5/nvidia/moe.py')
        fn=next(x for x in ast.parse(src.read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='_ernie5_5_routing_torch')
        namespace={'torch':torch};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(src),'exec'),namespace)
        scores=torch.tensor([[.6,.9,.8,.2],[.1,.2,.3,.4]],dtype=torch.float32)
        bias=torch.tensor([.5,-.4,0.,0.]);scale=torch.tensor([2.,3.,5.,7.]);padding=torch.tensor([False,True])
        weights,ids=namespace[fn.name](scores,2,True,bias,scale,padding)
        self.assertEqual(set(ids[0].tolist()),{0,2})
        by_id=dict(zip(ids[0].tolist(),weights[0].tolist()))
        self.assertAlmostEqual(by_id[0],.6/1.4*2,places=6)
        self.assertAlmostEqual(by_id[2],.8/1.4*5,places=6)
        self.assertEqual(ids[1].tolist(),[-1,-1]);self.assertEqual(weights[1].tolist(),[0.,0.])

    @unittest.skipIf(torch is None, 'PyTorch is required for CPU parity')
    def test_cpu_situ_exact_source(self):
        src=source_snapshot('vllm/model_executor/layers/activation.py')
        cls=next(x for x in ast.parse(src.read_text()).body if isinstance(x,ast.ClassDef) and x.name=='SituAndMul')
        fn=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='forward_native')
        namespace={'torch':torch};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(src),'exec'),namespace)
        gate=torch.tensor([-100.,0.,3.,100.]);up=torch.tensor([5.,-100.,2.,100.])
        actual=namespace[fn.name](SimpleNamespace(beta=4.,linear_beta=25.),torch.cat([gate,up]))
        expected=100*torch.tanh(gate/4)*torch.sigmoid(gate)*torch.tanh(up/25)
        torch.testing.assert_close(actual,expected)
        self.assertTrue(torch.all(actual.abs()<=100))

    @unittest.skipIf(torch is None, 'PyTorch is required for CPU parity')
    def test_cpu_absorbed_mla_and_vha(self):
        torch.manual_seed(5)
        q=torch.randn(3,4,2,dtype=torch.float64); qr=torch.randn(3,4,1,dtype=torch.float64)
        latent=torch.randn(7,5,dtype=torch.float64); rope=torch.randn(7,1,dtype=torch.float64)
        wk=torch.randn(4,5,2,dtype=torch.float64);wv=torch.randn(4,5,3,dtype=torch.float64)
        sink=torch.randn(4,dtype=torch.float64); scale=3**-.5
        expanded_k=torch.einsum('sk,hkd->shd',latent,wk)
        expanded_v=torch.einsum('sk,hkv->shv',latent,wv)
        score=(torch.einsum('thd,shd->ths',q,expanded_k)+torch.einsum('thr,sr->ths',qr,rope))*scale
        absorbed_q=torch.einsum('thd,hkd->thk',q,wk)
        absorbed_score=(torch.einsum('thk,sk->ths',absorbed_q,latent)+torch.einsum('thr,sr->ths',qr,rope))*scale
        torch.testing.assert_close(score,absorbed_score)
        def attn_weights(s): return torch.cat([s,sink[None,:,None].expand(s.shape[0],-1,1)],dim=-1).softmax(-1)[...,:-1]
        expected=torch.einsum('ths,shv->thv',attn_weights(score),expanded_v)
        out=torch.einsum('ths,sk->thk',attn_weights(absorbed_score),latent)
        actual=torch.einsum('thk,hkv->thv',out,wv)
        torch.testing.assert_close(actual,expected)
        u=torch.randn(4,2,dtype=torch.float64);v=torch.randn(4,2,dtype=torch.float64)
        folded=torch.eye(4,dtype=torch.float64)+v@u.T
        torch.testing.assert_close(folded@actual,actual+v@(u.T@actual))
