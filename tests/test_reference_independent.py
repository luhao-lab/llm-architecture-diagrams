"""Independent review of expanded executable references using pinned source slices.

The expected path executes upstream function bodies selected from content-addressed
source snapshots.  No expected path calls a standard reference implementation.
All fixtures are reduced, synthetic CPU tests, not checkpoint or kernel tests.
"""
import ast
import copy
import hashlib
import importlib.util
import json
import math
import unittest
from types import SimpleNamespace


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional numerical dependency")
class IndependentReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        from llm_architecture_diagrams.benchmarks.blind import source_functions
        cls.source_functions = staticmethod(source_functions)

    def assert_close(self, actual, expected, *, atol=2e-5, rtol=2e-5):
        self.torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)

    def variables(self, values):
        return [value.detach().clone().requires_grad_() for value in values]

    def assert_grads(self, outputs, inputs, original_outputs, original_inputs):
        torch = self.torch
        actual = torch.autograd.grad(sum(x.float().square().mean() for x in outputs), inputs)
        expected = torch.autograd.grad(sum(x.float().square().mean() for x in original_outputs), original_inputs)
        for a, b in zip(actual, expected):
            self.assert_close(a, b, atol=3e-5, rtol=3e-5)

    def test_qwen_gdn_recurrence_chunk_and_gradients(self):
        from llm_architecture_diagrams.reference.recurrent import GatedDeltaRule
        torch = self.torch
        src = self.source_functions("modeling_qwen3_5.py", {
            "l2norm", "torch_recurrent_gated_delta_rule", "torch_chunk_gated_delta_rule"},
            sha256="80ae053db19ba6e1e7e0a2a77de13e59e0f2617e10ea3b8908ec743eaba4b17b")
        src["is_torchdynamo_exporting"] = lambda: False
        torch.manual_seed(522)
        shape = (2, 7, 2, 4)
        values = [torch.randn(shape), torch.randn(shape), torch.randn(2, 7, 4, 3),
                  -torch.rand(2, 7, 4), torch.rand(2, 7, 4), torch.randn(2, 4, 4, 3)]
        values[1][:, 0] *= 1e-4  # near-zero keys stress the exact epsilon convention
        for normalized in (False, True):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(normalized=normalized, dtype=dtype):
                    model = GatedDeltaRule(2, 4, 4, 3, normalize=normalized)
                    converted = [v.to(dtype) for v in values[:-1]] + [values[-1]]
                    ref, oracle = self.variables(converted), self.variables(converted)
                    actual = model(*ref)
                    expected = src["torch_recurrent_gated_delta_rule"](*oracle[:5], initial_state=oracle[5],
                                      output_final_state=True, use_qk_l2norm_in_kernel=normalized)
                    parallel = src["torch_chunk_gated_delta_rule"](*oracle[:5], chunk_size=4, initial_state=oracle[5],
                                      output_final_state=True, use_qk_l2norm_in_kernel=normalized)
                    for a, b in zip(actual, expected):
                        self.assert_close(a, b, atol=3e-5, rtol=3e-5)
                    for a, b in zip(actual, parallel):
                        self.assert_close(a, b, atol=.008 if dtype == torch.bfloat16 else 3e-5,
                                          rtol=.008 if dtype == torch.bfloat16 else 3e-5)
                    self.assertEqual(actual[1].dtype, torch.float32)
                    first, state = model(*(x[:, :3] for x in ref[:5]), ref[5])
                    last, state = model(*(x[:, 3:] for x in ref[:5]), state)
                    self.assert_close(torch.cat([first, last], dim=1), actual[0])
                    self.assert_close(state, actual[1])
                    if dtype == torch.float32:
                        self.assert_grads(actual, ref, expected, oracle)

    def test_glm_keywise_kda_source_and_gradients(self):
        from llm_architecture_diagrams.reference.recurrent import GatedDeltaRule
        torch = self.torch
        src = self.source_functions("modeling_glm5_next.py", {"l2norm", "recurrent_kimi_delta_attention"},
                  sha256="ae1346cc65049a5e10707e3a4a8db6cc2a04f47c4d73d2ab4c56cdf9a29a7044")
        torch.manual_seed(212)
        shape = (2, 6, 3, 4)
        model = GatedDeltaRule(3, 3, 4, 5, keywise=True, normalize=True)
        values = [torch.randn(shape), torch.randn(shape), torch.randn(2, 6, 3, 5),
                  -torch.rand(shape), torch.rand(2, 6, 3), torch.randn(2, 3, 4, 5)]
        ref, oracle = self.variables(values), self.variables(values)
        actual = model(*ref)
        expected = src["recurrent_kimi_delta_attention"](*oracle[:5], initial_state=oracle[5],
                            output_final_state=True, use_qk_l2norm_in_kernel=True)
        for a, b in zip(actual, expected):
            self.assert_close(a, b)
        self.assert_grads(actual, ref, expected, oracle)

    def test_nemotron_scan_pinned_chunk_source(self):
        from llm_architecture_diagrams.reference.recurrent import Mamba2SelectiveScan
        torch = self.torch
        src = self.source_functions("modeling_nemotron_h.py", {
            "pad_tensor_by_size", "reshape_into_chunks", "segment_sum", "mamba2_chunk_scan"},
            sha256="a49ac88809f5935d2a25224e0f38c808dfb82a7d5129a8f5e41e6866b3d0a133")
        torch.manual_seed(23)
        B, T, H, P, G, N = 2, 7, 4, 3, 2, 5
        values = [torch.randn(B,T,H,P), torch.randn(B,T,H), -torch.rand(H)-.1,
                  torch.randn(B,T,G,N), torch.randn(B,T,G,N), torch.randn(H),
                  torch.randn(H), torch.randn(B,H,P,N)]
        model = Mamba2SelectiveScan(H, P, G, N, dt_limit=(.03, .7))
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                inputs = [v.to(dtype) if i in (0,1,3,4) else v for i,v in enumerate(values)]
                ref, oracle = self.variables(inputs), self.variables(inputs)
                actual = model(*ref)
                expected = src["mamba2_chunk_scan"](*oracle[:5], 4, D=oracle[5], dt_bias=oracle[6],
                         initial_states=oracle[7], dt_softplus=True, dt_limit=(.03,.7), return_final_states=True)
                for a, b in zip(actual, expected):
                    self.assert_close(a, b, atol=4e-5, rtol=4e-5)
                if dtype == torch.float32:
                    self.assert_grads(actual, ref, expected, oracle)

    def _source_attention(self, kind, dtype, past, training):
        from llm_architecture_diagrams.reference.attention_variants import GQAVariant, causal_window_mask
        torch = self.torch
        qwen = kind == "qwen"
        if qwen:
            src = self.source_functions("modeling_qwen3_5.py", {
                "apply_rotary_pos_emb", "rotate_half", "repeat_kv", "eager_attention_forward"},
                {("Qwen3_5Attention", "forward"): "source_forward", ("Qwen3_5RMSNorm", "forward"): "source_norm",
                 ("Qwen3_5RMSNorm", "_norm"): "source_norm_inner"},
                sha256="80ae053db19ba6e1e7e0a2a77de13e59e0f2617e10ea3b8908ec743eaba4b17b")
        else:
            src = self.source_functions("modeling_gpt_oss.py", {
                "_apply_rotary_emb", "apply_rotary_pos_emb", "repeat_kv", "eager_attention_forward"},
                {("GptOssAttention", "forward"): "source_forward"},
                sha256="c5e56488731c1964f70d2c216d48e45b24a61f68e744de5f96c6d5298d164ceb")
        src["ALL_ATTENTION_FUNCTIONS"] = SimpleNamespace(get_interface=lambda _, eager: eager)
        B,T,D,H,KV,P = 2, 3, 18, 4, 2, 8
        torch.manual_seed(349)
        model = GQAVariant(D,H,KV,P, bias=not qwen, qk_norm_eps=1e-6 if qwen else None,
                           norm_style="offset" if qwen else "standard", output_gate=qwen, sink=not qwen,
                           rope_factors_half=not qwen, dropout=.3, dtype=dtype).train(training)
        with torch.no_grad():
            if qwen:
                model.q_norm.weight.normal_(std=.3)
                model.k_norm.weight.normal_(std=.3)
            else:
                model.core.sinks.copy_(torch.tensor([.7, -1.6, .3, 1.2], dtype=dtype))
        expected_model = copy.deepcopy(model)
        view = SimpleNamespace(q_proj=expected_model.q_proj, k_proj=expected_model.k_proj,
            v_proj=expected_model.v_proj, o_proj=expected_model.o_proj, head_dim=P,
            num_key_value_groups=H//KV, layer_idx=1, scaling=P**-.5, attention_dropout=.3,
            training=training, sliding_window=2 if not qwen else None,
            config=SimpleNamespace(_attn_implementation="eager"))
        if qwen:
            def source_norm(norm):
                norm_view = SimpleNamespace(eps=norm.eps, weight=norm.weight)
                norm_view._norm = lambda x: src["source_norm_inner"](norm_view, x)
                return lambda x: src["source_norm"](norm_view, x)
            view.q_norm, view.k_norm = source_norm(expected_model.q_norm), source_norm(expected_model.k_norm)
        else:
            view.sinks = expected_model.core.sinks
        x = torch.randn(B,T,D,dtype=dtype,requires_grad=True)
        original_x = x.detach().clone().requires_grad_()
        phase = torch.randn(B,T,2 if qwen else 4)
        if qwen:
            # For Qwen rotate only first four of eight head coordinates.
            phase = torch.cat([phase,phase],dim=-1)
        cos,sin = phase.cos().to(dtype),phase.sin().to(dtype)
        old_k, old_v = [torch.randn(B,KV,past,P,dtype=dtype) for _ in range(2)]
        window = None if qwen else 2
        mask = causal_window_mask(B,T,past,window_size=window,dtype=dtype)
        # Independent mask verification, rather than accepting helper mistakes on both paths.
        expected_mask = torch.full((B,1,T,past+T),float("-inf"),dtype=dtype)
        for i in range(T):
            p = past+i
            expected_mask[:,:,i,0 if window is None else max(0,p-window+1):p+1] = 0
        self.assert_close(mask,expected_mask)
        class Cache:
            def update(self,k,v,layer_idx,**kwargs):
                self.key = torch.cat([old_k,k],dim=2)
                self.value = torch.cat([old_v,v],dim=2)
                return self.key,self.value
        cache=Cache()
        torch.manual_seed(809)
        expected, weights = src["source_forward"](view,original_x,(cos,sin),expected_mask,cache)
        torch.manual_seed(809)
        actual, probs, key, val = model(x,cos,sin,mask,old_k,old_v)
        for a,b in ((actual,expected),(probs,weights),(key,cache.key),(val,cache.value)):
            self.assert_close(a,b,atol=.004 if dtype==torch.bfloat16 else 2e-5,
                              rtol=.004 if dtype==torch.bfloat16 else 2e-5)
        if dtype==torch.float32:
            self.assert_grads((actual,probs),(x,*model.parameters()),
                              (expected,weights),(original_x,*expected_model.parameters()))

    def test_qwen_partial_rope_offset_norm_gated_projection(self):
        for dtype in (self.torch.float32,self.torch.bfloat16):
            for past, training in ((0,False),(4,False),(4,True)):
                with self.subTest(dtype=dtype,past=past,training=training):
                    self._source_attention("qwen",dtype,past,training)

    def test_gpt_oss_sink_native_precision_window_and_dropout(self):
        for dtype in (self.torch.float32,self.torch.bfloat16):
            for past,training in ((0,False),(4,False),(4,True)):
                with self.subTest(dtype=dtype,past=past,training=training):
                    self._source_attention("gpt",dtype,past,training)

    def test_gemma_geglu_pinned_forward_and_gradient(self):
        from llm_architecture_diagrams.reference.ffn import GeGLU
        torch=self.torch
        src=self.source_functions("modeling_gemma2.py",set(),{("Gemma2MLP","forward"):"forward"},
                sha256="79611ed9e2e55a2106c4c07da56d35cec98f919ea616bcfe14c9ecd3b8939b06")
        torch.manual_seed(199)
        model=GeGLU(9,17,approximate="tanh")
        original=copy.deepcopy(model)
        view=SimpleNamespace(gate_proj=original.gate_proj,up_proj=original.up_proj,down_proj=original.down_proj,
                             act_fn=lambda x:torch.nn.functional.gelu(x,approximate="tanh"))
        x=torch.randn(2,4,9,requires_grad=True)
        old=x.detach().clone().requires_grad_()
        a,b=model(x),src["forward"](view,old)
        self.assert_close(a,b)
        self.assert_grads((a,),(x,*model.parameters()),(b,),(old,*original.parameters()))

    def test_gpt_oss_router_clipping_and_interleaved_expert_weights(self):
        from llm_architecture_diagrams.reference.ffn import ClippedSwiGLU
        from llm_architecture_diagrams.reference.routing import ComposableExpertBank, LogitTopKRouter
        torch=self.torch
        src=self.source_functions("modeling_gpt_oss.py",set(),{("GptOssTopKRouter","forward"):"router",
             ("GptOssExperts","forward"):"expert",("GptOssExperts","_apply_gate"):"gate"},
                sha256="c5e56488731c1964f70d2c216d48e45b24a61f68e744de5f96c6d5298d164ceb")
        H,W,E,K=8,11,4,2
        torch.manual_seed(280)
        router=LogitTopKRouter(H,E,K,bias=True)
        bank=ComposableExpertBank([ClippedSwiGLU(H,W,limit=1.3,alpha=1.702,up_offset=1.,bias=True)
                                  for _ in range(E)])
        r=copy.deepcopy(router)
        # Source checkpoint packs interleaved gate/up channels and transposed weights;
        # build independently from standard parameters, retaining autograd.
        original=copy.deepcopy(bank)
        experts=original.experts
        gateup=torch.stack([torch.stack((e.gate_proj.weight.T,e.up_proj.weight.T),dim=-1).flatten(-2)
                            for e in experts]); gatebias=torch.stack([
                    torch.stack((e.gate_proj.bias,e.up_proj.bias),dim=-1).flatten() for e in experts])
        down=torch.stack([e.down_proj.weight.T for e in experts]); downbias=torch.stack([e.down_proj.bias for e in experts])
        view=SimpleNamespace(num_experts=E,gate_up_proj=gateup,gate_up_proj_bias=gatebias,
                             down_proj=down,down_proj_bias=downbias,alpha=1.702,limit=1.3)
        view._apply_gate=lambda z:src["gate"](view,z)
        x=(torch.randn(12,H)*5).requires_grad_()
        other=x.detach().clone().requires_grad_()
        actual=router(x)
        expected=src["router"](SimpleNamespace(weight=r.projection.weight,bias=r.projection.bias,top_k=K),other)
        for a,b in zip(actual,expected):
            self.assert_close(a,b)
        output=bank(x,actual[2],actual[1])
        oracle=src["expert"](view,other,expected[2],expected[1])
        self.assert_close(output,oracle)
        self.assertEqual(set(actual[2].flatten().tolist()),set(range(E)),
                         "All expert parameters must receive gradients in this fixture")
        self.assert_grads((output,actual[0]),(x,*router.parameters(),*bank.parameters()),
                          (oracle,expected[0]),(other,*r.parameters(),*original.parameters()))

    def test_inkling_previous_pass_messages_and_distinct_cache_slots(self):
        """Execute pinned model's scheduler with synthetic (not real) layers.

        A fixture layer depends on old residual blocks, its own past state,
        and earlier-pass messages, making accidental loop continuation,
        stale messages, and wrong cache indices observable.
        """
        from llm_architecture_diagrams.reference.blocks import InklingResetLoop
        torch=self.torch
        src=self.source_functions("modeling_inkling2_loop.py",set(),
                   {("Inkling2LoopTextModel","forward"):"forward"},
                   sha256="ce9e8398b96e2fd0a4afb4eab5dd182dc4eda810f9e849a3ba7fb3cc29fd387d")
        src.update(copy=copy, get_relative_distance=lambda *a,**kw:None,
                   MoeModelOutputWithPast=SimpleNamespace)
        N,START,END,LOOPS,BS=8,2,6,3,2
        class Fixture(torch.nn.Module):
            def __init__(self,i):
                super().__init__()
                self.idx=i
                self.gain=torch.nn.Parameter(torch.tensor((i+1)*.071))
            def forward(self,hidden,blocks,messages,state):
                # Every invocation reads its cache slot and prior state but writes
                # a unique, content-sensitive value. No implementation-owned math.
                update=hidden*self.gain+blocks.sum(-2)*(.01*(self.idx+1))
                if messages is not None:
                    update=update+.12*messages
                if state is not None:
                    update=update+.25*state
                return hidden+update,update
        def messages(blocks,previous_hidden,core_idx):
            return previous_hidden*(core_idx+1)+blocks.sum(-2)*.2
        torch.manual_seed(3493)
        model=InklingResetLoop([Fixture(i) for i in range(N)],START,END,LOOPS,BS,messages)
        original=copy.deepcopy(model.layers)
        class Cache:
            def __init__(self,layers): self.layers=list(layers)
        class OriginalLayer:
            attention_type="full_attention"
            def __init__(self,i,layer):
                self.i,self.layer=i,layer
                self.is_block_boundary=(i%BS==0)
                self.seen=[]
            def __call__(self,hidden,blocks,message=None,*,cache,cache_offset=0,**kwargs):
                slot=self.i+cache_offset
                self.seen.append(slot)
                output,cache.layers[slot]=self.layer(hidden,blocks,message,cache.layers[slot])
                return output
        layers=[OriginalLayer(i,m) for i,m in enumerate(original)]
        collected={}
        def final_input(blocks,hidden):
            collected["blocks"]=blocks
            return (hidden,)
        view=SimpleNamespace(config=SimpleNamespace(loop_layer_index_start=START,loop_layer_index_end=END,
                num_hidden_layers=N,loop_num_passes=LOOPS),layers=layers,message_input=messages,
                norm=lambda x:x,final_input=final_input)
        x=torch.randn(2,3,5,requires_grad=True)
        orig_x=x.detach().clone().requires_grad_()
        cache=Cache([None]*N)  # original prefill expands physical slots for later passes
        expected=src["forward"](view,inputs_embeds=orig_x,position_ids=torch.arange(3).unsqueeze(0),
                  attention_mask={"full_attention":None,"sliding_attention":None,"linear_attention":None},
                  cache=cache)
        y,blocks,state=model(x)
        self.assert_close(y,expected.last_hidden_state)
        self.assert_close(blocks,collected["blocks"])
        self.assertEqual(len(state),N+(END-START)*(LOOPS-1))
        self.assertEqual(len(cache.layers),len(state))
        for a,b in zip(state,cache.layers): self.assert_close(a,b)
        # Prove no recurrent/executed step accidentally borrows another step's cache.
        seen=sum((l.seen for l in layers),[])
        self.assertEqual(sorted(seen),list(range(len(state))))
        self.assert_grads((y,),(x,*model.parameters()),(expected.last_hidden_state,),(orig_x,*original.parameters()))
        # A second invocation with all state slots populated must use distinct
        # cached values instead of expanding or resetting them.
        x2=torch.randn_like(x)
        y2,blocks2,state2=model(x2,state)
        expected2=src["forward"](view,inputs_embeds=x2,position_ids=torch.arange(3,6).unsqueeze(0),
                  attention_mask={"full_attention":None,"sliding_attention":None,"linear_attention":None},cache=cache)
        self.assert_close(y2,expected2.last_hidden_state)
        self.assert_close(blocks2,collected["blocks"])
        for a,b in zip(state2,cache.layers): self.assert_close(a,b)

    def test_inkling_attention_residual_message_gate_pinned_source(self):
        from llm_architecture_diagrams.reference.blocks import BlockAttentionResidual, MessageAttentionResidual, MessageGate
        torch=self.torch
        src=self.source_functions("modeling_inkling2_loop.py",{"repeat_kv","eager_attention_forward"},
                  {("Inkling2LoopBlockAttentionResidual","forward"):"depth_forward",
                   ("Inkling2LoopMessageAttentionResidual","forward"):"message_forward",
                   ("Inkling2LoopMessageGate","forward"):"gate_forward",
                   ("Inkling2LoopUnweightedRMSNorm","forward"):"norm_forward"},
                  sha256="ce9e8398b96e2fd0a4afb4eab5dd182dc4eda810f9e849a3ba7fb3cc29fd387d")
        src["ALL_ATTENTION_FUNCTIONS"]=SimpleNamespace(get_interface=lambda _,eager:eager)
        torch.manual_seed(1120)
        model=BlockAttentionResidual(9,num_queries=3)
        msg=MessageAttentionResidual(9,4)
        gate=MessageGate(9,3)
        with torch.no_grad():
            model.query.normal_()
            msg.query.normal_()
        originals=[copy.deepcopy(m) for m in (model,msg,gate)]
        def view(m):
            norm=SimpleNamespace(variance_epsilon=1e-6)
            return SimpleNamespace(norm=lambda x:src["norm_forward"](norm,x),query=m.query,
                    config=SimpleNamespace(_attn_implementation="eager"),num_key_value_groups=1,training=False)
        values=[torch.randn(2,3,2,9),torch.randn(2,3,9)]
        actual_inputs,oracle_inputs=self.variables(values),self.variables(values)
        actual,expected=model(*actual_inputs),src["depth_forward"](view(originals[0]),*oracle_inputs)
        for a,b in zip(actual,expected): self.assert_close(a,b)
        self.assert_grads(actual,(*actual_inputs,*model.parameters()),
                          expected,(*oracle_inputs,*originals[0].parameters()))
        actual_message=msg(*actual_inputs,2)
        expected_message=src["message_forward"](view(originals[1]),*oracle_inputs,2)
        self.assert_close(actual_message,expected_message)
        norm=SimpleNamespace(variance_epsilon=1e-6)
        gate_view=SimpleNamespace(norm=lambda x:src["norm_forward"](norm,x),
                         down_proj=originals[2].down_proj,forget_gate_proj=originals[2].forget_gate_proj,
                         message_gate_proj=originals[2].message_gate_proj)
        actual=gate(actual_inputs[1],actual_message[...,2,:]); expected=src["gate_forward"](gate_view,oracle_inputs[1],expected_message[...,2,:])
        self.assert_close(actual,expected)
        self.assert_grads((actual,),(*actual_inputs,*msg.parameters(),*gate.parameters()),
                          (expected,),(*oracle_inputs,*originals[1].parameters(),*originals[2].parameters()))

    def test_engram_hash_dead_token_boundary_and_chunk_state(self):
        from llm_architecture_diagrams.reference.blocks import EngramHash
        torch=self.torch
        src=self.source_functions("engram.py",set(),{("NgramHashState","forward"):"forward"},
            sha256="11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897")
        # Same supplied token map, primes, multipliers and offsets. We test the
        # exact hashing/DEAD handling, not tokenizer normalization/layout generation.
        token_map=torch.tensor([1,7,4,4,5,9,6,10,2,12])
        primes=torch.tensor([[[13,17],[19,23]],[[29,31],[37,41]]])
        offsets=torch.cat([torch.zeros(2,1,dtype=torch.long),primes.flatten(1).cumsum(1)[:,:-1]],dim=1)
        multipliers=torch.tensor([[297,63,73],[97,115,381]])
        model=EngramHash(token_map,multipliers,primes,offsets,pad_id=1)
        view=SimpleNamespace(token_map=token_map,multipliers=multipliers,primes=primes,offsets=offsets,
                            pad_id=1,cache=torch.empty(2,8,dtype=torch.long),DEAD=-1,
                            layout=SimpleNamespace(max_ngram_size=3))
        ids=torch.tensor([[1,2,3,4,5,6,7],[9,8,1,0,4,2,3]])
        mask=torch.tensor([[True,True,False,False,True,True,True],[False,True,True,True,False,True,True]])
        first,state=model(ids[:,:3],None,mask[:,:3]); expected1=src["forward"](view,ids[:,:3],0,mask[:,:3])
        second,state=model(ids[:,3:5],state,mask[:,3:5]); expected2=src["forward"](view,ids[:,3:5],3,mask[:,3:5])
        third,state=model(ids[:,5:],state,mask[:,5:]); expected3=src["forward"](view,ids[:,5:],5,mask[:,5:])
        for a,b in zip((first,second,third),(expected1,expected2,expected3)): self.assert_close(a,b)
        full,final=model(ids,None,mask)
        self.assert_close(torch.cat([first,second,third],dim=1),full)
        self.assert_close(final,state)
        self.assert_close(final,view.cache[:,:ids.shape[1]][:,-2:])

    def test_engram_signed_sqrt_write_original_gradients_and_mask(self):
        from llm_architecture_diagrams.reference.blocks import EngramMemory
        torch=self.torch
        src=self.source_functions("model.py",set(),{("Engram","forward"):"forward"},
                        sha256="e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d")
        torch.manual_seed(987)
        for dtype in (torch.float32,torch.bfloat16):
            with self.subTest(dtype=dtype):
                model=EngramMemory(23,4,3,9,3,dtype=dtype)
                with torch.no_grad():
                    model.q_weight.normal_(); model.k_weight.normal_()
                original=copy.deepcopy(model)
                # Source uses ordinary table lookup here in lieu of distributed sharding.
                view=SimpleNamespace(embed=original.embed,wkv=original.wkv,dim=9,hc_mult=3,
                                    q_weight=original.q_weight,k_weight=original.k_weight,eps=1e-6,clamp_value=1e-6)
                x=torch.randn(2,5,3,9,dtype=dtype,requires_grad=True)
                other=x.detach().clone().requires_grad_()
                ids=torch.randint(23,(2,5,4)); mask=torch.rand(2,5)>.4
                actual=model(x,ids,mask); expected=src["forward"](view,other,ids,mask)
                self.assert_close(actual,expected)
                self.assert_close(actual[~mask],x[~mask])
                if dtype==torch.float32:
                    self.assert_grads((actual,),(x,*model.parameters()),(expected,),(other,*original.parameters()))

    def test_sparse_topk_and_hierarchical_candidate_source(self):
        from llm_architecture_diagrams.reference.sparse_attention import select_topk, select_candidate_blocks
        torch=self.torch
        ds=self.source_functions("modeling_deepseek_v32.py",{"select_topk_indices"},
            sha256="9b9d9ea1a8a785883cf80e3a36c4e7b14a38338cd6d80363f47d1f8c404b34f0")
        v41=self.source_functions("model.py",{"select_candidate_blocks"},
            sha256="e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d")
        # Difficult shape: partial last block, empty early query, reused block
        # masks across later query widths, more selected slots than current KV.
        torch.manual_seed(9308)
        values=torch.randn(2,6,11)
        lengths=torch.tensor([0,1,3,4,6,11]).view(1,6,1)
        visible=torch.arange(11)<lengths
        masked=values.masked_fill(~visible,-torch.inf)
        candidate_expected=v41["select_candidate_blocks"](masked,lengths,3,4)
        candidate=select_candidate_blocks(masked,lengths,3,4)
        self.assert_close(candidate,candidate_expected)
        for budget in (0,1,6,15):
            expected=ds["select_topk_indices"](masked.masked_fill(~candidate_expected,-torch.inf),budget)
            expected=torch.nn.functional.pad(expected,(0,budget-expected.shape[-1]),value=-1).to(torch.int32)
            actual=select_topk(values,visible & candidate,budget)
            self.assert_close(actual,expected)
            # V4.1's position-order contract must neither duplicate nor unmask
            # future positions after block-level candidate selection.
            ordered=select_topk(values,visible & candidate,budget,position_order=True)
            for batch in range(2):
                for token in range(6):
                    got=ordered[batch,token]; got=got[got>=0]
                    self.assertTrue(torch.equal(got,got.sort().values))
                    self.assertTrue(torch.equal(got,actual[batch,token][actual[batch,token]>=0].sort().values))
                    self.assertTrue(bool((got<lengths[0,token,0]).all()))

    def test_v41_compressor_chunk_boundary_and_no_group_state(self):
        """Compare the exact unrotated V4.1 pool including short prefill."""
        from llm_architecture_diagrams.reference.sparse_attention import SoftmaxPoolCompressor
        torch=self.torch
        src=self.source_functions("model.py",set(),{("Compressor","forward"):"pool",("RMSNorm","forward"):"norm"},
              sha256="e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d")
        torch.manual_seed(9214)
        for ratio in (1,4):
            for dtype in (torch.float32,torch.bfloat16):
                with self.subTest(ratio=ratio,dtype=dtype):
                    model=SoftmaxPoolCompressor(9,6,ratio,dtype=dtype)
                    original=copy.deepcopy(model)
                    norm=SimpleNamespace(weight=original.norm.weight,eps=original.norm.eps)
                    view=SimpleNamespace(compress_ratio=ratio,wkv=original.wkv,wgate=original.wgate,
                            norm=lambda x:src["norm"](norm,x),kv_state=torch.zeros(2,ratio,6),
                            score_state=torch.full((2,ratio,6),-torch.inf))
                    x=torch.randn(2,11,9,dtype=dtype)
                    st=None; pieces=[]; pos=0
                    # The first prefill is shorter than the pooling group;
                    # thereafter source receives single-token decode inputs.
                    for t in [2]+[1]*9:
                        chunk=x[:,pos:pos+t]
                        act,st=model(chunk,st)
                        exp=src["pool"](view,chunk,pos)
                        if exp is None:
                            self.assertEqual(act.shape[1],0)
                        else:
                            self.assert_close(act,exp)
                        pieces.append(act); pos+=t
                    full,last=model(x)
                    self.assert_close(torch.cat(pieces,1),full)
                    if ratio>1:
                        self.assert_close(st.tail_value,last.tail_value)
                        self.assert_close(st.tail_score,last.tail_score)
                        self.assertEqual(st.tail_value.shape[1],11%ratio)

    def test_deepseek_v4_hash_vs_v41_score_and_predown_precision(self):
        """Execute the original V4 and V4.1 gate/expert paths independently."""
        from llm_architecture_diagrams.reference.deepseek_routing import (DeepSeekHashRouter,
                                                    DeepSeekScoreRouter,DeepSeekWeightedExpert)
        torch=self.torch
        sources=("ce962f1face79d4f633d36436576214057a7e11443c9789935e1deb5c6cd1d71",
                 "e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d")
        for version,sha in zip(("v4","v41"),sources):
            src=self.source_functions("model.py",set(),{("Gate","forward"):"gate",("Expert","forward"):"expert"},
                                      sha256=sha)
            src["linear"]=torch.nn.functional.linear
            for dtype in (torch.float32,torch.bfloat16):
                with self.subTest(version=version,dtype=dtype):
                    torch.manual_seed(347)
                    kwargs=dict(score_function="sqrtsoftplus",temperature=1. if version=="v4" else 1.8,
                                scale=2.3,normalize=True,eps=0. if version=="v4" else 1e-20)
                    if version=="v4":
                        model=DeepSeekHashRouter(7,5,2,13,**kwargs)
                        with torch.no_grad():
                            model.token_to_experts.copy_(torch.stack([torch.arange(13)%5,(torch.arange(13)+2)%5],-1))
                    else:
                        model=DeepSeekScoreRouter(7,5,2,**kwargs)
                        with torch.no_grad(): model.correction_bias.copy_(torch.tensor([2.,-.3,.25,-2.,1.]))
                    old=copy.deepcopy(model)
                    expert=DeepSeekWeightedExpert(7,9,limit=1.2,dtype=dtype)
                    other_expert=copy.deepcopy(expert)
                    x=(torch.randn(6,7,dtype=dtype)*4).requires_grad_(); other=x.detach().clone().requires_grad_()
                    ids=torch.tensor([0,4,6,12,11,8]); view=SimpleNamespace(weight=old.projection.weight,score_func="sqrtsoftplus",
                                       route_scale=2.3,topk=2)
                    if version=="v4":
                        view.hash=True; view.bias=None; view.tid2eid=old.token_to_experts.long()
                        expected=src["gate"](view,other,ids); _,weights,indices=model(x,ids)
                        self.assert_close(indices,model.token_to_experts[ids].long())
                    else:
                        view.gate_temp=1.8; view.norm_topk_prob=True; view.bias=old.correction_bias; view.bias_vl=None
                        expected=src["gate"](view,other); _,weights,indices=model(x)
                    self.assert_close(weights,expected[0]); self.assert_close(indices,expected[1])
                    # FP32 routing weight must be applied to intermediate before
                    # reduction to BF16, not to already down-projected activations.
                    expert_view=SimpleNamespace(w1=other_expert.gate_proj,w3=other_expert.up_proj,
                                                w2=other_expert.down_proj,swiglu_limit=1.2)
                    actual=expert(x,weights[:,0,None]); expected_out=src["expert"](expert_view,other,expected[0][:,0,None])
                    self.assert_close(actual,expected_out)
                    if dtype==torch.float32:
                        # Hard score correction controls selection and receives no
                        # gradient; compare only mathematically differentiable weights.
                        self.assert_grads((actual,weights),(x,model.projection.weight,*expert.parameters()),
                              (expected_out,expected[0]),(other,old.projection.weight,*other_expert.parameters()))

    def test_gpt_oss_real_head_yarn_and_window_schedule(self):
        """Actual-config positional arithmetic; do not allocate real checkpoint tensors."""
        from llm_architecture_diagrams.paths import ROOT
        from llm_architecture_diagrams.reference.gpt_oss_model import HalfYarnRotaryEmbedding, build_gpt_oss_model
        torch=self.torch
        rope_file=ROOT/"data/reference/sources/modeling_rope_utils.py"
        self.assertEqual(hashlib.sha256(rope_file.read_bytes()).hexdigest(),
                        "5b3fbc516d1448db9d8b4bc0539377e07729b4c9c2fd58a1a7dde2a54284bcca")
        tree=ast.parse(rope_file.read_text())
        funcs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in
               ("_compute_yarn_parameters","yarn_get_mscale")]
        for n in funcs:
            n.returns=None
            for a in ast.walk(n.args):
                if isinstance(a,ast.arg): a.annotation=None
        ns={"math":math,"torch":torch}
        exec(compile(ast.Module(body=funcs,type_ignores=[]),str(rope_file),"exec"),ns)
        source=self.source_functions("modeling_gpt_oss.py",set(),
            {("GptOssRotaryEmbedding","forward"):"rope_forward"},
            sha256="c5e56488731c1964f70d2c216d48e45b24a61f68e744de5f96c6d5298d164ceb")
        for name in ("gpt_oss_20b","gpt_oss_120b"):
            cfg=json.loads((ROOT/"data/models"/name/"config.json").read_text())
            rope_parameters={"rope_theta":cfg["rope_theta"],**cfg["rope_scaling"]}
            view=SimpleNamespace(rope_parameters=rope_parameters, hidden_size=cfg["hidden_size"],
                    head_dim=cfg["head_dim"],num_attention_heads=cfg["num_attention_heads"],
                    max_position_embeddings=cfg["max_position_embeddings"],standardize_rope_params=lambda:None)
            freq,scale=ns["_compute_yarn_parameters"](view)
            rope=HalfYarnRotaryEmbedding(cfg["head_dim"],cfg["rope_theta"],cfg["rope_scaling"])
            self.assert_close(rope.inv_freq,freq)
            self.assertAlmostEqual(rope.scale,scale)
            positions=torch.tensor([[0,1,4095,4096,131071]])
            x=torch.zeros(1,5,1,dtype=torch.bfloat16)
            actual=rope(x,positions)
            expected=source["rope_forward"](SimpleNamespace(inv_freq=freq,attention_scaling=scale),x,positions)
            for a,b in zip(actual,expected): self.assert_close(a,b)
            # Actual-config Meta construction: inspect declared schedule and
            # unique parameter identity without performing model computation.
            model=build_gpt_oss_model(cfg,device="meta",dtype=torch.bfloat16)
            self.assertEqual(tuple(cfg["layer_types"]),model.stack.layer_types)
            self.assertTrue(all(layer.attention_norm.weight.dtype==torch.float32 for layer in model.stack.layers))
            self.assertEqual(model.execution_plan.state_nbytes({"B":1,"S":17}),
                         2*2*cfg["num_hidden_layers"]*cfg["num_key_value_heads"]*cfg["head_dim"]*17)

    def test_qwen_hybrid_text_mrope_and_mixed_state_plan(self):
        """Real-config mRoPE text reduction and explicit mixed state ownership."""
        from llm_architecture_diagrams.paths import ROOT
        from llm_architecture_diagrams.reference.primitives import RotaryEmbedding
        from llm_architecture_diagrams.reference.hybrid_model import build_hybrid_decoder
        torch=self.torch
        for name in ("qwen3_5_397b","qwen3_6_35b","qwen3_8_27b"):
            with self.subTest(name=name):
                raw=json.loads((ROOT/"data/models"/name/"config.json").read_text())
                cfg=raw.get("text_config",raw)
                moe=cfg["model_type"]=="qwen3_5_moe_text"
                if moe:
                    fname="modeling_qwen3_5_moe_expansion.py"; prefix="Qwen3_5MoeTextRotaryEmbedding"
                    digest="0d8c4de0515f57c1adb3016303b1b79370570cd2efd24911b5771302a453c3d0"
                else:
                    fname="modeling_qwen3_5.py";prefix="Qwen3_5TextRotaryEmbedding"
                    digest="80ae053db19ba6e1e7e0a2a77de13e59e0f2617e10ea3b8908ec743eaba4b17b"
                source=self.source_functions(fname,set(),{(prefix,"forward"):"forward",
                      (prefix,"compute_default_rope_parameters"):"frequency",(prefix,"recomposition_frequencies"):"recompose"},sha256=digest)
                rp=cfg["rope_parameters"]
                conf=SimpleNamespace(rope_parameters=rp,head_dim=cfg["head_dim"],hidden_size=cfg["hidden_size"],
                                     num_attention_heads=cfg["num_attention_heads"])
                freq,scale=source["frequency"](conf)
                view=SimpleNamespace(inv_freq=freq,attention_scaling=scale,mrope_section=rp.get("mrope_section",[11,11,10]))
                view.recomposition_frequencies=lambda z:source["recompose"](view,z)
                dim=int(cfg["head_dim"]*rp["partial_rotary_factor"])
                ref=RotaryEmbedding(dim,rp["rope_theta"])
                self.assert_close(ref.inv_freq,freq)
                # Text-only positions share temporal/height/width coordinates.
                positions=torch.tensor([[0,1,32767,100000]])
                x=torch.zeros(1,4,1,dtype=torch.bfloat16)
                expected=source["forward"](view,x,positions.unsqueeze(0).expand(3,-1,-1))
                actual=ref(x,positions)
                for a,b in zip(actual,expected): self.assert_close(a,b)
                # Preserve the entire checkpoint layer schedule, reduce widths
                # only so this verifies owner slots without a 397B module tree.
                reduced=dict(cfg,hidden_size=24,vocab_size=48,pad_token_id=None,head_dim=8,
                             num_attention_heads=4,num_key_value_heads=2,intermediate_size=29,
                             linear_num_key_heads=2,linear_num_value_heads=4,linear_key_head_dim=4,
                             linear_value_head_dim=3)
                if moe:
                    reduced.update(num_experts=4,num_experts_per_tok=2,moe_intermediate_size=11,
                                   shared_expert_intermediate_size=17)
                model=build_hybrid_decoder(reduced,device="meta",dtype=torch.bfloat16)
                plan=model.execution_plan
                schedule=cfg["layer_types"]
                self.assertEqual(plan.parameter_layers,len(schedule)); self.assertEqual(plan.execution_layers,len(schedule))
                n_full=schedule.count("full_attention");n_gdn=schedule.count("linear_attention")
                self.assertEqual(len(plan.slots),2*len(schedule))
                # Separate convolution and recurrent state, one logical K,V
                # cache per full-attention layer; recurrence is FP32, not BF16.
                expected_bytes=n_full*(2*2*13*8*2)+n_gdn*((2*2*4+4*3)*cfg["linear_conv_kernel_dim"]*2+4*4*3*4)
                self.assertEqual(plan.state_nbytes({"B":1,"S":13}),expected_bytes)
                self.assertEqual(model.execution_plan_for("train").state_nbytes({}),0)

    def test_nemotron_real_schedule_and_state_capacity_not_dense_decoder(self):
        from llm_architecture_diagrams.paths import ROOT
        from llm_architecture_diagrams.reference.nemotron_model import nemotron_execution_plan
        src=self.source_functions("configuration_nemotron_h.py",set(),
             {("NemotronHConfig","_pattern_to_list"):"pattern"},
             sha256="9ef5d8329720aedc02956e180d1c131fffe7e1390ef4606de508f6275324f532")
        expected={"nemotron_3_nano":(52,6,23,23),"nemotron_3_ultra":(108,12,48,48),
                  "nemotron_3_5_lightning":(52,6,23,23),"nemotron_3_5_super_vl":(88,8,40,40)}
        for name,(depth,attn,ssm,moe) in expected.items():
            raw=json.loads((ROOT/"data/models"/name/"config.json").read_text())
            c=raw.get("llm_config",raw.get("text_config",raw))
            schedule=c.get("layer_types") or c.get("layers_block_type")
            if schedule is None:
                schedule=src["pattern"](c["hybrid_override_pattern"])
            norm=lambda k:{"mamba":"linear_attention","attention":"full_attention"}.get(k,k)
            schedule=[norm(k) for k in schedule]
            self.assertEqual((len(schedule),schedule.count("full_attention"),schedule.count("linear_attention"),schedule.count("moe")),
                             (depth,attn,ssm,moe))
            plan=nemotron_execution_plan(raw,dtype="bfloat16")
            # Source each mixer is its own independent parameter layer;
            # count KV/SSM only, not a fictitious attention+FFN pair per layer.
            self.assertEqual((plan.parameter_layers,plan.execution_layers),(depth,depth))
            self.assertEqual(len(plan.slots),2*(ssm+attn))
            B,S=2,17
            conv=c["mamba_num_heads"]*c["mamba_head_dim"]+2*c["n_groups"]*c["ssm_state_size"]
            expected_bytes=B*(attn*(2*S*c["num_key_value_heads"]*c["head_dim"]*2)
                        +ssm*(conv*c["conv_kernel"]*2+c["mamba_num_heads"]*c["mamba_head_dim"]*c["ssm_state_size"]*4))
            self.assertEqual(plan.state_nbytes({"B":B,"S":S}),expected_bytes)
            self.assertEqual(nemotron_execution_plan(raw,phase="train").slots,())

    def test_nemotron_nope_pinned_attention_ignores_position_ids(self):
        from llm_architecture_diagrams.reference.nemotron_model import NoPEGQA
        torch=self.torch
        src=self.source_functions("modeling_nemotron_h.py",{"repeat_kv","eager_attention_forward"},
             {("NemotronHAttention","forward"):"forward"},
             sha256="a49ac88809f5935d2a25224e0f38c808dfb82a7d5129a8f5e41e6866b3d0a133")
        src["ALL_ATTENTION_FUNCTIONS"]=SimpleNamespace(get_interface=lambda name,eager:eager)
        torch.manual_seed(9872)
        for dtype in (torch.float32,torch.bfloat16):
            model=NoPEGQA(9,4,2,6,dtype=dtype).eval()
            original=copy.deepcopy(model)
            view=SimpleNamespace(q_proj=original.q_proj,k_proj=original.k_proj,v_proj=original.v_proj,o_proj=original.o_proj,
                        head_dim=6,num_key_value_groups=2,scaling=6**-.5,attention_dropout=0.,training=False,
                        layer_idx=0,config=SimpleNamespace(_attn_implementation="eager"))
            x=torch.randn(2,3,9,dtype=dtype,requires_grad=True);other=x.detach().clone().requires_grad_()
            k0,v0=(torch.randn(2,2,4,6,dtype=dtype) for _ in range(2))
            mask=torch.full((2,1,3,7),-torch.inf,dtype=dtype)
            for p in range(3): mask[:,:,p,:5+p]=0
            class Cache:
                def update(self,k,v,*args,**kwargs):
                    self.k=torch.cat((k0,k),dim=2); self.v=torch.cat((v0,v),dim=2)
                    return self.k,self.v
            cache=Cache()
            expected,prob=src["forward"](view,other,mask,cache,position_ids=torch.tensor([[400,500,600]]))
            actual,weights,k,v=model(x,mask,k0,v0)
            for a,b in ((actual,expected),(weights,prob),(k,cache.k),(v,cache.v)):self.assert_close(a,b)
            expected2,_=src["forward"](view,other,mask,Cache(),position_ids=torch.tensor([[0,1,2]]))
            self.assert_close(expected2,expected)
            if dtype==torch.float32:
                self.assert_grads((actual,weights),(x,*model.parameters()),(expected,prob),(other,*original.parameters()))


if __name__ == "__main__":
    unittest.main()
