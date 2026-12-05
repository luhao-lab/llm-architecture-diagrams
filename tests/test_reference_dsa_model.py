"""Complete DSA text-model parity against pinned source Forward bodies."""
from __future__ import annotations

import copy
import importlib.util
import json
import unittest
from types import SimpleNamespace
from pathlib import Path

from llm_architecture_diagrams.paths import ROOT

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from llm_architecture_diagrams.benchmarks.blind import source_functions
    from llm_architecture_diagrams.reference import sparse_validation
    from llm_architecture_diagrams.reference.decoder_validation import all_logits, norm_callable, mlp_callable
    from llm_architecture_diagrams.reference.model_validation import upstream_rope
    from llm_architecture_diagrams.reference.moe import SparseMoE
    from llm_architecture_diagrams.reference.dsa_model import (
        MODEL_IDS, build_dsa_model, normalize_dsa_config, reduced_dsa_config,
    )
    from llm_architecture_diagrams.reference.validation import read_model


@unittest.skipUnless(HAS_TORCH, "optional numerical dependency")
class DsaModelTests(unittest.TestCase):
    def _oracle(self, name):
        record, raw, source = read_model(name)
        prefix = "DeepseekV32" if raw["model_type"] == "deepseek_v32" else "GlmMoeDsa"
        names = {"repeat_kv", "eager_attention_forward", "rotate_half", "apply_rotary_pos_emb",
                 "apply_rotary_pos_emb_interleave", "prepare_indexer_keys", "select_topk_indices",
                 "select_indexer_tokens"}
        methods = {(prefix+"Attention", "forward"): "source_attention",
                   (prefix+"Attention", "expand_kv"): "source_expand",
                   (prefix+"Indexer", "forward"): "source_indexer",
                   (prefix+"RMSNorm", "forward"): "source_norm",
                   (prefix+"MLP", "forward"): "source_mlp",
                   (prefix+"DecoderLayer", "forward"): "source_layer",
                   (prefix+"Model", "forward"): "source_model",
                   (prefix+"ForCausalLM", "forward"): "source_lm",
                   (prefix+"RotaryEmbedding", "forward"): "source_rope",
                   (prefix+"RotaryEmbedding", "compute_default_rope_parameters"): "source_default_rope"}
        oracle = source_functions(source.name, names, methods, sha256=record["source_sha256"])
        # Upstream imports mask construction; execute independent membership
        # predicate here, and give upstream its own explicit cache interface.
        def mask_fn(_config, topk_indices, query_states, kv_length):
            allowed = (topk_indices[...,None] == torch.arange(kv_length,
                       device=query_states.device)).any(-2)
            return torch.zeros_like(allowed,dtype=query_states.dtype).masked_fill(~allowed,-torch.inf).unsqueeze(1)
        oracle.update(
            ALL_ATTENTION_FUNCTIONS=SimpleNamespace(get_interface=lambda _, eager: eager),
            build_attention_mask_from_topk=mask_fn,
            MoeModelOutputWithPast=lambda **kw: SimpleNamespace(**kw,hidden_states=None,attentions=None,router_logits=None),
            MoeCausalLMOutputWithPast=SimpleNamespace, slice_logits_to_keep=all_logits)
        moe_oracle, _ = sparse_validation.load_moe_oracle(name)
        return oracle, moe_oracle, raw

    def _source_layer(self, oracle, moe_oracle, layer, index):
        a = layer.attention.mla
        view = SimpleNamespace(q_a_proj=a.query.down, q_a_layernorm=norm_callable(oracle,a.query.norm),
               q_b_proj=a.query.up, kv_a_proj_with_mqa=a.compression.projection,
               kv_a_layernorm=norm_callable(oracle,a.compression.norm), kv_b_proj=a.core.projection,
               o_proj=a.output, qk_head_dim=a.query.nope_dim+a.query.rope_dim,
               qk_nope_head_dim=a.query.nope_dim,qk_rope_head_dim=a.query.rope_dim,
               kv_lora_rank=a.core.kv_rank, v_head_dim=a.core.value_dim,num_key_value_groups=1,
               num_heads=a.query.heads, attention_dropout=a.core.dropout, scaling=a.core.scale,
               training=a.training, layer_idx=index, config=SimpleNamespace(_attn_implementation="eager"))
        view.expand_kv = lambda c,r: oracle["source_expand"](view,c,r)
        indexer = layer.attention.indexer
        if indexer is None:
            view.indexer = None
        else:
            i = SimpleNamespace(wq_b=indexer.wq_b,wk=indexer.wk,k_norm=indexer.k_norm,
                weights_proj=indexer.weights_proj,n_heads=indexer.heads,head_dim=indexer.head_dim,
                qk_rope_head_dim=indexer.rope_dim,index_topk=indexer.budget,softmax_scale=indexer.head_dim**-.5,
                layer_idx=index)
            def run_indexer(**kwargs):
                with torch.no_grad():
                    return oracle["source_indexer"](i,**kwargs)
            view.indexer=run_indexer
        ffn = layer.ffn
        ffn_call = (lambda x: sparse_validation.oracle_moe(moe_oracle,ffn,x)) if isinstance(ffn,SparseMoE) else mlp_callable(oracle,ffn)
        block = SimpleNamespace(self_attn=lambda **kw: oracle["source_attention"](view,**kw),
            input_layernorm=norm_callable(oracle,layer.attention_norm),
            post_attention_layernorm=norm_callable(oracle,layer.ffn_norm), mlp=ffn_call)
        return lambda *args,**kw: oracle["source_layer"](block,*args,**kw)

    def _source_run(self,oracle,moe,original,cfg,ids,cache):
        rope_view = SimpleNamespace(rope_parameters=cfg["rope_parameters"],
                                     head_dim=cfg["qk_rope_head_dim"],hidden_size=cfg["hidden_size"],
                                     num_attention_heads=cfg["num_attention_heads"])
        if cfg["rope_parameters"]["rope_type"] == "yarn":
            # Shared pinned YaRN helper executes upstream's function body.
            src_rope=upstream_rope(oracle,{**cfg,"model_type":"deepseek_v3","rope_theta":cfg["rope_parameters"]["rope_theta"]})
        else:
            freq,scaling=oracle["source_default_rope"](rope_view)
            src_rope=SimpleNamespace(inv_freq=freq,attention_scaling=scaling)
        layers=[self._source_layer(oracle,moe,l,i) for i,l in enumerate(original.layers)]
        view=SimpleNamespace(embed_tokens=original.embedding,layers=layers,norm=norm_callable(oracle,original.final_norm),
             rotary_emb=lambda *a,**kw: oracle["source_rope"](src_rope,*a,**kw),
             config=SimpleNamespace(num_hidden_layers=len(layers)))
        lm=SimpleNamespace(model=lambda **kw: oracle["source_model"](view,**kw),lm_head=original.lm_head,
                           config=SimpleNamespace(vocab_size=cfg["vocab_size"]))
        counts=torch.arange(cache.get_seq_length()+ids.shape[1]+1).unsqueeze(0).expand(ids.shape[0],-1)
        return oracle["source_lm"](lm,input_ids=ids,attention_mask={"indexed_attention":counts},
                                    cache=cache,use_cache=True).logits

    def _compare(self,a,b,dtype):
        torch.testing.assert_close(a,b,rtol=.02 if dtype==torch.bfloat16 else 4e-5,
                                   atol=.018 if dtype==torch.bfloat16 else 3e-5)

    def _check(self,name,dtype):
        oracle,moe,raw=self._oracle(name)
        cfg=reduced_dsa_config(raw)
        torch.manual_seed(2337)
        actual=build_dsa_model(cfg,dtype=dtype).eval()
        source=copy.deepcopy(actual)
        cfg=actual.config
        depth=len(actual.layers)

        class Cache:
            def __init__(self):
                self.pairs=[None]*depth
                self.index=[None]*depth
            def update(self,k,r,i,**kwargs):
                self.pairs[i]=(k,r) if self.pairs[i] is None else tuple(
                    torch.cat((a,b),2) for a,b in zip(self.pairs[i],(k,r)))
                return self.pairs[i]
            def update_compressed_states(self,k,i,_mask,_seq):
                self.index[i]=k if self.index[i] is None else torch.cat((self.index[i],k),1)
                return self.index[i]
            def get_seq_length(self):
                return 0 if self.pairs[0] is None else self.pairs[0][0].shape[2]

        def compare_states(states,cache):
            for i,s in enumerate(states):
                self._compare(s.latent,cache.pairs[i][0],dtype)
                self._compare(s.rotated_key,cache.pairs[i][1],dtype)
                if cfg["indexer_types"][i]=="shared":
                    self.assertIsNone(s.index_key)
                    self.assertIsNone(cache.index[i])
                else:
                    self._compare(s.index_key,cache.index[i],dtype)
        ids=torch.randint(cfg["vocab_size"],(2,7))
        cache=Cache()
        expected=self._source_run(oracle,moe,source,cfg,ids,cache)
        out,state=actual.forward_tokens(ids)
        self._compare(out,expected,dtype)
        compare_states(state,cache)
        if dtype==torch.float32:
            out.square().mean().backward()
            expected.square().mean().backward()
            for (n,x),(m,y) in zip(actual.named_parameters(),source.named_parameters()):
                self.assertEqual(n,m)
                self._compare(x.grad if x.grad is not None else torch.zeros_like(x),
                              y.grad if y.grad is not None else torch.zeros_like(y),dtype)
        with torch.no_grad():
            state=None
            cache=Cache()
            chunks,src_chunks=[],[]
            for chunk in (ids[:,:3],ids[:,3:6],ids[:,6:]):
                a,state=actual.forward_tokens(chunk,state)
                b=self._source_run(oracle,moe,source,cfg,chunk,cache)
                self._compare(a,b,dtype)
                compare_states(state,cache)
                chunks.append(a);src_chunks.append(b)
            # For random scores with near ties, source Top-K may resolve
            # ties differently when sequence width changes; pinned paths and
            # exact values in this deterministic fixture agree.
            self._compare(torch.cat(chunks,1),out.detach(),dtype)
            self._compare(torch.cat(src_chunks,1),expected.detach(),dtype)

    def test_source_models_fp32_all_logits_gradients_prefill_decode(self):
        for name in MODEL_IDS:
            with self.subTest(name=name):
                self._check(name,torch.float32)

    def test_source_models_bf16_all_logits_cache(self):
        for name in MODEL_IDS:
            with self.subTest(name=name):
                self._check(name,torch.bfloat16)

    def test_actual_configuration_meta_and_unique_index_ownership(self):
        for name in MODEL_IDS:
            with self.subTest(name=name):
                raw=json.loads((ROOT/"data/models"/name/"config.raw.json").read_text())
                cfg=normalize_dsa_config(raw)
                model=build_dsa_model(raw,device="meta",dtype=torch.bfloat16)
                depth=cfg["num_hidden_layers"]
                counts=cfg["indexer_types"].count("full")
                self.assertEqual(len(model.layers),depth)
                self.assertEqual(sum(l.attention.indexer is not None for l in model.layers),counts)
                plan=model.execution_plan_for()
                self.assertEqual(plan.parameter_layers,depth)
                self.assertEqual(plan.execution_layers,depth)
                expected_per_token=2*(depth*(cfg["kv_lora_rank"]+cfg["qk_rope_head_dim"])+counts*cfg["index_head_dim"])
                self.assertEqual(plan.state_nbytes({"B":1,"S":1}),expected_per_token)
                owner=None
                for step,mode in zip(plan.steps,cfg["indexer_types"]):
                    if mode=="full":
                        owner=step.name+".topk"
                        self.assertIn(owner,step.writes)
                    else:
                        self.assertIn(owner,step.reads)
                        self.assertNotIn(step.name+".index_key",step.writes)


if __name__=="__main__":
    unittest.main()
