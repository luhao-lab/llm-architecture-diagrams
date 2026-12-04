import copy
import importlib.util
import json
from pathlib import Path
import unittest

from llm_architecture_diagrams.adapters.builders import indexed_attention, shared_loop
from llm_architecture_diagrams.rendering.graph import SpecError, render
from llm_architecture_diagrams.execution.cost import causal_pairs, choose_overview, compare_models, phase_report, phase_spec
from llm_architecture_diagrams.core.semantic_graph import architecture_ir, canonical_graph, main_graph, module_graph, project_graph


from llm_architecture_diagrams.paths import ROOT, DIST, FIXTURES, architecture_path, config_path, model_directory, source_snapshot
from fixture_paths import fixture_spec


def spec(name):
    return json.loads((fixture_spec(name)).read_text())


class CanonicalTests(unittest.TestCase):
    def test_main_wrappers_preserve_canonical_dependencies_and_refs(self):
        for name in ("qwen4_35b_a3b","qwen3_8_flash_next"):
            with self.subTest(model=name):
                source=spec(name)
                full=main_graph(source["main"])
                compact=main_graph(source["main"],2)
                self.assertEqual(len(full["nodes"])-len(compact["nodes"]),4)
                kept=[eid for e in compact["edges"] for eid in e["canonical_edges"]]
                kept.extend(eid for n in compact["nodes"] for eid in n["internal_edges"])
                self.assertCountEqual(kept,[e["id"] for e in full["edges"]])
                wrappers={n["id"]:n for n in compact["nodes"] if n.get("wrapper")}
                for body in ("attn","moe"):
                    wrapper=wrappers[body]
                    self.assertCountEqual(wrapper["canonical_nodes"],[body,body+"_merge",body+"_add"])
                    self.assertIn(body+"_merge->"+body+"_add",wrapper["internal_edges"])
                    self.assertIn("hc",wrapper["refs"])
                    self.assertEqual(wrapper["wrapper"]["body"],body)
                    self.assertTrue(wrapper["evidence"])
                    self.assertEqual(wrapper["wrapper"]["contract"],"4D → 4D")
                self.assertEqual(set(wrappers["attn"]["refs"]),{"hc","gdn","qsa"})
                self.assertEqual(set(wrappers["moe"]["refs"]),{"hc","moe"})
                self.assertIn("HC input mixing",render(source,"detailed"))
                self.assertEqual(architecture_ir(source)["main_display"],compact)

    def test_wrapped_backbone_renders_each_execution_phase(self):
        for name in ("qwen4_35b_a3b","qwen3_8_flash_next"):
            source=spec(name)
            for phase in ("train","prefill","decode"):
                with self.subTest(model=name,phase=phase):
                    staged=phase_spec(source,phase_report(source,phase,4096))
                    view=main_graph(staged["main"],2)
                    self.assertEqual(sum(bool(n.get("wrapper")) for n in view["nodes"]),2)
                    self.assertIn("Gated Residual (HC)",render(staged))
                    if phase=="train":
                        ranks={n["id"]:n["rank"] for n in view["nodes"]}
                        self.assertEqual(ranks["__labels"],ranks["logits"])

    def test_generic_wrapper_and_repeat_boundary_guard(self):
        graph={"nodes":[{"id":id,"label":id,"rank":i,**({"refs":["sandwich"]} if id=="pre" else {})}
                        for i,id in enumerate(("x","pre","attention","post","out"))],
               "edges":[{"from":a,"to":b} for a,b in zip(("x","pre","attention","post"),("pre","attention","post","out"))],
               "inputs":["x"],"outputs":["out"],"spine":["x","pre","attention","post","out"],
               "groups":[{"nodes":["pre","attention","post"],"label":"Repeated layer"}]}
        group={"id":"attention","members":["pre","attention","post"],"label":"Attention","sub":"Pre/post normalization",
               "wrapper":{"ref":"sandwich","body":"attention","contract":"D → D"}}
        view=project_graph(graph,{"groups":[group]})
        self.assertEqual(view["spine"],["x","attention","out"])
        self.assertEqual(view["groups"][0]["nodes"],["attention"])
        invalid=copy.deepcopy(graph)
        invalid["groups"][0]["nodes"].remove("post")
        with self.assertRaisesRegex(SpecError,"repeated layer boundary"):
            project_graph(invalid,{"groups":[group]})
        group["wrapper"]["ref"]="unrelated"
        with self.assertRaisesRegex(SpecError,"wrapper"):
            project_graph(graph,{"groups":[group]})

    def test_all_canonical_edges_survive_contraction(self):
        for name in ("qwen3_8_max_source","gemma2_9b_it","deepseek_v3","synthetic_loop","qwen4_35b_a3b","qwen3_8_flash_next"):
            for module in spec(name)["modules"]:
                full=module_graph(module,3)
                for level in (1,2):
                    compact=module_graph(module,level)
                    if "canonical_partition" not in compact:
                        continue
                    edges=[id for e in compact["edges"] for id in e["canonical_edges"]]
                    edges.extend(id for n in compact["nodes"] for id in n["internal_edges"])
                    self.assertCountEqual(edges,[e["id"] for e in full["edges"]])
                    self.assertEqual(set(compact["canonical_partition"]),{n["id"] for n in full["nodes"]})
                    self.assertEqual({s["id"] for s in compact["state_ports"]},{s["id"] for s in full["state_ports"]})

    def test_bundled_delta_edges_keep_qkv_and_states(self):
        module=next(m for m in spec("qwen3_8_max_source")["modules"] if m["id"]=="gdn")
        compact=module_graph(module,2)
        boundary=next(e for e in compact["edges"] if e["from"]=="pre" and e["to"]=="delta")
        self.assertEqual({t["name"] for t in boundary["tensors"]},{"Q","K","V"})
        self.assertCountEqual(boundary["canonical_edges"],["qk->delta","v->delta"])
        self.assertEqual({s["id"]:s["node"] for s in compact["state_ports"]},{"conv":"pre","recurrent":"delta"})

    def test_split_q_k_v_and_cache_provenance(self):
        module=next(m for m in spec("qwen3_8_max_source")["modules"] if m["id"]=="gqa")
        graph=module_graph(module,2)
        self.assertEqual(graph["canonical_partition"]["cache"],"attn")
        incoming=[e for e in graph["edges"] if e["to"]=="attn"]
        self.assertEqual({t["name"] for e in incoming for t in e["tensors"]},{"Q","K","V"})
        self.assertEqual(graph["state_ports"][0]["canonical_node"],"cache")
        self.assertEqual(graph["state_ports"][0]["node"],"attn")

    def test_nonconvex_and_spurious_contraction_is_rejected(self):
        nodes=[{"id":id,"label":id,"rank":rank} for rank,id in enumerate(("x","z","a","b","y","w"))]
        graph={"nodes":nodes,"edges":[{"from":a,"to":b} for a,b in
                (("x","a"),("z","b"),("a","b"),("a","y"),("b","w"))],
                "inputs":["x","z"],"outputs":["y","w"]}
        with self.assertRaisesRegex(SpecError,"invent"):
            project_graph(graph,{"groups":[{"id":"ab","members":["a","b"],"label":"AB"}]})

    def test_residual_shape_mismatch_is_rejected(self):
        graph=architecture_ir(spec("qwen3_8_max_source"))["main"]
        edge=next(e for e in graph["edges"] if e["kind"]=="residual")
        edge["tensors"][0]["shape"][-1]=1
        with self.assertRaisesRegex(SpecError,"Residual shape"):
            canonical_graph(graph)

    def test_feedback_and_sharing_are_explicit(self):
        loop=shared_loop(8,2,3)
        self.assertEqual(loop["execution"]["independent_parameter_layers"],2)
        self.assertEqual(loop["execution"]["executed_layers"],6)
        self.assertTrue(any(e["kind"]=="feedback" for e in module_graph(loop,3)["edges"]))
        graph=copy.deepcopy(loop["graph"])
        graph["edges"][-1].pop("feedback")
        with self.assertRaisesRegex(SpecError,"cycle"):
            canonical_graph(graph)

    def test_indexed_attention_has_explicit_selection_input(self):
        module=indexed_attention(32,4,2,8,3,2)
        full=module_graph(module,3)
        self.assertEqual(set(full["inputs"]),{"x","indices"})
        self.assertTrue(any(t["name"]=="indices" for e in full["edges"] for t in e.get("tensors",[])))

    def test_main_view_and_static_loop_source_index(self):
        source=spec("qwen3_8_max_source")
        self.assertNotIn("Gated Delta Rule",render(source,"main"))
        self.assertIn("Gated Delta Rule",render(source,"overview"))
        refs={s["ref"] for s in source["analysis"]["call_candidates"]["reachable"]}
        self.assertIn("modeling_qwen3_5_moe:Qwen3_5MoeDecoderLayer.forward",refs)


class ExecutionTests(unittest.TestCase):
    def test_causal_pair_arithmetic(self):
        for t,p,w in ((7,0,None),(7,0,4),(2,5,4),(1,4096,None)):
            want=sum(min(p+i,w) if w else p+i for i in range(1,t+1))
            self.assertEqual(causal_pairs(t,p,w),want)

    def test_qwen_phase_state_and_logical_cost(self):
        source=spec("qwen3_8_max_source")
        train=phase_report(source,"train",4096)
        prefill=phase_report(source,"prefill",4096)
        decode=phase_report(source,"decode",4096)
        self.assertEqual(train["persistent_state_bytes_after"],0)
        self.assertEqual(prefill["persistent_state_bytes_after"],975994880)
        self.assertEqual(decode["persistent_state_bytes_after"]-prefill["persistent_state_bytes_after"],23*4096)
        self.assertGreater(decode["lm_head_flops"],0)
        self.assertTrue(any(e["kind"]=="state_read" for m in decode["modules"] for e in m["state_edges"]))
        self.assertFalse(any(m["state_edges"] for m in train["modules"]))
        self.assertTrue(any(t["name"]=="routing weights" for e in train["backward_dependencies"] for t in e["tensors"]))
        self.assertIn("Logits  [B, 1,",render(phase_spec(source,decode)))
        self.assertIn("Causal LM loss",render(phase_spec(source,train)))

    def test_unmodeled_module_is_not_zero_state_or_zero_compute(self):
        source=spec("qwen3_8_max_source")
        module=next(m for m in source["modules"] if m["id"]=="gqa")
        module.pop("states")
        module.pop("cost")
        for edge in module["graph"]["edges"]:
            edge.pop("tensors",None)
        result=phase_report(source,"decode",4096)
        self.assertIsNone(result["persistent_state_bytes_after"])
        self.assertGreater(result["known_persistent_state_bytes_after"],0)
        coverage=result["coverage"]
        self.assertEqual(coverage["persistent_state"]["status"],"partial")
        self.assertIn("gqa",{m["module"] for m in coverage["persistent_state"]["unknown_modules"]})
        self.assertIn("gqa",{m["module"] for m in coverage["forward_cost"]["unknown_modules"]})
        self.assertGreater(result["known_forward_flops"],result["lm_head_flops"])
        self.assertEqual(coverage["tensors"]["modules"]["gqa"]["annotated_edges"],0)
        self.assertIn("modeled + unknown",phase_spec(source,result)["footnote"])

    def test_missing_and_explicit_stateless_declarations_are_distinct(self):
        source=spec("synthetic_loop")
        result=phase_report(source,"decode",8)
        self.assertIsNone(result["persistent_state_bytes_after"])
        self.assertEqual(result["coverage"]["persistent_state"]["status"],"unknown")
        self.assertEqual(result["known_persistent_state_bytes_after"],0)
        self.assertIn("persistent state: Unknown",phase_spec(source,result)["footnote"])
        source["modules"][0]["states"]=[]
        result=phase_report(source,"decode",8)
        self.assertEqual(result["persistent_state_bytes_after"],0)
        self.assertEqual(result["coverage"]["persistent_state"]["status"],"declared")

    def test_flash_state_report_is_source_backed_partial_estimate(self):
        source=spec("qwen3_8_flash_next")
        decode=phase_report(source,"decode",4096)
        coverage=decode["coverage"]["persistent_state"]
        self.assertEqual(coverage["status"],"partial")
        self.assertEqual({m["module"] for m in coverage["unknown_modules"]},{"qsa","gdn"})
        self.assertIsNone(decode["persistent_state_bytes_after"])
        self.assertEqual(decode["known_persistent_state_bytes_after"],214118416+12*(4097//4)*128*2+12*4*256*2+36*10240*4*2)
        records={m["id"]:{s["id"]:s for s in m["states"]} for m in decode["modules"]}
        self.assertEqual(records["ple"]["ngram_ctx"]["bytes_per_element"],8)
        self.assertEqual(records["ple"]["ple_conv"]["shape_after"],[1,10240,9])
        self.assertEqual(records["qsa"]["kv"]["shape_after"],[1,2,4097,256])
        self.assertEqual(records["qsa"]["kv"]["tensor_count"],2)
        self.assertEqual(records["gdn"]["recurrent"]["shape_after"],[1,48,128,128])
        projected=phase_spec(source,decode)
        self.assertIn("modeled + unknown",projected["footnote"])
        self.assertTrue(any("[B,1," in node["label"] or "[B, 1," in node["label"]
                            for node in projected["main"]["graph"]["nodes"] if node["id"]=="logits"))
        cache=next(n for m in projected["modules"] if m["id"]=="qsa" for n in m["graph"]["nodes"] if n["id"]=="cache")
        k_rope=next(n for m in projected["modules"] if m["id"]=="qsa" for n in m["graph"]["nodes"] if n["id"]=="k_rope")
        self.assertIn("RoPE",k_rope["label"])
        self.assertIn("cache · read/update",cache["label"])

    def test_gemma_logical_window_is_bounded(self):
        source=spec("gemma2_9b_it")
        report=phase_report(source,"decode",4096)
        states={s["id"]:s for m in report["modules"] for s in m["states"]}
        self.assertEqual(states["local_kv"]["shape_after"][2],4096)
        self.assertEqual(states["global_kv"]["shape_after"][2],4097)
        self.assertEqual(states["local_kv"]["bytes_after"],states["local_kv"]["bytes_before"])
        self.assertEqual(states["local_kv"]["layers"],21)

    def test_priority_comparison_and_information_budget(self):
        source=spec("qwen3_8_max_source")
        diff=compare_models(source,spec("qwen3_8b"))
        self.assertEqual(diff["modules"]["gdn"],"added")
        self.assertEqual(diff["modules"]["gqa"],"changed")
        choose_overview(source,module_budget=2,node_budget=3,text_budget=200)
        selected=[m for m in source["modules"] if m["overview"]]
        self.assertEqual(len(selected),1)
        self.assertEqual(selected[0]["overview_level"],1)


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                     "Optional CPU runtime dependencies are required")
class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(1)

    def test_real_qwen_and_gemma_cpu(self):
        from llm_architecture_diagrams.benchmarks.runtime_validation import verify_model
        for name in ("qwen","gemma"):
            with self.subTest(name=name):
                result=verify_model(name)
                self.assertEqual(result["status"],"passed")
                self.assertLess(max(row["max_abs_logit_error"] for row in result["decode"]),1e-5)

    def test_cpu_operator_references(self):
        from llm_architecture_diagrams.benchmarks.runtime_validation import verify_delta_rule, verify_gemma_attention, verify_indexed_attention, verify_shared_loop
        self.assertEqual(verify_delta_rule()["status"],"passed")
        self.assertEqual(verify_gemma_attention()["status"],"passed")
        self.assertEqual(verify_indexed_attention()["status"],"passed")
        self.assertEqual(verify_shared_loop()["executed_layers"],6)


if __name__=="__main__":
    unittest.main()
