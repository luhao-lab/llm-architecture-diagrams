import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from unittest.mock import patch

from llm_architecture_diagrams.adapters.builders import from_config
from llm_architecture_diagrams.rendering.graph import SpecError, render
from llm_architecture_diagrams.analysis.source import (collect, compile_analysis, extract_model_overview,
                             hf_locations, load_inputs, parse_hf, prompt_for, snapshot_overview)


from llm_architecture_diagrams.paths import ROOT, DIST, FIXTURES, architecture_path, config_path, model_directory, source_snapshot


def fixture(name, source):
    config = json.loads((config_path(name)).read_text())
    bundle = collect(config,[str(source_snapshot(source))])
    plan = json.loads((model_directory(name)/"analysis.json").read_text())
    return config,bundle,plan


class SourceAnalyzerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gemma_config,cls.gemma,cls.gemma_plan = fixture("gemma2_9b_it","modeling_gemma2.py")
        cls.qwen_config,cls.qwen,cls.qwen_plan = fixture("qwen3_8_max","modeling_qwen3_5_moe.py")

    def test_model_card_architecture_sections(self):
        card="""# Model
## Model Overview
- 4 decoder layers
### Architecture details
GQA
## Quickstart
Install tools
## Model Design
MoE routing
## Benchmarks
Results
"""
        text=extract_model_overview(card)
        self.assertIn("4 decoder layers",text)
        self.assertIn("GQA",text)
        self.assertIn("MoE routing",text)
        self.assertNotIn("Install tools",text)
        self.assertNotIn("Results",text)
        self.assertEqual(extract_model_overview("# Usage\nInstructions"),"")

    def test_overview_drives_existing_analysis_prompt_and_provenance(self):
        bundle=copy.deepcopy(self.gemma)
        bundle["model_overview"]=snapshot_overview("Architecture: alternate local and global GQA", "https://example.org/card", "supplied")
        prompt=prompt_for(bundle)
        self.assertIn("Architecture: alternate local and global GQA",prompt)
        self.assertLess(prompt.index("MODEL OVERVIEW (supplied"),prompt.index("\nCONFIG\n"))
        spec=compile_analysis(bundle,self.gemma_plan)
        self.assertEqual(spec["analysis"]["model_overview"]["origin"],"supplied")
        self.assertTrue(any(source["label"]=="Model overview" for source in spec["sources"]))
        self.assertEqual(spec["main"]["layers"],42)
        self.assertIn("Model overview",render(spec))
        bundle["model_overview"]["text"]="tampered"
        with self.assertRaisesRegex(SpecError,"Model overview snapshot"):
            compile_analysis(bundle,self.gemma_plan)

    def test_hf_overview_auto_fetch_and_missing_card_fallback(self):
        args=Namespace(hf="test/gemma",revision="abc123",config=None,source=[str(source_snapshot("modeling_gemma2.py"))],
                       source_url=[],config_url="",transformers_ref="main",model_overview=None,model_overview_url="")
        from llm_architecture_diagrams.analysis.source import read_input
        original=read_input
        def read(location):
            if location.endswith("config.json"):
                return json.dumps(self.gemma_config)
            if location.endswith("README.md"):
                self.assertIn("/resolve/abc123/",location)
                return "## Model Architecture\nDecoder with alternating GQA\n## Usage\nOther details"
            return original(location)
        with patch("llm_architecture_diagrams.analysis.source.read_input",side_effect=read):
            bundle=load_inputs(args)
        self.assertEqual(bundle["model_overview"]["origin"],"official_model_card")
        self.assertIn("alternating GQA",bundle["model_overview"]["text"])
        self.assertNotIn("Other details",bundle["model_overview"]["text"])
        def missing(location):
            if location.endswith("README.md"):raise OSError("No card")
            return read(location)
        with patch("llm_architecture_diagrams.analysis.source.read_input",side_effect=missing):
            bundle=load_inputs(args)
        self.assertNotIn("model_overview",bundle)
        self.assertIn("internal guide for the existing main diagram",prompt_for(bundle))
        self.assertEqual(compile_analysis(bundle,self.gemma_plan)["analysis"]["model_overview"]["origin"],"derived_from_config_and_source")

    def test_new_model_without_family_adapter(self):
        with self.assertRaisesRegex(SpecError,"Unsupported config"):
            from_config(self.gemma_config)
        spec = compile_analysis(self.gemma,self.gemma_plan)
        self.assertEqual(spec["main"]["layers"],42)
        facts = spec["analysis"]["facts"]
        self.assertEqual((facts["q_width"]["value"],facts["kv_width"]["value"]),(4096,2048))
        self.assertEqual(facts["local_layers"]["value"],21)
        nodes = spec["main"]["graph"]["nodes"]
        self.assertEqual([n["label"] for n in nodes].count("RMSNorm (pre)"),2)
        self.assertEqual([n["label"] for n in nodes].count("RMSNorm (post)"),2)
        self.assertTrue(all(n["evidence"] for n in nodes))
        self.assertEqual([m["id"] for m in spec["modules"] if m["overview"]],["gqa"])
        svg = render(spec)
        self.assertIn("Logit soft-cap",svg)
        self.assertIn("Soft-cap + causal mask",svg)
        self.assertNotIn("Gate projection",svg)
        self.assertIn("Gate projection",render(spec,"detailed"))
        self.assertEqual(render(spec),render(compile_analysis(self.gemma,self.gemma_plan)))

    def test_qwen_template_reuse_matches_legacy_adapter(self):
        spec = compile_analysis(self.qwen,self.qwen_plan)
        old = from_config(self.qwen_config)
        self.assertEqual(spec["main"]["layers"],old["main"]["layers"])
        self.assertEqual(spec["main"]["layer_pattern"]["runs"],old["main"]["layer_pattern"]["runs"])
        self.assertEqual(spec["main"]["layer_pattern"]["repeats"],23)
        self.assertEqual({m["id"]:m["count"] for m in spec["modules"]},
                         {m["id"]:m["count"] for m in old["modules"]})
        self.assertEqual([m["id"] for m in spec["modules"] if m["overview"]],["gqa","gdn"])
        self.assertEqual(spec["analysis"]["facts"]["rope_dim"]["value"],64)
        self.assertIn("92 KiB total",render(spec))

    def test_source_snapshot_checksums(self):
        expected = {"modeling_gemma2":"f52028daa0ffbe73db96283404ab4c7cfe27309d",
                    "modeling_qwen3_5_moe":"d550293371a5c3e0e7b63fa6ebd3ab60f04bc416"}
        for bundle in (self.gemma,self.qwen):
            for name,source in bundle["sources"].items():
                blob = source["code"].encode("utf-8")
                sha = hashlib.sha1(b"blob "+str(len(blob)).encode()+b"\0"+blob).hexdigest()
                self.assertEqual(sha,expected[name])

    def test_static_symbol_index(self):
        symbols = self.gemma["sources"]["modeling_gemma2"]["symbols"]
        self.assertIn("Gemma2Model",symbols["Gemma2ForCausalLM"]["members"]["model"])
        self.assertIn("Gemma2Model.forward",symbols["Gemma2ForCausalLM.forward"]["call_candidates"])
        self.assertIn("STATIC INDEX",prompt_for(self.gemma))

    def test_reject_tampered_evidence(self):
        changed = copy.deepcopy(self.gemma)
        changed["config"]["hidden_size"] += 1
        with self.assertRaisesRegex(SpecError,"Config snapshot changed"):
            compile_analysis(changed,self.gemma_plan)
        changed = copy.deepcopy(self.gemma)
        changed["sources"]["modeling_gemma2"]["code"] += "\n"
        with self.assertRaisesRegex(SpecError,"Source snapshot changed"):
            compile_analysis(changed,self.gemma_plan)

    def test_reject_missing_source_symbol_and_out_of_range(self):
        for bad in ("modeling_gemma2:NotARealSymbol","modeling_gemma2:Gemma2Model.forward@1-2"):
            plan = copy.deepcopy(self.gemma_plan)
            plan["entry"] = bad
            with self.assertRaises(SpecError):
                compile_analysis(self.gemma,plan)

    def test_reject_wrong_config_fact_and_unsafe_expression(self):
        plan = copy.deepcopy(self.gemma_plan)
        plan["main"]["hidden"] = 123
        with self.assertRaisesRegex(SpecError,"must match"):
            compile_analysis(self.gemma,plan)
        plan = copy.deepcopy(self.gemma_plan)
        expr = next(fact for fact in plan["facts"] if fact["id"]=="q_width")
        expr["expr"] = "__import__('os')"
        with self.assertRaisesRegex(SpecError,"Unsupported fact expression"):
            compile_analysis(self.gemma,plan)

    def test_reject_invalid_topology(self):
        for extra in ({"from":"logits","to":"tokens"},{"from":"tokens","to":"missing"}):
            plan = copy.deepcopy(self.gemma_plan)
            plan["main"]["graph"]["edges"].append(extra)
            with self.assertRaises(SpecError):
                compile_analysis(self.gemma,plan)

    def test_module_budget_controls_overview(self):
        spec = compile_analysis(self.qwen,self.qwen_plan,module_budget=1)
        self.assertEqual([m["id"] for m in spec["modules"] if m["overview"]],["gdn"])
        self.assertEqual(len(spec["modules"]),3)

    def test_required_modules_adapt_the_default_budget(self):
        plan=copy.deepcopy(self.qwen_plan)
        for module in plan["modules"]:
            module["importance"]["required"]=True
        spec=compile_analysis(self.qwen,plan)
        required=spec["analysis"]["information_budget"]["required_modules"]
        self.assertEqual(set(required),{m["id"] for m in spec["modules"]})
        self.assertEqual(spec["analysis"]["information_budget"]["max_modules"],3)
        self.assertTrue(all(m.get("overview_level")==2 for m in spec["modules"]))
        with self.assertRaisesRegex(SpecError,"Required overview modules"):
            compile_analysis(self.qwen,plan,module_budget=2)

    def test_huggingface_url_resolution(self):
        self.assertEqual(parse_hf("https://huggingface.co/google/gemma-2-9b/blob/abc/config.json"),
                         ("google/gemma-2-9b","abc"))
        uri = hf_locations("google/gemma-2-9b","abc","v4.48.3",{"model_type":"gemma2"})[0]
        self.assertTrue(uri.endswith("v4.48.3/src/transformers/models/gemma2/modeling_gemma2.py"))
        uri = hf_locations("owner/model","abc","main",{"auto_map":{"AutoModelForCausalLM":"modeling_custom.CustomLM"}})[0]
        self.assertEqual(uri,"https://huggingface.co/owner/model/resolve/abc/modeling_custom.py")

    def test_one_command_generate_with_repair(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            plan_path = model_directory("gemma2_9b_it")/"analysis.json"
            # A deterministic provider double exercises the exact protocol.
            code = ("import json,sys; p=json.load(open(sys.argv[1])); "
                    "s=sys.stdin.read(); p['entry']=p['entry'] if 'Your previous plan was rejected' in s "
                    "else 'modeling_gemma2:missing'; print(json.dumps(p))")
            provider = json.dumps([sys.executable,"-c",code,str(plan_path)])
            command = [sys.executable,"-m","llm_architecture_diagrams.analysis.source","generate",
                       "--config",str(config_path("gemma2_9b_it")),
                       "--source",str(source_snapshot("modeling_gemma2.py")),
                       "--llm-command",provider,
                       "--bundle",str(dest/"evidence.json"),"--plan",str(dest/"plan.json"),
                       "--spec",str(dest/"spec.json"),"--output",str(dest/"model.svg")]
            subprocess.run(command,check=True,capture_output=True,text=True)
            self.assertTrue((dest/"model.svg").exists())
            self.assertTrue((dest/"model_detailed.svg").exists())
            self.assertEqual(json.loads((dest/"spec.json").read_text())["main"]["layers"],42)


if __name__ == "__main__":
    unittest.main()
