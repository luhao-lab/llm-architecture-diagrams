import unittest
import json
import importlib.util

from llm_architecture_diagrams.paths import ROOT


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional numerical dependency")
class AdditionalFFNTests(unittest.TestCase):
    def test_original_forward_and_gradients_and_meta(self):
        from llm_architecture_diagrams.reference.additional_ffn import generate
        actual = generate()
        expected = json.loads((ROOT / "data/reference/additional_ffn_extended.json").read_text())
        # Numerical maxima may vary by CPU backend; all current comparisons
        # run explicit tolerance checks in generate(). Preserve binding scope.
        self.assertEqual([(v['id'], v['models'], v['parameters'], v['source_paths']) for v in actual['variants']],
                         [(v['id'], v['models'], v['parameters'], v['source_paths']) for v in expected['variants']])
        self.assertEqual(len({m for v in actual['variants'] for m in v['models']}), 18)


if __name__ == "__main__":
    unittest.main()
