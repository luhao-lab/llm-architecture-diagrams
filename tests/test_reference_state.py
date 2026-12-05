import unittest

from llm_architecture_diagrams.reference.state import (
    ExecutionPlan, ExecutionStep, StateSlot, decoder_kv_plan,
)


class StateContractTests(unittest.TestCase):
    def test_dense_cache_and_training_accounting(self):
        decode = decoder_kv_plan(3, 2, 8)
        self.assertEqual(decode.parameter_layers, 3)
        self.assertEqual(decode.execution_layers, 3)
        self.assertEqual(decode.state_nbytes({"B": 1, "S": 5}), 3 * 2 * 2 * 8 * 5 * 2)
        self.assertEqual(decode.state_by_owner({"B": 1, "S": 5}), {f"layer_{i}": 320 for i in range(3)})
        self.assertEqual(decoder_kv_plan(3, 2, 8, phase="train").state_nbytes({}), 0)
        self.assertEqual(decoder_kv_plan(3, 2, 8, phase="prefill").state_nbytes({"B": 1, "S": 5}), 960)

    def test_reader_and_repeated_parameter_do_not_double_count(self):
        slot = StateSlot("cache", "write0", ("B", 2, "S", 8), "bfloat16")
        fixed = StateSlot("recurrent", "read2", ("B", 4, 8, 8), "float32")
        plan = ExecutionPlan("prefill", (
            ExecutionStep("write0", "shared_layer", "write0", (), ("cache",)),
            ExecutionStep("read1", "shared_layer", "read1", ("cache",)),
            ExecutionStep("read2", "other", "read2", ("cache",), ("recurrent",)),
        ), (slot, fixed))
        self.assertEqual((plan.parameter_layers, plan.execution_layers), (2, 3))
        self.assertEqual(plan.state_nbytes({"B": 1, "S": 5}), 160 + 1024)
        self.assertEqual(plan.state_nbytes({"B": 1, "S": 0}), 1024)

    def test_invalid_read_and_wrong_owner_rejected(self):
        slot = StateSlot("s", "writer", (1,), "float32")
        with self.assertRaisesRegex(ValueError, "unavailable"):
            ExecutionPlan("prefill", (ExecutionStep("reader", "p", "reader", ("s",)),), (slot,))
        with self.assertRaisesRegex(ValueError, "different state owner"):
            ExecutionPlan("prefill", (ExecutionStep("reader", "p", "reader", (), ("s",)),), (slot,))


if __name__ == "__main__":
    unittest.main()
