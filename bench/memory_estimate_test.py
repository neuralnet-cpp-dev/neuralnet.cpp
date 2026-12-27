"""Check estimator scaling, KV layout and bounded dataset header reads."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from memory_estimate import estimate


class MemoryEstimateTest(unittest.TestCase):
    def budget(self, **options):
        return estimate(dict({"seq_len": 128, "num_layers": 2, "d_model": 64,
                              "num_heads": 4, "batch_size": 8}, **options))

    def test_context_cache(self):
        row = 2 * 64 * 4
        self.assertEqual(self.budget(arch_layout="own:0@8,share@8")["cache"], 8*row)
        self.assertEqual(self.budget(arch_layout="own:0@8,share@16")["cache"], 128*row)
        self.assertEqual(self.budget(arch_layout="rla@8:4:16,own:0@8")["cache"], (8+4+7+8)*row)
        self.assertEqual(self.budget(arch_layout="rla,rla")["cache"], 2*64*17*4)

    def test_microbatch(self):
        a, b = self.budget(), self.budget(accum_steps=4)
        self.assertEqual(a["logits"], 4*b["logits"])
        self.assertEqual(a["retained"], 4*b["retained"])
        self.assertEqual(a["weights"], b["weights"])
        self.assertEqual(a["cache"], b["cache"])

    def test_precision_and_optimizer(self):
        a, b = self.budget(), self.budget(precision_preset="f16")
        self.assertEqual(a["optimizer"], b["optimizer"])
        self.assertEqual(a["weights"], 2*b["weights"])
        self.assertEqual(a["logits"], b["logits"])
        self.assertEqual(self.budget(optimizer="sgd")["optimizer"], 0)
        self.assertEqual(self.budget(optimizer="adamwint8")["optimizer"], a["optimizer"]//4)
        self.assertLess(self.budget(checkpoint_every=1)["retained"], a["retained"])
        self.assertLess(self.budget(cla_group=2)["params"], a["params"])
        self.assertGreater(self.budget(activation="swiglu")["params"], a["params"])

    def test_web_offload_field(self):
        actual = self.budget(activation_offload_var=True)
        self.assertEqual(actual, self.budget(activation_offload=True))
        self.assertLess(actual["retained"], self.budget(activation_offload_var=False)["retained"])
        self.assertEqual(self.budget(activation_offload_var=False, activation_offload=True), self.budget())

    def test_missing_dataset(self):
        self.assertTrue(self.budget(text_file="no-such-dataset.nndataset")["assumed"])


if __name__ == "__main__":
    unittest.main()
