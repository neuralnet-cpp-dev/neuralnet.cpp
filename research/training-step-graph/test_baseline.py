"""Small negative controls for the G0 audit and reference checks."""
import tempfile
import unittest
from pathlib import Path

from boundary import analyze, check_pair
from capture import check_fast
from inventory import ENGINE, Storage, audit_surface, logical_calls, update, validate_order
from verify import Tensor, adam, cross_entropy


class BoundaryTest(unittest.TestCase):
    def test_frozen_forward_boundaries(self):
        root = Path(__file__).resolve().parent
        for case, prefix, saved, uploads in (("gpt", "fwd.blk#0", 13, 1),
                                             ("mnist", "fwd.layer#", 4, 0)):
            result = check_pair(root, case, prefix)
            self.assertEqual(len(result.saved), saved)
            self.assertEqual(len(result.uploads), uploads)
            self.assertEqual(len(result.outputs), 1)

    def test_overwritten_view_in_backward(self):
        rows = [
            ("fwd.a", "eval_expr", "record", "p.0#1:2x2:f32", "t3#0:2x2:f32", ""),
            ("fwd.a", "reshape", "record", "t3#0:2x2:f32", "t3#0:1x4:f32", "alias"),
            ("loss", "zero", "record", "", "t3#1:2x2:f32", ""),
            ("bwd.a", "eval_expr", "record", "t3#0:1x4:f32", "t5#0:1x4:f32", "")]
        with self.assertRaisesRegex(ValueError, "overwritten activation"):
            analyze(rows, "fwd.")
        result = analyze(rows[:2] + rows[3:], "fwd.")
        self.assertEqual(result.saved, ("local0#0:2x2:f32",))


class InventoryTest(unittest.TestCase):
    def test_new_entry_requires_classification(self):
        audit_surface()
        with tempfile.TemporaryDirectory() as directory:
            header = Path(directory) / "compute_engine.hpp"
            text = ENGINE.read_text(encoding="utf-8")
            for decl in ("[[nodiscard]] bool future_op();", "virtual void future_op() = 0;",
                         "exstl::Result<void>\n    future_op();"):
                header.write_text(text.replace("virtual ~ComputeEngine()", decl), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "future_op"):
                    audit_surface(header)

    def test_view_write_and_recycled_buffer(self):
        storage = Storage()
        storage.row("from_matrix", "", ["o42:2x3:f32"])
        view = storage.row("reshape", "", ["r42:2x3:f32", "o42:3x2:f32"])
        self.assertEqual(view[4], "t0#0:3x2:f32")
        storage.row("zero", "", ["w42:3x2:f32"])
        self.assertEqual(storage.row("read", "", ["r42:2x3:f32"])[3], "t0#1:2x3:f32")
        self.assertEqual(storage.row("create_tensor", "", ["o42:2x3:f32"])[4], "t1#0:2x3:f32")
        with self.assertRaisesRegex(ValueError, "unbound"):
            storage.row("read", "", ["r99:2x3:f32"])

    def test_missing_metadata_or_unsupported_call(self):
        for event, message in (({"name": "zero", "cat": "train"}, "incomplete"),
                               ({"name": "@offload_save", "cat": "nn.step"}, "unsupported")):
            with self.assertRaisesRegex(ValueError, message):
                update([event], Storage(), None)

    def test_single_version_for_forwarded_upload(self):
        storage = Storage()
        storage.row("create_tensor", "", ["o42:2x3:f32"])
        args = ["w42:2x3:f32", "i=1"]
        upload = ("write", "loss", args)
        copy = ("copy_from", "loss", args)
        rows = [storage.row(*call) for call in logical_calls([upload, copy])]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][4], "t0#1:2x3:f32")
        self.assertIn("via=copy_from", rows[0][5])
        for broken in ([upload], [upload, ("copy_from", "loss", ["w43:2x3:f32", "i=1"])]):
            with self.assertRaisesRegex(ValueError, "target mismatch"):
                list(logical_calls(broken))

    def test_overwrite_order(self):
        def row(op, stage="", read="", write=""):
            return stage, op, "record", read, write, ""
        old = "t0#0:3x2:f32"
        rows = [row("eval_expr_reduce", "ce.lossum", old),
                row("eval_expr_into", "ce.grad", old, "t0#1:3x2:f32"),
                row("begin_expr"),
                *(row("eval_expr_into", write=k + ".0#1:3x2:f32") for k in ("m", "v", "p")),
                row("end_expr"), row("zero", write="grad.0#2:3x2:f32"), row("submit_scalar_readback")]
        validate_order(rows, 1)
        captured = [row("begin_expr", "fwd.layer#0"), row("end_expr", "fwd.layer#0")]
        validate_order(captured + rows, 1)
        with self.assertRaisesRegex(ValueError, "unbalanced"):
            validate_order([captured[0], row("end_expr", "loss"), *rows], 1)
        with self.assertRaisesRegex(ValueError, "nested"):
            validate_order([captured[0], *captured, *rows], 1)
        with self.assertRaisesRegex(ValueError, "overwrite"):
            validate_order([rows[1], rows[0], *rows[2:]], 1)
        with self.assertRaisesRegex(ValueError, "Adam"):
            validate_order(rows[:4] + rows[5:], 1)
        with self.assertRaisesRegex(ValueError, "clear"):
            validate_order(rows[:-2] + [rows[-1]], 1)


class NumericTest(unittest.TestCase):
    def test_fast_error_budget(self):
        eager = {"A.p.0": Tensor(1, 1, (0.,)), "A.step": Tensor(1, 1, (1.,))}
        actual = dict(eager)
        actual["A.p.0"] = Tensor(1, 1, (1.9e-5,))
        self.assertEqual(check_fast(eager, actual)["p"], 1.9e-5)
        with self.assertRaisesRegex(ValueError, "initial"):
            check_fast({"initial.p.0": eager["A.p.0"]}, {"initial.p.0": actual["A.p.0"]})
        with self.assertRaisesRegex(ValueError, "shape"):
            check_fast(eager, {**actual, "A.p.0": Tensor(2, 1, (0., 0.))})
        with self.assertRaisesRegex(ValueError, "manifest"):
            check_fast(eager, {"A.p.0": actual["A.p.0"]})
        for key, value in (("A.p.0", 1e-3), ("A.step", 1.000001)):
            with self.assertRaisesRegex(ValueError, key):
                check_fast(eager, {**actual, key: Tensor(1, 1, (value,))})

    def test_masked_gradient_leak(self):
        s = {"head.logits": Tensor(2, 2, (0., 0., 0., 0.)),
             "head.mask": Tensor(1, 2, (1., 0.)), "head.labels": Tensor(1, 2, (1., 0.)),
             "head.loss": Tensor(1, 1, (0.69314718,)),
             "head.dlogits": Tensor(2, 2, (.5, 0., -.5, 0.))}
        cross_entropy(s, "head")
        s["head.dlogits"] = Tensor(2, 2, (.5, .5, -.5, -.5))
        with self.assertRaisesRegex(ValueError, "dlogits"):
            cross_entropy(s, "head")

    def test_second_step_counter(self):
        with self.assertRaisesRegex(ValueError, "update count"):
            adam({"B.lr": Tensor(1, 1, (.001,)), "B.step": Tensor(1, 1, (1.,))}, "B", "A", 2)


if __name__ == "__main__":
    unittest.main()
