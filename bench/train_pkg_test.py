"""训练包安全回归：仅操作本测试创建的临时文件。"""
import io
import json
import pathlib
import subprocess
import sys
import tarfile
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train_pkg as pkg


class PackageSafetyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)
        self.source = self.root / "train.nndataset"
        self.source.write_bytes(b"training bytes")
        self.cfg = pkg.make_template("gpt")
        self.cfg["data"]["train"] = str(self.source)
        self.package = self.root / "train.nnpkg"
        self.manifest = pkg.pack(self.cfg, self.package)
        self.work = self.root / "work"

    def test_cli_nonempty_workdir_preserves_user_file(self):
        self.work.mkdir()
        sentinel = self.work / "user.txt"
        sentinel.write_bytes(b"do not delete")
        result = subprocess.run(
            [sys.executable, str(ROOT / "train_pkg.py"), "train", str(self.package),
             "--workdir", str(self.work)],
            capture_output=True, timeout=30,
        )
        self.assertEqual(result.returncode, 1)
        self.assertEqual(sentinel.read_bytes(), b"do not delete")
        self.assertEqual(list(self.work.iterdir()), [sentinel])

    def test_valid_reuse_and_missing_data(self):
        self.work.mkdir()
        manifest, mapping = pkg.prepare(self.package, workdir=self.work)
        self.assertEqual(manifest, self.manifest)
        data = pathlib.Path(mapping["train"])
        self.assertEqual(data.read_bytes(), self.source.read_bytes())
        sentinel = self.work / "keep.txt"
        sentinel.write_text("keep")
        self.assertEqual(pkg.prepare(self.package, workdir=self.work)[1], mapping)
        data.unlink()
        with self.assertRaises(ValueError):
            pkg.prepare(self.package, workdir=self.work)
        self.assertTrue(sentinel.is_file())
        self.assertFalse(data.exists())

    def test_same_size_corruption_rejected(self):
        data = pathlib.Path(pkg.prepare(self.package, workdir=self.work)[1]["train"])
        data.write_bytes(b"x" * len(self.source.read_bytes()))
        with self.assertRaises(ValueError):
            pkg.prepare(self.package, workdir=self.work)
        self.assertEqual(data.read_bytes(), b"x" * len(self.source.read_bytes()))

    def test_direct_extract_nonempty_workdir(self):
        self.work.mkdir()
        sentinel = self.work / "keep.txt"
        sentinel.write_bytes(b"keep")
        with self.assertRaises(ValueError):
            pkg.extract(self.package, self.work)
        self.assertEqual(sentinel.read_bytes(), b"keep")

    def test_invalid_package_does_not_publish_partial_data(self):
        invalid = self.root / "bad.nnpkg"
        raw = json.dumps(self.manifest).encode("utf-8")
        with tarfile.open(invalid, "w:gz") as archive:
            info = tarfile.TarInfo(pkg.MANIFEST_NAME)
            info.size = len(raw)
            archive.addfile(info, io.BytesIO(raw))
        self.work.mkdir()
        with self.assertRaises(ValueError):
            pkg.prepare(invalid, workdir=self.work)
        self.assertEqual(list(self.work.iterdir()), [])
        self.assertEqual(list(self.root.glob(".nnpkg-*")), [])

    def test_directory_members_verified(self):
        source = self.root / "mnist"
        source.mkdir()
        (source / "one").write_bytes(b"1")
        (source / "zero").write_bytes(b"")
        cfg = pkg.make_template("mnist")
        cfg["data"]["train"] = str(source)
        package = self.root / "mnist.nnpkg"
        pkg.pack(cfg, package)
        data = pathlib.Path(pkg.prepare(package, workdir=self.work)[1]["train"])
        (data / "zero").unlink()  # 总大小不变，仍必须拒绝缺失成员。
        with self.assertRaises(ValueError):
            pkg.prepare(package, workdir=self.work)

    def test_traversal_does_not_escape(self):
        invalid = self.root / "bad.nnpkg"
        raw = json.dumps(self.manifest).encode("utf-8")
        with tarfile.open(invalid, "w:gz") as archive:
            info = tarfile.TarInfo(pkg.MANIFEST_NAME)
            info.size = len(raw)
            archive.addfile(info, io.BytesIO(raw))
            info = tarfile.TarInfo("../escaped.txt")
            info.size = 1
            archive.addfile(info, io.BytesIO(b"x"))
        with self.assertRaises(ValueError):
            pkg.prepare(invalid, workdir=self.work)
        self.assertFalse(self.work.exists())
        self.assertFalse((self.root / "escaped.txt").exists())


if __name__ == "__main__":
    unittest.main()
