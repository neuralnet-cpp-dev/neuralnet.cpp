"""Smoke test installed/extracted CLI files, never the build-tree PATH."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import tempfile

APPS = (
    "mnist_train", "mnist_infer", "text_train", "text_infer", "tokenizer_train",
    "tokenizer_infer", "dataset_gen", "dataset_convert",
)


def run(bin_dir: Path, gpu: bool = False, legacy_model: Path | None = None) -> None:
    suffix = ".exe" if os.name == "nt" else ""
    env = os.environ.copy()
    # Keep only the packaged directory and host operating-system directories.
    # In particular, no Vulkan SDK, build/engine, or compiler PATH.
    if os.name == "nt":
        system_root = Path(os.environ["SystemRoot"])
        env["PATH"] = os.pathsep.join(map(str, (bin_dir, system_root / "System32", system_root)))
        for name in ("nn-cpu.dll", "nn-gpu.dll", "nn-kernelgen.dll", "shaderc_shared.dll"):
            if not (bin_dir / name).is_file():
                raise RuntimeError(f"Missing packaged DLL: {name}")
    else:
        env["PATH"] = "/usr/bin:/bin"
        env.pop("LD_LIBRARY_PATH", None)
    env.pop("VULKAN_SDK", None)
    with tempfile.TemporaryDirectory(prefix="nn-package-smoke-") as td:
        cwd = Path(td)
        cache = cwd / "kernels.nnk"
        env["NN_KERNEL_CACHE_PATH"] = str(cache)

        def invoke(name: str, *args: str) -> None:
            exe = bin_dir / (name + suffix)
            if not exe.is_file():
                raise RuntimeError(f"Missing application: {exe}")
            result = subprocess.run([str(exe), *args], cwd=cwd, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    encoding="utf-8", errors="replace", timeout=120)
            if result.returncode:
                raise RuntimeError(f"{name} exit {result.returncode}:\n{result.stdout}")
            print(f"PASS {name} {' '.join(args)}", flush=True)

        for app in APPS:
            invoke(app, "--help")
        # Produce all input in a fresh directory; no user data or network.
        (cwd / "corpus.txt").write_text(
            ("the quick brown fox jumps over the lazy dog. " * 12 + "\n") * 16,
            encoding="utf-8",
        )
        invoke("tokenizer_train", "corpus.txt", "--output", "v.nnvocab", "--vocab-size", "300")
        invoke("dataset_gen", "corpus.txt", "--vocab", "v.nnvocab", "-o", "d.nndataset")
        recipe = ("d.nndataset", "--save", "fresh.nnmodel", "--epochs", "2",
                  "--max-steps", "1", "--save-interval", "1", "--batch-size", "1",
                  "--seq-len", "16", "--d-model", "32", "--num-heads", "4",
                  "--num-layers", "1", "--d-ff", "64")
        invoke("text_train", *recipe)
        if not (cwd / "fresh.nnmodel").is_file() or not (cwd / "fresh.nnckpt").is_file():
            raise RuntimeError("Training did not create both model and checkpoint")
        # Verify the actual web schema and controller through a genuine checkpoint.
        import sys
        from unittest.mock import patch
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from gui_web import schema as web
        spec = web.PAGES["text_train"]
        values = {"text_file": str(cwd / "d.nndataset"),
                  "save_path": str(cwd / "resumed.nnmodel"),
                  "resume_path": str(cwd / "fresh.nnckpt"),
                  "epochs": "0", "max_steps": "1"}
        # Resolve executable against package (not build/); no formatting mocked.
        from cli_controllers import GptTrainController
        with patch.object(GptTrainController, "_get_executable_path",
                          return_value=str(bin_dir / ("text_train" + suffix))):
            argv = spec.command(values)
            if "--norm" in argv or "--epochs" in argv:
                raise RuntimeError(f"Checkpoint command leaked forbidden flags: {argv}")
            invoke("text_train", *argv[1:])
            no_resume = dict(values, resume_path="")
            argv = spec.command(no_resume)
            if "--epochs" not in argv or argv[argv.index("--epochs") + 1] != "0":
                raise RuntimeError(f"Explicit unlimited epochs dropped: {argv}")
        if not (cwd / "resumed.nnmodel").is_file():
            raise RuntimeError("Web resume did not create a model")
        infer = ("--prompt", "the", "--max-tokens", "2", "--temperature", "0")
        invoke("text_infer", "--model", "fresh.nnmodel", *infer)
        if legacy_model is not None:
            invoke("text_infer", "--model", str(legacy_model), *infer)
        if gpu:
            # Empty work dir/JIT cache and no SDK PATH: exercise the packaged
            # dynamic kernel generator, not merely loader startup.
            invoke("text_train", *recipe, "--gpu")
            invoke("text_infer", "--model", "fresh.nnmodel", *infer, "--gpu")
            if not cache.is_file() or cache.stat().st_size == 0:
                raise RuntimeError("GPU smoke did not create a fresh JIT cache")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin-dir", type=Path, required=True)
    parser.add_argument("--gpu", action="store_true", help="require a GPU and exercise first JIT")
    parser.add_argument("--legacy-model", type=Path, help="optional compatible pre-release model fixture")
    args = parser.parse_args()
    run(args.bin_dir.resolve(), args.gpu, args.legacy_model.resolve() if args.legacy_model else None)
