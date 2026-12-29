"""Check update boundaries in real CLI traces from a profiling build."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile


def check_trace(path, group_sizes):
    events = json.loads(path.read_bytes())["traceEvents"]
    micros = sorted((e for e in events if e["name"] == "train.micro"), key=lambda e: e["ts"])
    updates = [e for e in events if e["name"] == "train.update"]
    if (len(micros), len(updates)) != (sum(group_sizes), len(group_sizes)):
        raise ValueError(f"{path.name}: {len(micros)} micros, {len(updates)} updates, expected {group_sizes}")
    end = 0
    for size in group_sizes:
        end += size
        micro = micros[end - 1]
        if len([u for u in updates if u["tid"] == micro["tid"]
                and micro["ts"] <= u["ts"]
                and u["ts"] + u["dur"] <= micro["ts"] + micro["dur"]]) != 1:
            raise ValueError(f"{path.name}: expected one update inside micro {end}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("mnist", type=Path, help="CSV directory with at least 11 training examples")
    parser.add_argument("text", type=Path, help="training dataset with at least 16 windows of length 8")
    parser.add_argument("--gpu", help="Vulkan device substring, defaults to CPU")
    args = parser.parse_args()
    build = args.build.resolve()
    env = dict(os.environ, NN_PROFILE="1", PATH=str(build / "engine") + os.pathsep + os.environ["PATH"])
    image = ["--dataset", str(args.mnist.resolve()), "--max-samples", "11", "--shuffle-steps", "false",
             "--epochs", "2", "--batch-size", "5"]
    text = [str(args.text.resolve()), "--epochs", "1", "--batch-size", "4", "--accum-steps", "2",
            "--seq-len", "8", "--num-heads", "4", "--d-model", "16", "--num-layers", "1",
            "--d-ff", "32", "--max-steps", "2"]
    with tempfile.TemporaryDirectory(dir=build) as tmp:
        for case, app, flags, groups in [
            ("mlp", "mnist_train", image, [1] * 4),
            ("cnn", "mnist_train", [*image, "--arch", "cnn"], [1] * 4),
            ("gpt", "text_train", text, [2, 2]),
        ]:
            trace = Path(tmp) / f"{case}.json"
            model = trace.with_suffix(".nnmodel")
            cmd = [str(build / app), *flags, "--optimizer", "adam", "--save", model.name]
            if args.gpu:
                cmd.append(f"--gpu={args.gpu}")
            subprocess.run(cmd, env=dict(env, NN_PROFILE_TRACE=str(trace)), cwd=tmp, check=True)
            if not model.stat().st_size:
                raise ValueError(f"{case}: empty model")
            check_trace(trace, groups)
            print(case, "verified", groups, flush=True)


if __name__ == "__main__":
    main()
