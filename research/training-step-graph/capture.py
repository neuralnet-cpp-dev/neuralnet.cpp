"""Compare the saved forward region with the eager path on the same device."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import tempfile
from pathlib import Path

from baseline import Runner, config
from inventory import ROOT, inventory
from verify import Snapshot, read, require, verify


MODES = ("off", "repro", "fast")
# The two tiny FP32 regression workloads only. All other stream fields stay exact.
FAST_LIMITS = {"loss": 2e-6, "logits": 3e-6, "dlogits": 2e-6, "grad": 2e-6,
               "m": 3e-7, "v": 1e-7, "p": 5e-5}


def check_fast(eager: Snapshot, fast: Snapshot) -> dict:
    require(eager.keys() == fast.keys(), "snapshot manifest differs")
    maxima = {}
    for key, original in eager.items():
        actual = fast[key]
        require((actual.rows, actual.cols) == (original.rows, original.cols), key + " shape mismatch")
        stage, group, *_ = key.split(".")
        if stage == "initial" or group not in FAST_LIMITS:
            require(original.raw() == actual.raw(), f"{key} changed")
            continue
        delta = max(abs(a - b) for a, b in zip(original.data, actual.data, strict=True))
        require(math.isfinite(delta) and delta <= FAST_LIMITS[group], f"{key}: drift {delta}")
        maxima[group] = max(maxima.get(group, 0.), delta)
    return maxima


def pair(build: Path, output: Path, device: str, case: str, gpu: bool, probes: bool):
    runner = Runner(build, device, output)
    measurements = {}
    hashes = {}
    for mode in MODES:
        runner.env["NN_CAPTURE_BLOCK"] = mode
        name = f"{case}.{'gpu' if gpu else 'cpu'}.{mode}"
        snapshot = output / (name + ".f32")
        runner.run(case, "--output", snapshot, gpu=gpu)
        current = read(snapshot)
        checks = verify(case, current)
        hashes[mode] = hashlib.sha256(snapshot.read_bytes()).hexdigest()
        if mode == "off":
            reference = current
        if mode == "repro" or not gpu:
            require(hashes[mode] == hashes["off"], f"{name}: byte mismatch")
        if mode == "fast":
            errors = check_fast(reference, current)
        if gpu and probes:
            trace = output / (name + ".json")
            log = runner.run(case, "--trace", trace=trace)
            report = inventory(trace, output)
            for step in "AB":
                require(f"update.{step} loss {checks[step]['loss']:.9g}" in log,
                        f"{name}: trace loss mismatch")
                counts = report[step]["operations"]
                require(counts["begin_expr"] == counts["end_expr"] == 1 + int(mode != "off"),
                        f"{name}: unexpected graph count in {step}")
            measurements[mode] = [report[step]["dispatches"] for step in "AB"]
    if measurements:
        for mode in ("repro", "fast"):
            require(all(y < x for x, y in zip(measurements["off"], measurements[mode], strict=True)),
                    f"{case}: dispatch count did not decrease {measurements}")
    return {"sha256": hashes, "device": runner.device_info,
            "dispatches": measurements, "fast_max_abs": errors}


def measure(build: Path, output: Path, device: str, case: str):
    """Rotate run order. Every window starts in its own process with an empty cache."""
    runner = Runner(build, device, output)
    trials = {mode: [] for mode in MODES}
    for index in range(len(MODES)):
        for mode in MODES[index:] + MODES[:index]:
            runner.env["NN_CAPTURE_BLOCK"] = mode
            with tempfile.TemporaryDirectory(dir=output) as cache:
                log = runner.run(case, "--bench", cache=cache)
            line = next(line for line in log.splitlines() if line.startswith("bench "))
            first, window, p50, p95, units, loss = map(float, line.split()[1:])
            require(0 < p50 <= p95 and window > 0 and math.isfinite(loss), "invalid trial")
            row = {"ms": window / 200, "p50": p50, "p95": p95, "cold_ms": first,
                   "units_per_s": 1000 * units / window, "loss": loss}
            trials[mode].append(row)
            print(case, mode, row, flush=True)
    anchor = trials["off"][0]["loss"]
    for mode, runs in trials.items():
        for run in runs:
            limit = 0 if mode != "fast" else 1e-3
            require(abs(run["loss"] - anchor) <= limit, f"{case} {mode} step 220 loss drift")
    return {"device": runner.device_info, "warmup": 20, "updates": 200, "trials": trials,
            "median_ms": {k: statistics.median(t["ms"] for t in v) for k, v in trials.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "build/g0-rel-trace")
    parser.add_argument("--out", type=Path, default=ROOT / "build/g1-capture")
    parser.add_argument("--device", default="")
    parser.add_argument("--plain", action="store_true", help="compare snapshots without probes")
    parser.add_argument("--case", choices=("gpt", "mnist"), help="limit to one workload")
    parser.add_argument("--cpu", action="store_true", help="verify the CPU fallback")
    parser.add_argument("--bench", action="store_true", help="time the three Vulkan modes without probes")
    args = parser.parse_args()
    require(not (args.bench and args.cpu), "benchmark requires Vulkan")
    config(args.build, not (args.plain or args.bench))
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    reports = {}
    for case in ((args.case,) if args.case else ("gpt", "mnist")):
        if args.bench:
            result = measure(args.build.resolve(), out, args.device, case)
        else:
            result = pair(args.build.resolve(), out, args.device, case, not args.cpu, not args.plain)
        reports[case] = result
        print(case, result, flush=True)
    filename = "timing.json" if args.bench else "comparison.json"
    if args.case:
        filename = args.case + "." + filename
    (out / filename).write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
