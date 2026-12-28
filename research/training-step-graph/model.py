"""Replay one fixed-shape program across A and B, then audit the complete training state."""
from collections import Counter
import argparse
import json
import math
import statistics
import tempfile
from pathlib import Path

from baseline import Runner, config
from capture import MODES, check_fast
from inventory import ROOT, decode
from verify import read, require, verify


def windows(runner, case, gpu, rounds):
    """Run eager and replay in rotating order with the same warmup and final fence."""
    modes = ("eager", *MODES)
    trials = {key: [] for key in modes}
    for i in range(rounds):
        for key in modes[i:] + modes[:i]:
            runner.env["NN_CAPTURE_BLOCK"] = "off" if key == "eager" else key
            flags = [] if key == "eager" else ["--model-graph"]
            out = runner.run(case, *flags, "--bench", gpu=gpu)
            row = next(line for line in out.splitlines() if line.startswith("bench "))
            _, total, p50, p95, _, loss = map(float, row.split()[1:])
            require(math.isfinite(loss) and 0 < p50 <= p95 and total > 0, "invalid timing")
            trials[key].append((total / 200, loss))
            print(case, key, "trial", i + 1, "ms", total / 200, "loss_220", loss, flush=True)
    reference = trials["eager"][0][1]
    for key, rows in trials.items():
        limit = 1e-3 if key == "fast" else 0
        require(all(abs(loss - reference) <= limit for _, loss in rows),
                f"{case}/{key}: final loss drift")
    return {k: statistics.median(ms for ms, _ in rows) for k, rows in trials.items()}


def audit_trace(path, mode):
    events = json.loads(path.read_text(encoding="utf-8"))["traceEvents"]
    starts = [i for i, event in enumerate(events) if event["name"] == "update.start"]
    require(len(starts) == 2, "missing replay markers")
    counts = []
    for first, end in zip(starts, [starts[1], len(events)], strict=True):
        names = [event["name"] for event in events[first:end]]
        require(names.count("program.forward") == names.count("program.backward") == 1,
                "expected one forward and one backward replay per step")
        require(not any(name.startswith(("fwd.layer", "bwd.layer")) for name in names),
                "re-entered a model layer during replay")
        calls = [decode(event) for event in events[first:end] if event["cat"] == "nn.step"]
        ops = Counter(op for op, _, _ in calls)
        require(ops["dispatch"] > 0, "missing device work")
        for region in ("program.forward", "program.backward"):
            commands = [op for op, stage, _ in calls if stage == region]
            require(commands.count("begin_batch") == commands.count("end_batch") == 1,
                    f"{region}: expected a single command batch")
        require(ops["begin_expr"] == ops["end_expr"] == 1 + int(mode != "off"),
                "unbalanced or missing expression region")
        counts.append(ops["dispatch"])
    return counts


def compare(runner, case, gpu, trace):
    results = {}
    runner.env["NN_CAPTURE_BLOCK"] = "off"
    eager = runner.out / f"{case}.eager.f32"
    runner.run(case, "--output", eager, gpu=gpu)
    baseline = read(eager)
    verify(case, baseline)
    for mode in MODES:
        runner.env["NN_CAPTURE_BLOCK"] = mode
        path = runner.out / f"{case}.{mode}.f32"
        log = runner.run(case, "--model-graph", "--output", path, gpu=gpu)
        regions = [line for line in log.splitlines() if line.startswith("captured ")]
        require(len(regions) == 1, "expected exactly one capture")
        current = read(path)
        checks = verify(case, current)
        if not gpu or mode != "fast":
            require(eager.read_bytes() == path.read_bytes(), f"{case}/{mode}: snapshot mismatch")
        delta = check_fast(baseline, current)
        print(case, mode, regions[0], "loss", checks["A"]["loss"], checks["B"]["loss"],
              "max_abs", delta, flush=True)
        if trace:
            events_path = runner.out / f"{case}.{mode}.json"
            trace_log = runner.run(case, "--model-graph", "--trace", gpu=gpu, trace=events_path)
            for step in "AB":
                require(f"update.{step} loss {checks[step]['loss']:.9g}" in trace_log,
                        f"{case}/{mode}: loss mismatch during trace")
            results[mode] = audit_trace(events_path, mode)
            if mode != "off":
                require(all(a < b for a, b in zip(results[mode], results["off"], strict=True)),
                        f"{case}/{mode}: no dispatch saving")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "build/g0-rel-trace")
    parser.add_argument("--device", default="")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--long", action="store_true")
    parser.add_argument("--rounds", type=int, default=1)
    args = parser.parse_args()
    config(args.build, args.trace)
    require(args.rounds > 0 and (args.long or args.rounds == 1), "--rounds needs --long")
    require(not (args.trace and (args.cpu or args.long)), "trace needs a separate Vulkan probe run")
    with tempfile.TemporaryDirectory(dir=args.build) as temp:
        runner = Runner(args.build.resolve(), args.device, Path(temp).resolve())
        for case in ("gpt", "mnist"):
            results = compare(runner, case, not args.cpu, args.trace)
            if results:
                print(case, "dispatches", results, flush=True)
            if args.long:
                print(case, "median_ms", windows(runner, case, not args.cpu, args.rounds), flush=True)
        if not args.cpu:
            print(runner.device_info)


if __name__ == "__main__":
    main()
