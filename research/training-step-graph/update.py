"""Verify a single sealed training update with alternating data, masks, labels and learning rates."""
import argparse
import json
from pathlib import Path
import re
import statistics
import tempfile

from baseline import Runner, config
from inventory import ROOT, decode
from capture import check_fast
from verify import read, require, verify


def trace_step(runner, case):
    path = runner.out / f"{case}.trace.json"
    runner.run(case, "--update-graph", "--trace", trace=path)
    events = json.loads(path.read_text(encoding="utf8"))["traceEvents"]
    starts = [i for i, e in enumerate(events) if e["name"] == "update.start"]
    require(len(starts) == 2, "missing update starts")
    for a, b in zip(starts, [starts[-1], len(events)], strict=True):
        chunk = events[a:b]
        stages = [e["name"] for e in chunk if e["cat"] == "stage"]
        required = ["program.forward", "program.loss", "program.backward",
                    "program.adam", "program.clear"]
        require([s for s in stages if s in required] == required, str(stages))
        require(not any(s.startswith(("fwd.layer", "bwd.layer", "dsl::")) for s in stages),
                "host layer or DSL during replay")
        ops = [decode(e)[0] for e in chunk if e["cat"] == "nn.step"]
        require(ops.count("begin_expr") == ops.count("end_expr") == 1, "expected one Adam segment")
        print(case, "dispatches", ops.count("dispatch"), flush=True)


def audit(runner, case, gpu, hundred, trace):
    runner.env["NN_CAPTURE_BLOCK"] = "off"
    baseline = runner.out / f"{case}.reference.f32"
    actual = runner.out / f"{case}.captured.f32"
    runner.run(case, "--output", baseline, gpu=gpu)
    verify(case, read(baseline))
    separate = runner.out / f"{case}.separate.f32"
    for mode in ("off", "repro", "fast"):
        runner.env["NN_CAPTURE_BLOCK"] = mode
        log = runner.run(case, "--update-graph", "--output", actual, gpu=gpu)
        require(log.count("captured update") == 1, "expected one recorded update")
        runner.run(case, "--update-graph", "--separate-buffers", "--output", separate, gpu=gpu)
        require(actual.read_bytes() == separate.read_bytes(), f"{case}/{mode}: scratch reuse drift")
        check = read(actual)
        verify(case, check)
        if mode != "fast" or not gpu:
            require(actual.read_bytes() == baseline.read_bytes(), f"{case}/{mode}: snapshot mismatch")
        print(case, mode, check_fast(read(baseline), check), flush=True)

    runner.env["NN_CAPTURE_BLOCK"] = "off"
    if trace:
        trace_step(runner, case)
    if hundred:
        # Stream comparison keeps memory bounded even when every Adam slot
        # and every pre-update gradient is checked after every step.
        runner.run(case, "--hundred", "--output", baseline, gpu=gpu)
        for mode in ("off", "repro"):
            runner.env["NN_CAPTURE_BLOCK"] = mode
            out = runner.run(case, "--update-graph", "--hundred", "--output", actual, gpu=gpu)
            require(out.count("captured update") == 1 and out.count(" loss ") == 100, "replay count")
            with baseline.open("rb") as a, actual.open("rb") as b:
                while True:
                    block = a.read(1024 * 1024)
                    other = b.read(len(block))
                    if block != other:
                        offset = next((i for i, (x, y) in enumerate(zip(block, other)) if x != y),
                                      len(other))
                        raise ValueError(f"{case}/{mode}: drift at byte {a.tell()-len(block)+offset}")
                    if not block:
                        require(not b.read(1), "extra data")
                        break
            print(case, mode, "100 updates bitwise identical", baseline.stat().st_size, flush=True)


def timing(runner, case):
    modes = ("eager", "model", "update")
    times = {mode: [] for mode in modes}
    reference = None
    runner.env["NN_CAPTURE_BLOCK"] = "off"
    for i in range(len(modes)):
        for mode in modes[i:] + modes[:i]:
            flags = [] if mode == "eager" else ["--" + mode + "-graph"]
            log = runner.run(case, *flags, "--bench")
            row = next(line for line in log.splitlines() if line.startswith("bench "))
            _, wall, _, _, _, loss = map(float, row.split()[1:])
            if reference is None:
                reference = loss
            require(wall > 0 and loss == reference, f"{case}/{mode}: invalid update window")
            times[mode].append(wall / 200)
            print(case, mode, "trial", i + 1, "ms", wall / 200, "loss_220", loss, flush=True)
    print(case, {k: statistics.median(v) for k, v in times.items()}, flush=True)


def transient_stats(log, marker):
    row = next(row for row in log.splitlines() if row.startswith(marker))
    match = re.search(r"transient\{[^}]*calls a/f=(\d+)/[^}]*peak_bytes=(\d+) total_bytes=(\d+)", row)
    require(match is not None, f"{marker}missing transient counters")
    return tuple(map(int, match.groups()))


def workspace(runner, case):
    # Each process has an independent pool high-water mark. Warm the shader
    # cache for both policies before alternating their launch order.
    flags = {"separate": ("--separate-buffers",), "reuse": ()}
    measurements = {name: [] for name in flags}
    runner.env["NN_CAPTURE_BLOCK"] = "off"
    for args in flags.values():
        runner.run(case, "--update-graph", *args)
    reference = None
    for trial in range(6):
        order = list(flags) if trial % 2 == 0 else list(reversed(flags))
        for name in order:
            log = runner.run(case, "--update-graph", *flags[name], "--bench")
            plan = next(line for line in log.splitlines() if line.startswith("workspace "))
            start, _, start_bytes = transient_stats(log, "pool.start ")
            end, peak, end_bytes = transient_stats(log, "pool.end ")
            row = next(line for line in log.splitlines() if line.startswith("bench "))
            _, wall, _, _, _, loss = map(float, row.split()[1:])
            if reference is None:
                reference = loss
            require(wall > 0 and loss == reference and end > start and peak > 0
                    and end_bytes > start_bytes,
                    f"{case}/{name}: invalid measurement")
            sample = (wall / 200, (end - start) / 200, (end_bytes - start_bytes) / 200, peak)
            measurements[name].append(sample)
            print(case, name, trial + 1, plan, "ms,calls,bytes,peak", sample, "loss_220", loss, flush=True)
    for separate, reuse in zip(measurements["separate"], measurements["reuse"], strict=True):
        require(reuse[1] < separate[1] and reuse[2] < separate[2],
                f"{case}: scratch reuse did not reduce transient allocations")
    for name, samples in measurements.items():
        print(case, name, "median ms,calls,bytes,peak", list(map(statistics.median, zip(*samples))),
              flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", type=Path, default=ROOT / "build/g0-rel-plain")
    p.add_argument("--device", default="")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--trace", action="store_true")
    p.add_argument("--hundred", action="store_true")
    p.add_argument("--timing", action="store_true")
    p.add_argument("--memory", action="store_true")
    args = p.parse_args()
    config(args.build, args.trace)
    require(not (args.memory and args.timing), "choose one benchmark")
    require(not ((args.timing or args.memory) and (args.cpu or args.trace or args.hundred)),
            "timing requires a separate Vulkan release run")
    require(not args.trace or not args.cpu, "trace requires Vulkan")
    with tempfile.TemporaryDirectory(dir=args.build) as folder:
        runner = Runner(args.build.resolve(), args.device, Path(folder).resolve())
        for case in ("gpt", "mnist"):
            if args.memory:
                workspace(runner, case)
            elif args.timing:
                timing(runner, case)
            else:
                audit(runner, case, not args.cpu, args.hundred, args.trace)
        if not args.cpu:
            print(runner.device_info)


if __name__ == "__main__":
    main()
