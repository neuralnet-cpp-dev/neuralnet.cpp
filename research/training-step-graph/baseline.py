"""Reproduce Document 40 G0 on a local Vulkan device. No network or Python packages."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import tempfile
from pathlib import Path

from inventory import ROOT, audit_surface, inventory
from verify import compare, read, require, verify


def config(build: Path, probes: bool) -> dict:
    fields = {}
    for line in (build / "CMakeCache.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith(("CMAKE_", "NN_")) and "=" in line:
            key, value = line.split("=", 1)
            fields[key.split(":")[0]] = value
    require(fields["CMAKE_BUILD_TYPE"] == "Release", "use a Release build")
    require(fields["NN_ENABLE_PROBES"] == ("ON" if probes else "OFF"), "wrong probe gate")
    info = max((build / "CMakeFiles").glob("*/CMakeCXXCompiler.cmake"), key=lambda p: p.stat().st_mtime)
    fields.update(re.findall(r'set\((CMAKE_CXX_COMPILER_(?:ID|VERSION)) "([^"]+)"\)',
                             info.read_text(encoding="utf-8")))
    return {k: Path(fields[k]).name if k == "CMAKE_CXX_COMPILER" else fields[k] for k in (
        "CMAKE_CXX_COMPILER_ID", "CMAKE_CXX_COMPILER_VERSION",
        "CMAKE_CXX_COMPILER", "CMAKE_BUILD_TYPE", "CMAKE_CXX_FLAGS", "CMAKE_CXX_FLAGS_RELEASE",
        "NN_ENABLE_LTO", "NN_ENABLE_NATIVE", "NN_ENABLE_GPU")}


class Runner:
    def __init__(self, build: Path, device: str, out: Path):
        self.exe = build / "test" / ("step_graph_test.exe" if os.name == "nt" else "step_graph_test")
        self.out = out
        self.device = device
        self.env = os.environ.copy()
        for key in list(self.env):
            if key.startswith("NN_"):
                del self.env[key]
        key = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        self.env[key] = os.pathsep.join([str(build / "engine"), self.env.get(key, "")])
        if device:
            self.env["NN_VULKAN_DEVICE"] = device
        self.env["NN_KERNEL_CACHE_DIR"] = str(out / "cache")
        self.env["NN_CAPTURE_BLOCK"] = "off"
        self.device_info = None

    def run(self, case, *args, gpu=True, trace=None, cache=None):
        env = self.env.copy()
        if cache:
            env["NN_KERNEL_CACHE_DIR"] = cache
        if trace:
            env.update(NN_STEP_TRACE="1", NN_PROFILE_TRACE=str(trace))
        cmd = [self.exe, "--case", case, *args]
        if gpu:
            cmd.append("--gpu")
        result = subprocess.run(cmd, env=env, cwd=self.out, capture_output=True, timeout=600)
        output = result.stdout.decode("utf-8", errors="replace")
        log = result.stderr.decode("utf-8", errors="replace")
        if trace:
            trace.with_suffix(".log").write_text(log, encoding="utf-8")
        require(result.returncode == 0, f"{cmd} returned {result.returncode}\n{output}\n{log[-3000:]}")
        if gpu:
            device = next(line for line in output.splitlines() if line.startswith("device "))
            require("engine=vulkan" in device and
                    (self.device.isdecimal() or self.device.lower() in device.lower()), device)
            require(self.device_info in (None, device), "device changed during run")
            self.device_info = device
        return output

    def reference(self, case):
        snapshots = {}
        summary = {}
        for backend in ("cpu", "gpu", "repeat"):
            path = self.out / f"{case}.{backend}.f32"
            self.run(case, "--output", path, gpu=backend != "cpu")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if backend == "repeat":
                require(digest == summary["gpu"]["sha256"], f"{case}: GPU repeat differs")
                continue
            snapshots[backend] = read(path)
            summary[backend] = {"sha256": digest, "checks": verify(case, snapshots[backend])}
        summary["cpu_gpu_max_abs"] = compare(snapshots["cpu"], snapshots["gpu"])
        return summary

    def operations(self, case, reference):
        snapshot = self.out / f"{case}.probes.f32"
        self.run(case, "--output", snapshot)
        require(hashlib.sha256(snapshot.read_bytes()).hexdigest() == reference["gpu"]["sha256"],
                f"{case}: probe build changed reference values")
        path = self.out / f"{case}.json"
        result = self.run(case, "--trace", trace=path)
        for step in "AB":
            loss = next(line.split()[-1] for line in result.splitlines()
                        if line.startswith(f"update.{step} loss "))
            expected = reference["gpu"]["checks"][step]["loss"]
            require(float(loss) == float(format(expected, ".9g")), f"{case} probe changed loss {step}")
        return inventory(path, self.out)

    def benchmark(self, case):
        trials = []
        for _ in range(3):
            with tempfile.TemporaryDirectory(dir=self.out) as cache:
                output = self.run(case, "--bench", cache=cache)
            line = next(line for line in output.splitlines() if line.startswith("bench "))
            first, window, median, p95, units, loss = map(float, line.split()[1:])
            require(window > 0 and 0 < median <= p95 and units > 0, "invalid measurement")
            trials.append({"first_update_ms": first, "window_ms": window, "ms_per_update": window / 200,
                           "host_p50_ms": median, "host_p95_ms": p95, "units_per_s": 1000 * units / window,
                           "final_loss": loss})
        require(len({v["final_loss"] for v in trials}) == 1, f"{case} end loss differs")
        return {"warmup": 20, "updates": 200, "trials": trials,
                "median": {k: statistics.median(t[k] for t in trials) for k in trials[0]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plain", type=Path, default=ROOT / "build/g0-rel-plain")
    parser.add_argument("--probes", type=Path, default=ROOT / "build/g0-rel-trace")
    parser.add_argument("--device", default=os.environ.get("NN_VULKAN_DEVICE", ""))
    parser.add_argument("--out", type=Path, default=ROOT / "build/g0-results")
    parser.add_argument("--check", type=Path, help="require matching frozen GPU streams on this device")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    flags = config(args.plain, False)
    require(flags == config(args.probes, True), "configuration mismatch")
    plain = Runner(args.plain.resolve(), args.device, out)
    probes = Runner(args.probes.resolve(), args.device, out)
    frozen = json.loads(args.check.read_text(encoding="utf-8")) if args.check else None
    summary = {"platform": platform.system(), "build": flags, "policy": audit_surface(), "cases": {}}
    for case in ("gpt", "mnist", "expressions"):
        print(f"{case}: checking CPU and repeated Vulkan references", flush=True)
        data = plain.reference(case)
        if frozen:
            require(plain.device_info == frozen["device"], "frozen reference belongs to a different device")
            require(data["gpu"]["sha256"] == frozen["cases"][case]["gpu"]["sha256"],
                    f"{case}: reference has changed")
        summary["cases"][case] = data
        if case != "expressions":
            data["inventory"] = probes.operations(case, data)
            require(plain.device_info == probes.device_info, "probe device mismatch")
    summary["device"] = plain.device_info
    for case in ("gpt", "mnist"):
        print(f"{case}: timing three synchronized 200-update windows", flush=True)
        bench = plain.benchmark(case)
        summary["cases"][case]["benchmark"] = bench
        print(bench["median"], flush=True)
    path = out / "baseline.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
