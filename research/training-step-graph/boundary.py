"""G1 preflight: compare observed forward boundaries across two updates."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

from verify import require


@dataclass(frozen=True)
class Boundary:
    operations: tuple
    saved: tuple
    outputs: tuple
    uploads: tuple


def analyze(rows, prefix):
    indices = [i for i, row in enumerate(rows) if row[0].startswith(prefix)]
    require(indices and indices == list(range(indices[0], indices[-1] + 1)),
            f"expected one contiguous {prefix} region")
    names, versions, produced, entry_versions = {}, {}, {}, {}
    operations, uploads = [], []

    def slot(token, write=False):
        storage, version = token.split("#")
        number, layout = version.split(":", 1)
        if storage.startswith("t"):
            storage = names.setdefault(storage, f"local{len(names)}")
        n = int(number)
        # Parameters have advanced before the second invocation. Only changes
        # relative to the version at entry belong in a structural comparison.
        base = entry_versions.setdefault(storage, n - int(write))
        require(base >= 0, f"write without a new version {token}")
        previous = versions.setdefault(storage, base)
        require(n == previous + int(write), f"stale or skipped version {token}")
        versions[storage] = n
        return f"{storage}#{n - base}:{layout}"

    for i in indices:
        stage, op, policy, reads, writes, attrs = rows[i]
        if op == "import":
            require(not writes and len(reads.split()) == 1, "non-alias import")
            slot(reads)
            continue
        require(policy == "record" or op == "write", f"unsupported boundary call {op}")
        inputs = tuple(slot(t) for t in reads.split())
        results = []
        for tensor in writes.split():
            _, rest = tensor.split("#")
            version = int(rest.split(":")[0])
            result = slot(tensor, write=version > 0 and "alias" not in attrs)
            results.append(result)
            if "alias" not in attrs:
                produced[tensor.split(":")[0]] = result
        if op == "write":
            uploads.extend(results)
        operations.append((stage, op, inputs, tuple(results), attrs))

    saved, outputs = set(), set()
    overwritten = set()
    for stage, op, _, reads, writes, attrs in rows[indices[-1] + 1:]:
        if op == "import":
            continue
        for tensor in reads.split():
            key = tensor.split(":")[0]
            if key in produced:
                require(key.split("#")[0] not in overwritten, f"overwritten activation {key}")
                (saved if stage.startswith("bwd.") else outputs).add(produced[key])
        if "alias" not in attrs:
            overwritten.update(token.split("#")[0] for token in writes.split())
    return Boundary(tuple(operations), tuple(sorted(saved)), tuple(sorted(outputs)), tuple(uploads))


def check_pair(source, case, prefix):
    results = []
    for step in "AB":
        with (source / f"{case}.{step}.csv").open(encoding="utf-8", newline="") as file:
            rows = csv.reader(file)
            next(rows)
            results.append(analyze(list(rows), prefix))
    require(results[0] == results[1], f"{case} forward signature differs across updates")
    return results[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parent)
    root = parser.parse_args().source
    for case, prefix in (("gpt", "fwd.blk#0"), ("mnist", "fwd.layer#")):
        result = check_pair(root, case, prefix)
        print(case, len(result.operations), "operations")
        print("backward reads", *result.saved)
        print("other consumers", *result.outputs)
        print("host uploads", *result.uploads)
