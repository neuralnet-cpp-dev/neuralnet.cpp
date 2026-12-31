"""Numerical checks on G0 snapshots. Standard library only, independent of the DSL."""
from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from pathlib import Path


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Tensor:
    rows: int
    cols: int
    data: tuple[float, ...]

    def at(self, row: int, col: int) -> float:
        return self.data[row * self.cols + col]

    def scalar(self) -> float:
        require(len(self.data) == 1, "not a scalar")
        return self.data[0]

    def raw(self) -> bytes:
        return struct.pack(f"<{len(self.data)}f", *self.data)


Snapshot = dict[str, Tensor]


def read(path: Path) -> Snapshot:
    result = {}
    with path.open("rb") as stream:
        while header := stream.readline():
            name, rows, cols = header.decode("ascii").split()
            r, c = int(rows), int(cols)
            require(name not in result and r > 0 and c > 0, f"invalid tensor {name}")
            data = struct.unpack(f"<{r*c}f", stream.read(4 * r * c))
            require(all(map(math.isfinite, data)), f"nonfinite tensor {name}")
            result[name] = Tensor(r, c, data)
    require(bool(result), f"empty snapshot {path}")
    return result


def error(actual, expected, name: str, limit: float = 2e-6) -> float:
    delta = max(abs(a - b) for a, b in zip(actual, expected, strict=True))
    require(delta <= limit, f"{name} max error {delta} exceeds {limit}")
    return delta


def softmax(scores):
    maximum = max(scores)
    values = [math.exp(v - maximum) for v in scores]
    total = sum(values)
    return [v / total for v in values], maximum + math.log(total)


def ce_terms(s: Snapshot, prefix: str) -> tuple[float, int, Tensor]:
    logits, labels, mask = (s[f"{prefix}.{k}"] for k in ("logits", "labels", "mask"))
    valid = int(sum(mask.data))
    require(logits.cols == len(labels.data) == len(mask.data), prefix)
    if prefix != "head":
        require(valid == s[prefix + ".units"].scalar(), "wrong normalization count")
    raw = [0.] * len(logits.data)
    total = 0.
    for i, (label, keep) in enumerate(zip(labels.data, mask.data, strict=True)):
        label = int(label)
        probs, lse = softmax([logits.at(j, i) for j in range(logits.rows)])
        total += (lse - logits.at(label, i)) * keep
        for j, prob in enumerate(probs):
            raw[j * logits.cols + i] = (prob - (j == label)) * keep
    return total, valid, Tensor(logits.rows, logits.cols, tuple(raw))


def cross_entropy(s: Snapshot, prefix: str) -> tuple[dict, Tensor]:
    """Reference sum gradient before division, and actual mean gradient after CE."""
    total, valid, gradient = ce_terms(s, prefix)
    require(valid > 0, prefix)
    raw = gradient.data
    mean = Tensor(gradient.rows, gradient.cols, tuple(x / valid for x in raw))
    observed = s[prefix + ".dlogits"].data
    return {
        "loss": s[prefix + ".loss"].scalar(),
        "units": valid,
        "loss_error": error(s[prefix + ".loss"].data, [total / valid], prefix + ".loss"),
        "gradient_error": error(observed, mean.data, prefix + ".dlogits"),
        "sum_gradient_error": error([v * valid for v in observed], raw, prefix + ".sum_gradient"),
        "sum_gradient_sha256": hashlib.sha256(gradient.raw()).hexdigest(),
    }, mean


def accumulated_ce(s: Snapshot, step: str) -> dict:
    parts = {k: ce_terms(s, k) for k in (step + "_first", step + "_middle", step)}
    units = sum(count for _, count, _ in parts.values())
    require(units > 0, "empty update")
    loss = sum(value for value, _, _ in parts.values()) / units
    for key, (_, _, gradient) in parts.items():
        observed = s[key + ".dlogits"].data
        error([x * units for x in observed], gradient.data, key + ".sum_gradient")
    return {"units": units, "loss_error": error(s[step + ".loss"].data, [loss], step + ".loss")}


def projection(s: Snapshot) -> dict:
    x, w = s["head.x"], s["head.w"]
    require(s["head.logits"] == s["head.retained"], "explicit logits overwritten")
    report, grad = cross_entropy(s, "head")
    logits = (sum(w.at(i, k) * x.at(k, j) for k in range(w.cols))
              for i in range(w.rows) for j in range(x.cols))
    dx = (sum(w.at(i, k) * grad.at(i, j) for i in range(w.rows))
          for k in range(w.cols) for j in range(x.cols))
    dw = (sum(grad.at(i, j) * x.at(k, j) for j in range(x.cols))
          for i in range(w.rows) for k in range(w.cols))
    for key, values in (("logits", logits), ("dx", dx), ("dw", dw)):
        report[key + "_error"] = error(s["head." + key].data, values, key)
    return report


def attention(s: Snapshot) -> dict:
    """Dense double-precision reference for two causal sequences, no Fold or tiling."""
    x, dy = s["attention.qkv"], s["attention.dy"]
    require((x.rows, x.cols) == (12, 66), "unexpected QKV fixture")
    seq, d = x.cols // 2, x.rows // 3
    scale = 1 / math.sqrt(x.rows)
    y, dx = [0.] * len(x.data), [0.] * len(x.data)
    for i in range(x.cols):
        keys = range(i // seq * seq, i + 1)
        scores = [scale * sum(x.at(k, i) * x.at(d + k, j) for k in range(d)) for j in keys]
        probs, _ = softmax(scores)
        for k in range(d):
            y[k * x.cols + i] = sum(p * x.at(2*d+k, j) for p, j in zip(probs, keys))
        for p, j in zip(probs, keys):
            ds = p * scale * sum(dy.at(k, i) * (x.at(2*d+k, j) - y[k*x.cols+i]) for k in range(d))
            for k in range(d):
                dx[k*x.cols+i] += ds * x.at(d+k, j)
                dx[(d+k)*x.cols+j] += ds * x.at(k, i)
                dx[(2*d+k)*x.cols+j] += p * dy.at(k, i)
    report = {"y_error": error(s["attention.y"].data, y, "attention output")}
    for index, key in enumerate(("dq", "dk", "dv")):
        block = slice(index*d*x.cols, (index+1)*d*x.cols)
        report[key + "_error"] = error(s["attention.dqkv"].data[block], dx[block], key)
    return report


def adam(s: Snapshot, step: str, previous: str, n: int, *, decay=0., max_norm=0.) -> dict:
    """Check every parameter, both persistent moments and the post-update clear."""
    lr = s[step + ".lr"].scalar()
    b1, b2 = struct.unpack("<ff", struct.pack("<ff", .9, .999))
    require(s[step + ".step"].scalar() == n, "wrong update count")
    count = sum(key.startswith("initial.p.") for key in s)
    require(count > 0, "no parameters")
    scale = 1.
    if max_norm:
        norm = math.sqrt(math.fsum(x*x for i in range(count) for x in s[f"{step}.grad.{i}"].data))
        require(norm > max_norm, f"{step}: expected an active clipping constraint")
        scale = max_norm / norm
    max_errors = {"m": 0., "v": 0., "p": 0.}
    changed = False
    for i in range(count):
        g = s[f"{step}.grad.{i}"]
        require(not any(s[f"{step}.cleared.{i}"].data), "stale gradient")
        m, v, p = (s[f"{previous}.{field}.{i}"].data for field in ("m", "v", "p"))
        scaled = [scale * x for x in g.data]
        m1 = [b1*a + (1-b1)*b for a, b in zip(m, scaled, strict=True)]
        v1 = [b2*a + (1-b2)*b*b for a, b in zip(v, scaled, strict=True)]
        p1 = [a * (1 - lr * decay) - lr * (b / (1-b1**n)) / (math.sqrt(c / (1-b2**n)) + 1e-8)
              for a, b, c in zip(p, m1, v1, strict=True)]
        for field, expected in (("m", m1), ("v", v1), ("p", p1)):
            key = f"{step}.{field}.{i}"
            actual = s[key]
            require((actual.rows, actual.cols) == (g.rows, g.cols), key + " shape mismatch")
            diff = error(actual.data, expected, key, 3e-7 if field == "p" else 1e-7)
            max_errors[field] = max(max_errors[field], diff)
        changed |= p != s[f"{step}.p.{i}"].data
    require(changed, "optimizer did not update parameters")
    return max_errors


def verify(case: str, s: Snapshot, *, decay=0., max_norm=0., accumulated=False) -> dict:
    if case == "expressions":
        return {"projection": projection(s), "attention": attention(s)}
    require(s["initial.step"].scalar() == 0, "expected fresh state")
    require(s["A.lr"] != s["B.lr"] and s["A.labels"] != s["B.labels"], "identical batches")
    if case == "gpt":
        require(s["A.docs"] != s["B.docs"] and s["A.units"] != s["B.units"], "static GPT inputs")
    result = {}
    for n, (step, prev) in enumerate((("A", "initial"), ("B", "A")), 1):
        if accumulated and step == "A":
            report = accumulated_ce(s, step)
        else:
            report, _ = cross_entropy(s, step)
        report["adam_error"] = adam(s, step, prev, n, decay=decay, max_norm=max_norm)
        result[step] = report
    return result


def compare(cpu: Snapshot, gpu: Snapshot) -> dict:
    require(cpu.keys() == gpu.keys(), "different snapshot fields")
    errors = {}
    for key, a in cpu.items():
        b = gpu[key]
        require((a.rows, a.cols) == (b.rows, b.cols), key + " shape mismatch")
        # Cross-backend tolerances are for G0 diagnostics only. Same-device
        # replay must compare complete streams byte-for-byte.
        group = key.split(".")[1]
        limit = 0. if key.startswith("initial.") else (5e-5 if group == "p" else 3e-6)
        errors[group] = max(errors.get(group, 0.), error(a.data, b.data, key, limit))
    return errors
