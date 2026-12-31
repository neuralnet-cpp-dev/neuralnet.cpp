"""Audit an observed Vulkan update against the current public ComputeEngine surface."""
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

from verify import require

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "engine/abstraction/include/neuralnet.cpp/compute_engine.hpp"

# Conservative scope: record candidates have exercised FP32 semantics. An unused
# variant does not become supported just because an instrumentation hook exists.
POLICY = {
    "record": """begin_expr end_expr try_create_tensor create_tensor reshape cast clone
        gather_rows scatter_add_rows rearrange_3d transpose zero eval_expr eval_expr_reduce
        eval_expr_into matmul batched_matmul matmul_with_bias slice_rows insert_rows
        accumulate add_inplace scale_inplace row_reduce_sum col_reduce_sum col_reduce_max
        grouped_reduce_sum grouped_reduce_max""",
    "outside": """domain keepalive device describe begin_batch end_batch batch_active flush_batch
        try_begin_saved_expr
        release_idle_pool_blocks pool_stats submit_scalar_readback poll_scalar_readback
        scalar_readback_slots from_matrix to_matrix import read write copy_from get_index
        set_index temp_stats dump_temp_stats reset_temp_stats""",
    "reject": """create_offload_buffer offload_save offload_restore cast_into copy_into
        im2col col2im
        trit_pack trit_pack_into matmul_q matmul_q_t
        quantize_i8 unpack_i8 matmul_q_i8 quantized_adamw_step scan_prefix_outer scan_suffix_outer
        outer_col
        eval_expr_reduce_into eval_expr_multi_into""",
}
CLASS = {op: group for group, names in POLICY.items() for op in names.split()}
METRICS = {"dispatch", "device_alloc", "device_free", "device_ns"}
DSL = {"dsl::compute", "dsl::compute_into", "dsl::compute_reduce", "dsl::compute_reduce_into"}


def audit_surface(header: Path = ENGINE) -> dict:
    """Match the project's public NVI/virtual declaration style, never line counts."""
    text = header.read_text(encoding="utf-8").split("class ComputeEngine :", 1)[1].split("\n};", 1)[0]
    text = re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)
    sections = re.findall(r"^public:(.*?)(?=^(?:protected|private):|\Z)", text, re.S | re.M)
    public = set()
    for section in sections:
        # Class-level declarations, including ordinary void, virtual and split
        # return types. Ignore constructors, deleted assignment and data members.
        public.update(re.findall(
            r"^    (?! )[\w\[\]<>,:*& \t]+?(?:[ *&]|\n +)(\w+)\s*\(", section, re.M))
    require(public == CLASS.keys(), f"update the G0 policy for {public ^ CLASS.keys()}")
    require(len(CLASS) == sum(len(v.split()) for v in POLICY.values()), "duplicate policy")
    return {key: sorted(value.split()) for key, value in POLICY.items()}


def decode(event):
    args, op, *stage = event["name"].split("@", 2)
    return op, stage[0] if stage else "", args.split()


def logical_calls(events):
    """A Vulkan write delegates its one physical upload to copy_from."""
    calls = iter(events)
    for op, stage, args in calls:
        if op == "write":
            require(len(args) == 2 and args[0].startswith("w"), "missing upload target")
            require(next(calls, None) == ("copy_from", stage, args), "upload target mismatch")
            args = [*args, "via=copy_from"]
        yield op, stage, args


class Storage:
    """Version whole buffers. Fresh results start new lifetimes even on address reuse."""

    def __init__(self):
        self.bindings = Counter()
        self.names = {}
        self.versions = Counter()
        self.next_id = 0

    def bind(self, role, args):
        require(len(args) == 1 and args[0].startswith("r"), "expected same-domain binding")
        raw = args[0][1:].split(":")[0]
        require(raw not in self.names, f"duplicate persistent slot {role}")
        self.names[raw] = f"{role}.{self.bindings[role]}"
        self.bindings[role] += 1

    def row(self, op, stage, args):
        reads, writes, attrs = [], [], []
        for arg in args:
            if "=" in arg:
                attrs.append(arg)
                continue
            mode = arg[0]
            raw, shape, precision = arg[1:].split(":")
            require(raw != "0" and precision == "f32", f"unsupported tensor {op}/{stage}")
            if mode == "o" and op not in ("reshape", "cast"):
                require(raw not in self.names or self.names[raw].startswith("t"), "persistent alias")
                self.names[raw] = f"t{self.next_id}"
                self.next_id += 1
            require(raw in self.names, f"unbound {mode} {shape} in {op}/{stage}")
            name = self.names[raw]
            if mode == "w":
                self.versions[name] += 1
            token = f"{name}#{self.versions[name]}:{shape}:{precision}"
            if mode == "r":
                reads.append(token)
            elif mode in ("w", "o"):
                if op in ("reshape", "cast"):
                    require(reads and reads[0].split(":")[0] == token.split(":")[0],
                            f"expected zero-copy {op}")
                    attrs.append("alias")
                writes.append(token)
            else:
                raise ValueError(f"unknown access mode {mode}")
        return (stage, op, CLASS[op], " ".join(reads), " ".join(writes), " ".join(attrs))


def validate_order(rows, params):
    ops = [r[1] for r in rows]
    # Forward regions close before the loss. Adam owns the update-stage region.
    stack = None
    adam_regions = []
    for index, (stage, op, *_) in enumerate(rows):
        if op == "begin_expr":
            require(stack is None, "nested local graph")
            stack = (stage, index)
        elif op == "end_expr":
            require(stack is not None and stage == stack[0], "unbalanced local graph")
            if not stage.startswith("fwd."):
                adam_regions.append((stack[1], index))
            stack = None
    require(stack is None and len(adam_regions) == 1, "expected one local Adam graph")
    start, end = adam_regions[0]
    require(start < end, "unbalanced local graph")
    destinations = [r[4].split("#")[0] for r in rows[start+1:end] if r[4]]
    expected = [f"{kind}.{i}" for i in range(params) for kind in ("m", "v", "p")]
    require(destinations == expected, "unexpected Adam writes")
    cleared = [r[4].split("#")[0] for r in rows[end+1:] if r[1] == "zero"]
    require(cleared == [f"grad.{i}" for i in range(params)], "missing or reordered gradient clear")
    if "submit_scalar_readback" in ops:
        loss = next(i for i, r in enumerate(rows) if r[:2] == ("ce.lossum", "eval_expr_reduce"))
        grad = next(i for i, r in enumerate(rows) if r[:2] == ("ce.grad", "eval_expr_into"))
        require(loss < grad < start, "overwrite before loss or after Adam")
        old = rows[loss][3].split()[0]
        require(old in rows[grad][3].split() and rows[grad][4] == old.replace("#0:", "#1:"),
                "logits storage not reused after loss")


def update(events, storage, path):
    profile = Counter(e["name"] for e in events if e["cat"] not in ("stage", "nn.step"))
    metadata = [decode(e) for e in events if e["cat"] == "nn.step"]
    calls = Counter(op for op, _, _ in metadata)
    rows = []
    for op, stage, args in logical_calls(item for item in metadata if item[0] not in METRICS):
        require(CLASS.get(op) in ("record", "outside"), f"unsupported operation {op}")
        rows.append(storage.row(op, stage, args))
    # import(t) forwards to import(t, precision) and both install profiler frames.
    # Same-domain aliases carry one metadata record and no additional device work.
    for op in profile.keys() | calls.keys():
        if op in DSL | METRICS | {"begin_expr", "end_expr", "poll_scalar_readback"}:
            continue
        require(op in CLASS, f"unclassified profiler call {op}")
        if op == "import":
            require(calls[op] <= profile[op] <= 2*calls[op], "missing import metadata")
        else:
            require(calls[op] == profile[op], f"incomplete metadata for {op}")
    validate_order(rows, storage.bindings["p"])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("stage", "operation", "policy", "reads", "writes_or_results", "attributes"))
        writer.writerows(rows)
    return {"dispatches": calls["dispatch"], "inventory_rows": len(rows),
            "operations": {k: calls[k] for k in sorted(calls.keys() - METRICS)},
            "dsl": {k: profile[k] for k in sorted(DSL)}}


def inventory(trace: Path, out: Path) -> dict:
    events = json.loads(trace.read_text(encoding="utf-8"))["traceEvents"]
    starts = [i for i, e in enumerate(events) if e["name"] == "update.start"]
    require(len(starts) == 2, "need two marked updates")
    storage = Storage()
    live = peak = 0
    for i, e in enumerate(events):
        if e["cat"] != "nn.step":
            continue
        op, stage, args = decode(e)
        if i < starts[0] and stage.startswith("bind."):
            storage.bind(stage[5:], args)
        if op in ("device_alloc", "device_free"):
            size = int(args[0].split("=")[1])
            live += size if op == "device_alloc" else -size
            require(live >= 0, "incomplete device allocation history")
            peak = max(peak, live)
    n = storage.bindings["p"]
    require(n and all(storage.bindings[k] == n for k in ("m", "v", "grad")), "missing state bindings")
    require(peak > 0, "no device allocation trace")
    result = {"parameter_tensors": n, "device_local_pool_peak_bytes": peak}
    for step, start, stop in zip("AB", starts, [starts[1], len(events)], strict=True):
        end = next(i for i in range(start, stop) if events[i]["name"] == "update." + step)
        report = update(events[start+1:end], storage, out / f"{trace.stem}.{step}.csv")
        # Timestamps resolve at reap, potentially after the CPU update has returned.
        metrics = [decode(e) for e in events[start:stop] if e["cat"] == "nn.step"]
        samples = [int(a[0].split("=")[1]) for op, _, a in metrics if op == "device_ns"]
        require(report["dispatches"] > 0, "missing dispatch events")
        report["timestamp_pairs"] = len(samples)
        report["gpu_kernel_ms"] = (sum(samples) / 1e6
                                   if len(samples) == report["dispatches"] else None)
        report["readback_polls"] = sum(op == "poll_scalar_readback" for op, _, _ in metrics)
        result[step] = report
    return result
