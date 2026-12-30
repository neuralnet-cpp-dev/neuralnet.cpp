"""校验 cli_updates.py 的门禁本身能失败：对真实 trace 做单点变异，逐条要求断言报错。

`check_trace_order` 是"语义事件单线程 / 提交与回读的时间窗嵌套"的门禁，它必须能在
属性被破坏时失败，否则"全过"没有意义。本脚本对**已采集的真实 trace** 施加一处定点
修改（改 tid / 挪时间戳 / 复制事件 / 搬时间窗），要求抛出含指定片段的错误；每个用例
都先在原始 trace 上跑一次（必须通过），保证变异是唯一变量。

用法：
    python -X utf8 research/training-step-graph/cli_updates_selftest.py \
        --ring-trace build/.../S10-slot/t.json \
        --eval-trace build/.../S11-eval/t.json \
        --image-trace build/.../S1-mlp/S1-mlp.json

trace 由 cli_updates.py 以 --keep 跑出来（S10 = 9 步 / 8 槽的环回绕夹具、S11 = 带
test 子集的评估夹具、S1 = 图像同步回读）。
"""

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cli_updates as cu  # noqa: E402  （门禁主体；本脚本只做变异自检）


def load(path):
    return json.loads(Path(path).read_bytes())["traceEvents"]


def resort(events):
    events.sort(key=lambda e: (e["ts"], 0 if e["name"].startswith(cu.EV) else 1))


def find(events, name):
    return [e for e in events if e["name"] == cu.EV + name]


def run_check(events, expect_eval=False, image=False):
    checker = cu.Checker("selftest", events)
    groups = checker.groups()
    checker.check_trace_order(groups, image=image, expect_eval=expect_eval)


def expect_ok(label, events, expect_eval=False, image=False):
    try:
        run_check(events, expect_eval=expect_eval, image=image)
    except ValueError as exc:
        raise SystemExit(f"[FAIL] {label}: 原始 trace 未通过门禁：{exc}")
    print(f"[PASS] {label}: 原始 trace 通过")


def expect_fail(label, events, want, mutate, expect_eval=False, image=False):
    mutated = copy.deepcopy(events)
    mutate(mutated)
    resort(mutated)
    try:
        run_check(mutated, expect_eval=expect_eval, image=image)
    except ValueError as exc:
        if want not in str(exc):
            raise SystemExit(f"[FAIL] {label}: 报错不含 {want!r}，实际：{exc}")
        print(f"[PASS] {label}: {exc}")
        return
    raise SystemExit(f"[FAIL] {label}: 变异后仍然通过（门禁无效）")


def span_of(events, name, ts):
    for e in events:
        if e["ph"] == "X" and e["name"] == name and e["ts"] <= ts <= e["ts"] + e.get("dur", 0):
            return e
    raise SystemExit(f"夹具里找不到覆盖 ts={ts} 的 {name} 时间窗")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ring-trace", type=Path, required=True,
                        help="文本 9 步 / 8 槽的 trace（S10）")
    parser.add_argument("--eval-trace", type=Path, required=True,
                        help="带 test 子集的 trace（S11）")
    parser.add_argument("--image-trace", type=Path, required=True,
                        help="图像同步回读的 trace（S1）")
    args = parser.parse_args()

    ring = load(args.ring_trace)
    resort(ring)
    expect_ok("ring/base", ring)

    # ① 语义事件串到别的线程（更新语义被后台线程执行）
    def cross_thread(events):
        e = find(events, "report")[0]
        e["tid"] += 1

    expect_fail("ring/cross-thread", ring, "个线程", cross_thread)

    # ② 裁剪事件漏出 train.update 时间窗
    def clip_out(events):
        clip = find(events, "clip")[0]
        clip["ts"] = find(events, "preflight")[0]["ts"] - 1_000_000

    expect_fail("ring/clip-out-of-window", ring, "不在 train.update 时间窗内", clip_out)

    # ③ 回读提交早于本步 report（提交/回读的顺序倒置）
    def submit_before_report(events):
        sub = find(events, "readback_submit")[0]
        rep = [e for e in find(events, "report") if e["args"]["updated"]][0]
        sub["ts"] = rep["ts"] - 1_000

    expect_fail("ring/submit-before-report", ring, "回读提交早于 report(updated)",
                submit_before_report)

    # ④ 回读完成早于提交（时间窗倒置）
    def done_before_submit(events):
        sub = find(events, "readback_submit")[0]
        done = [e for e in find(events, "readback_done")
                if e["args"]["step"] == sub["args"]["step"]][0]
        done["ts"] = sub["ts"] - 1_000

    expect_fail("ring/done-before-submit", ring, "回读完成早于提交", done_before_submit)

    # ⑤ 槽位环回后结果仍未取回（环复用覆盖未读值）
    def ring_overwrite(events):
        subs = {e["args"]["step"]: e for e in find(events, "readback_submit")}
        slots = find(events, "readback_submit")[0]["args"]["slots"]
        done = [e for e in find(events, "readback_done") if e["args"]["step"] == 0][0]
        done["ts"] = subs[slots]["ts"] + 1_000

    expect_fail("ring/slot-reuse-lost", ring, "槽位环回", ring_overwrite)

    # ⑥ 末次提交之后仍有训练活动（收尾夹了半组）
    def trailing_preflight(events):
        writes = find(events, "param_write")
        last = max(e["ts"] for e in writes)
        clone = copy.deepcopy(find(events, "preflight")[0])
        clone["ts"] = last + 1_000
        clone["args"]["starts_update"] = 0
        events.append(clone)

    expect_fail("ring/trailing-training", ring, "末次参数提交之后仍有训练活动",
                trailing_preflight)

    # ⑦ 一个 step 时间窗里出现两次参数提交
    def double_write(events):
        first = find(events, "param_write")[0]
        clone = copy.deepcopy(first)
        clone["ts"] = first["ts"] + 100
        events.append(clone)

    expect_fail("ring/double-write", ring, "一个 step 时间窗内出现 2 次参数提交", double_write)

    # ⑧ step 时间窗与提交事件失配（窗口整体挪走）
    def step_window_off(events):
        for e in events:
            if e["ph"] == "X" and e["name"] == "step":
                e["ts"] += 10_000_000
                e["dur"] = 0

    expect_fail("ring/step-window-off", ring, "不在任何 step 时间窗内", step_window_off)

    # ⑨ 无 test 子集却要求评估 ⇒ 必须失败（证明 expect_eval 不是空断言）
    expect_fail("ring/eval-required-but-absent", ring, "没有前向时间窗", lambda events: None,
                expect_eval=True)

    ev = load(args.eval_trace)
    resort(ev)
    expect_ok("eval/base", ev, expect_eval=True)

    # ⑩ 评估的前向被挪到末次提交之前 ⇒ 评估不再位于提交之后
    def eval_before_commit(events):
        last = max(e["ts"] for e in find(events, "param_write"))
        for e in events:
            if e["ph"] == "X" and e["name"] == "fwd.model" and e["ts"] > last:
                e["ts"] = last - 5_000_000

    expect_fail("eval/forward-before-commit", ev, "没有前向时间窗", eval_before_commit,
                expect_eval=True)

    img = load(args.image_trace)
    resort(img)
    expect_ok("image/base", img, image=True)

    # ⑪ 图像同步回读早于参数提交
    def readback_before_write(events):
        rb = find(events, "readback")[0]
        pw = [e for e in find(events, "param_write")
              if e["args"]["step_after"] == rb["args"]["step"]][0]
        rb["ts"] = pw["ts"] - 1_000

    expect_fail("image/readback-before-write", img, "同步回读早于参数提交",
                readback_before_write, image=True)

    print("自检通过：10 处定点变异 + 1 个无变异对照，全部按预期判决。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
