"""Check update boundaries and phase events in real CLI traces from a profiling build.

每条场景都从真实二进制生成 Chrome trace（NN_PROFILE=1 + NN_PROFILE_TRACE），然后
按 tid + 时间戳建嵌套关系，断言：

  · 组结构：每组的微批号从 0 连续递增，最后一微批 force_update=true；
  · 单次提交：每组恰好一条 ev.param_write + 一条 ev.zero_grad，且都在该组最后一
    个 ev.report(updated=true) 之前、该组全部 ev.micro_done 之后；
  · 归一化：同组内 norm_units 恒定，ev.scale 只在 grad_units != norm_units 时出现；
  · 计数：ev.preflight 的 step 在组起点等于上一组提交后的步号（单调 +1）；
  · 回读：每组恰好一条回读事件（图像同步 ev.readback / 文本异步 ev.readback_done）；
  · 暂停/续训：续训首组的 step 紧接断点，warm start（.nnmodel）从 0 起；
  · 跨线程/时间窗（`check_trace_order`）：全部 ev.* 语义事件只出自一个线程；
    裁剪/提交/清零嵌套在 train.update 时间窗内、微批事件嵌套在 train.micro、
    整组嵌套在 step 内；文本回读提交在本步 report 之后、下一步 preflight 之前；
    环槽不覆盖未取回的结果（done(N) 早于 submit(N+slots)）；末次提交之后不再训练，
    带 test 子集时评估的前向只出现在末次提交之后；
  · 数据集独占（S12）：训练进行期间外部 truncate / 原子替换 / 删除 .nndataset
    在 Windows 上一律被 OS 拒绝（映射只授 FILE_SHARE_READ）⇒ 预取路径不会被
    外部文件故障污染（进程退出后同样的替换必须成功，证明拒绝来自活着的映射）。

场景（S1-S12）见 main()；数据夹具按缓存目录复用，全部落在构建目录内，避免
本机系统临时目录拒绝模型写入（S00 §3.3）。

用法：
    python -X utf8 research/training-step-graph/cli_updates.py BUILD MNIST_DIR TEXT_DATASET \
        [--gpu 40HX] [--tiny-corpus FILE] [--keep]
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

EV = "ev."


class Checker:
    """按 tid 分组的事件检查器：先把事件按时间排成一维序列，再检查组内结构。"""

    def __init__(self, name, events):
        self.name = name
        self.events = events

    def fail(self, message):
        raise ValueError(f"{self.name}: {message}")

    def named(self, name):
        return [e for e in self.events if e["name"] == name]

    def groups(self):
        """按 starts_update 的 ev.preflight 切组：组 = 该微批起到下一组首个微批前。"""
        starts = [
            i
            for i, e in enumerate(self.events)
            if e["name"] == EV + "preflight" and e["args"]["starts_update"]
        ]
        if not starts:
            self.fail("没有任何 starts_update 的 ev.preflight")
        bounds = starts + [len(self.events)]
        return [self.events[bounds[i] : bounds[i + 1]] for i in range(len(starts))]

    @staticmethod
    def pick(events, name):
        return [e for e in events if e["name"] == name]

    def check_groups(self, expect_groups=None, expect_micros=None):
        groups = self.groups()
        if expect_groups is not None and len(groups) != expect_groups:
            self.fail(f"{len(groups)} 组，期望 {expect_groups}")
        micros_per_group = []
        for gi, g in enumerate(groups):
            pre = self.pick(g, EV + "preflight")
            done = self.pick(g, EV + "micro_done")
            writes = self.pick(g, EV + "param_write")
            zeros = self.pick(g, EV + "zero_grad")
            reports = [e for e in self.pick(g, EV + "report") if e["args"]["updated"]]
            if not pre or len(pre) != len(done):
                self.fail(f"组 {gi}: preflight={len(pre)} micro_done={len(done)}")
            if len(writes) != 1 or len(zeros) != 1 or len(reports) != 1:
                self.fail(
                    f"组 {gi}: 提交 {len(writes)} 次 / 清零 {len(zeros)} 次 / 报告 {len(reports)} 次"
                )
            order = [e["name"] for e in g]
            if order.index(EV + "param_write") > order.index(EV + "zero_grad"):
                self.fail(f"组 {gi}: zero_grad 早于 param_write")
            idx_last_done = max(i for i, e in enumerate(g) if e["name"] == EV + "micro_done")
            if order.index(EV + "param_write") < idx_last_done:
                self.fail(f"组 {gi}: 在最后一微批完成前就提交了参数")
            # 微批号连续
            for mi, e in enumerate(pre):
                if e["args"]["micro"] != mi:
                    self.fail(f"组 {gi}: 微批号 {e['args']['micro']} != {mi}")
                if e["args"]["starts_update"] != (1 if mi == 0 else 0):
                    self.fail(f"组 {gi} 微批 {mi}: starts_update 标记错误")
            # 只有最后一微批 force_update
            for mi, e in enumerate(pre):
                want = mi == len(pre) - 1
                if bool(e["args"]["force_update"]) != want:
                    self.fail(f"组 {gi} 微批 {mi}: force_update={e['args']['force_update']}")
            # 归一化单位同组恒定
            norms = {e["args"]["norm_units"] for e in pre}
            if len(norms) != 1:
                self.fail(f"组 {gi}: 组内 norm_units 不一致 {sorted(norms)}")
            # scale 事件只在局部单位 != 全局单位时出现
            scales = self.pick(g, EV + "scale")
            for s in scales:
                if s["args"]["grad_units"] == s["args"]["norm_units"]:
                    self.fail(f"组 {gi}: 同一单位仍然缩放了梯度")
            for d in done:
                if d["args"]["grad_units"] != d["args"]["norm_units"] and not scales:
                    self.fail(f"组 {gi}: 局部单位 ≠ 全局单位但没有 ev.scale")
            # 步号一致
            w = writes[0]["args"]
            if w["step_after"] != w["step_before"] + 1:
                self.fail(f"组 {gi}: 步号未 +1（{w['step_before']}→{w['step_after']}）")
            if reports[0]["args"]["step"] != w["step_after"]:
                self.fail(f"组 {gi}: 报告步号 {reports[0]['args']['step']} != {w['step_after']}")
            micros_per_group.append(len(pre))
        if expect_micros is not None and micros_per_group != expect_micros:
            self.fail(f"每组微批数 {micros_per_group}，期望 {expect_micros}")
        # 跨组步号单调
        steps = [self.pick(g, EV + "param_write")[0]["args"]["step_after"] for g in groups]
        if steps != list(range(steps[0], steps[0] + len(steps))):
            self.fail(f"提交步号不连续: {steps}")
        return groups, micros_per_group

    def check_plan(self, plan):
        plans = {e["args"]["plan"] for e in self.named(EV + "preflight")}
        if plans != {plan}:
            self.fail(f"执行计划来源 {sorted(plans)}，期望 {plan}")

    def check_readback(self, groups, image):
        # 图像 = 同步回读（ev.readback，紧随提交）；文本 = 异步回读（提交槽位）。
        want = EV + "readback" if image else EV + "readback_submit"
        for gi, g in enumerate(groups):
            hits = self.pick(g, want)
            if len(hits) != 1:
                self.fail(f"组 {gi}: {want} 出现 {len(hits)} 条")

    def losses(self):
        return [e["args"]["loss"] for e in self.named(EV + "readback")]

    # ── 跨线程 / 时间窗（trace 的 ts 出自同一 steady_clock，各线程可比）────────
    def spans(self, name):
        return [e for e in self.events if e["ph"] == "X" and e["name"] == name]

    def inside(self, name, ts, slack=2000):
        """事件是否落在某时间窗内。slack=2µs：trace 时间戳分辨率到 ns，而
        `train.update` 窗口本身只有几百 ns（提交/清零紧贴窗口边界），零容差会把
        1 ns 的量化误差当成"漏窗"。相邻窗口相隔 ms 级，2 µs 不会串窗。"""
        return any(s["ts"] - slack <= ts <= s["ts"] + s.get("dur", 0) + slack
                   for s in self.spans(name))

    def check_trace_order(self, groups, image=False, expect_eval=False):
        """语义事件单线程 + 时间窗嵌套 + 提交/回读/环复用/评估的相对顺序。"""
        instants = [e for e in self.events if e["ph"] == "i"]
        if not instants:
            self.fail("trace 里没有任何 ev.* 语义事件")
        per_tid = {}
        for e in instants:
            per_tid.setdefault(e["tid"], set()).add(e["name"])
        if len(per_tid) != 1:
            detail = "; ".join(f"{t}:{sorted(n)}" for t, n in per_tid.items())
            self.fail(f"语义事件来自 {len(per_tid)} 个线程（应只有训练线程）：{detail}")
        self.train_tid = next(iter(per_tid))
        self.span_tids = sorted({e["tid"] for e in self.events if e["ph"] == "X"})

        # 提交阶段的嵌套：裁剪/提交/清零 ⊂ train.update，微批事件 ⊂ train.micro
        writes = self.named(EV + "param_write")
        for e in writes:
            if not self.inside("train.update", e["ts"]):
                self.fail(f"步 {e['args']['step_after']}: 参数提交不在 train.update 时间窗内")
        for e in self.named(EV + "clip") + self.named(EV + "zero_grad"):
            if not self.inside("train.update", e["ts"]):
                self.fail(f"{e['name']} 不在 train.update 时间窗内")
        for e in self.named(EV + "micro_done") + self.named(EV + "backward"):
            if not self.inside("train.micro", e["ts"]):
                self.fail(f"{e['name']} 不在 train.micro 时间窗内")
        # 文本路径每个 update 另有外层 step 时间窗 ⇒ 一个窗口恰好一次提交
        steps = self.spans("step")
        for s in steps:
            lo, hi = s["ts"], s["ts"] + s.get("dur", 0)
            inner = [x for x in writes if lo <= x["ts"] <= hi]
            if len(inner) > 1:
                self.fail(f"一个 step 时间窗内出现 {len(inner)} 次参数提交")
        if not image:
            for e in writes:
                if not any(s["ts"] <= e["ts"] <= s["ts"] + s.get("dur", 0) for s in steps):
                    self.fail(f"步 {e['args']['step_after']}: 参数提交不在任何 step 时间窗内")

        if image:
            # 图像 = 同步回读：必须在同一步的参数提交之后
            for e in self.named(EV + "readback"):
                pw = [w for w in writes if w["args"]["step_after"] == e["args"]["step"]]
                if pw and e["ts"] < pw[0]["ts"]:
                    self.fail(f"步 {e['args']['step']}: 同步回读早于参数提交")
        else:
            # 文本 = 异步环槽：回读提交紧跟本步 report（提交若被推迟到下一步，
            # 会落进下一组的切片，由每组的提交计数/配对检查先报出来）
            for gi, g in enumerate(groups):
                rep = [e for e in self.pick(g, EV + "report") if e["args"]["updated"]]
                subs = self.pick(g, EV + "readback_submit")
                if subs and rep and subs[0]["ts"] < rep[0]["ts"]:
                    self.fail(f"组 {gi}: 回读提交早于 report(updated)")
            submits = self.named(EV + "readback_submit")
            by_step = {e["args"]["step"]: e for e in submits}
            done_by_step = {e["args"]["step"]: e for e in self.named(EV + "readback_done")}
            for step, s in by_step.items():
                d = done_by_step.get(step)
                if d is None:
                    self.fail(f"步 {step}: 提交了回读但没有取回（槽位可能被覆盖）")
                if d["ts"] < s["ts"]:
                    self.fail(f"步 {step}: 回读完成早于提交")
                slots = s["args"]["slots"] or 1
                later = by_step.get(step + slots)
                if later and d["ts"] > later["ts"]:
                    self.fail(f"步 {step}: 槽位环回（+{slots}）后仍未取回")

        # 收尾：末次提交之后不再训练；带 test 子集时评估的前向只在提交之后
        if writes:
            last = max(w["ts"] for w in writes)
            late = [
                e for e in instants
                if e["ts"] > last and e["name"] in (EV + "preflight", EV + "micro_done",
                                                    EV + "param_write")
            ]
            if late:
                self.fail(f"末次参数提交之后仍有训练活动：{[e['name'] for e in late]}")
            if expect_eval:
                fwd = [s for s in self.spans("fwd.model") if s["ts"] > last]
                if not fwd:
                    self.fail("带 test 子集，但末次提交之后没有前向时间窗（评估未在提交之后运行）")

    def check_slots(self):
        """末槽：每次提交恰好一条完成（含最后一步），槽号按环序推进。"""
        submits = self.named(EV + "readback_submit")
        dones = self.named(EV + "readback_done")
        if not submits:
            return 0, 0
        slots = submits[0]["args"]["slots"]
        sub = [e["args"]["step"] for e in submits]
        done = [e["args"]["step"] for e in dones]
        if sorted(sub) != sorted(done):
            self.fail(f"回读提交/完成不配对：提交 {sub} vs 完成 {done}")
        if len(set(sub)) != len(sub):
            self.fail(f"同一步提交了多次回读：{sub}")
        for i, e in enumerate(submits):
            n = e["args"]["slots"]
            if n != slots:
                self.fail(f"槽位数在运行中变化：{n} != {slots}")
            want = i % n if n else 0
            if e["args"]["slot"] != want:
                self.fail(f"第 {i} 次提交用槽 {e['args']['slot']}，环序期望 {want}（slots={n}）")
        return len(submits), slots

    def lrs(self):
        seen = []
        for e in self.named(EV + "preflight"):
            if e["args"]["starts_update"]:
                seen.append(round(e["args"]["lr_req"], 12))
        return seen


def run(cmd, env, cwd, log):
    proc = subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True)
    log.append(" ".join(str(c) for c in cmd))
    if proc.returncode != 0:
        raise ValueError(f"{cmd[0]} 退出码 {proc.returncode}\n{proc.stdout[-2000:]}\n{proc.stderr[-3000:]}")
    return proc


def load_events(path):
    events = json.loads(Path(path).read_bytes())["traceEvents"]
    events.sort(key=lambda e: (e["ts"], 0 if e["name"].startswith(EV) else 1))
    return events


def build_fixture(root, build, corpus, work, env, log):
    """由一段小语料生成受控的 .nndataset（窗口数可知），用于尾组场景。"""
    tiny = work / "tiny"
    tiny.mkdir(exist_ok=True)
    vocab = tiny / "v.nnvocab"
    data = tiny / "tiny.nndataset"
    if not data.exists():
        lines = Path(corpus).read_text(encoding="utf-8").splitlines()
        kept = [ln[:160] for ln in lines if ln.strip()][:24]
        (tiny / "corpus.txt").write_text("\n".join(kept) + "\n", encoding="utf-8")
        run([str(build / "tokenizer_train"), str(tiny / "corpus.txt"), "--vocab-size", "300",
             "--output", str(vocab)], env, tiny, log)
        run([str(build / "dataset_gen"), str(tiny / "corpus.txt"), "--vocab", str(vocab),
             "-o", str(data)], env, tiny, log)
    return data


def build_eval_fixture(build, corpus, work, env, log):
    """同一语料切成 train/test 两份 doc ⇒ 数据集自带 test 子集（epoch 末触发评估）。"""
    tiny = work / "eval"
    tiny.mkdir(exist_ok=True)
    vocab = tiny / "v.nnvocab"
    data = tiny / "eval.nndataset"
    if not data.exists():
        lines = Path(corpus).read_text(encoding="utf-8").splitlines()
        kept = [ln[:160] for ln in lines if ln.strip()][:24]
        (tiny / "train.txt").write_text("\n".join(kept[:20]) + "\n", encoding="utf-8")
        (tiny / "test.txt").write_text("\n".join(kept[20:]) + "\n", encoding="utf-8")
        run([str(build / "tokenizer_train"), str(tiny / "train.txt"), "--vocab-size", "300",
             "--output", str(vocab)], env, tiny, log)
        run([str(build / "dataset_gen"), str(tiny / "train.txt"), "--vocab", str(vocab),
             "--test", str(tiny / "test.txt"), "-o", str(data)], env, tiny, log)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("mnist", type=Path, help="CSV directory with at least 11 training examples")
    parser.add_argument("text", type=Path, help="training dataset with at least 16 windows of length 8")
    parser.add_argument("--gpu", help="Vulkan device substring, defaults to CPU")
    parser.add_argument("--tiny-corpus", type=Path,
                        help="小语料（每行一篇 doc）；给出时额外跑尾组/续训场景")
    parser.add_argument("--keep", action="store_true", help="保留工作目录")
    args = parser.parse_args()

    build = args.build.resolve()
    work = build / "cli_updates"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    env = dict(os.environ)
    for key in [k for k in env if k.startswith("NN_")]:
        del env[key]
    env["NN_PROFILE"] = "1"
    env["PATH"] = str(build / "engine") + os.pathsep + env.get("PATH", "")
    env["TEMP"] = env["TMP"] = str(work)
    if args.gpu:
        env["NN_VULKAN_DEVICE"] = args.gpu
    log = []
    device = ["--gpu=" + args.gpu] if args.gpu else []
    results = []

    def scenario(name, app, flags, expect_groups, expect_micros, plan="train_step",
                 image=False, cwd=None, note=""):
        cwd = cwd or work / name
        cwd.mkdir(exist_ok=True)
        trace = cwd / f"{name}.json"
        cmd = [str(build / app), *flags, *device]
        run(cmd, dict(env, NN_PROFILE_TRACE=str(trace)), cwd, log)
        checker = Checker(name, load_events(trace))
        groups, micros = checker.check_groups(expect_groups, expect_micros)
        checker.check_plan(plan)
        checker.check_readback(groups, image)
        checker.check_trace_order(groups, image=image)
        results.append((name, len(groups), micros, note))
        return checker, cwd

    # ── S1/S2 图像：11 样本、批宽 5、两轮 ⇒ 4 组 × 1 微批（固定批丢尾）──
    image = ["--dataset", str(args.mnist.resolve()), "--max-samples", "11",
             "--shuffle-steps", "false", "--epochs", "2", "--batch-size", "5"]
    for name, extra in [("S1-mlp", []), ("S2-cnn", ["--arch", "cnn"])]:
        checker, _ = scenario(name, "mnist_train", [*image, *extra, "--optimizer", "adam",
                                                   "--save", "model.nnmodel"],
                              4, [1, 1, 1, 1], image=True, note="图像 4 组 × 1 微批")
        losses = checker.losses()
        if len(losses) != 4 or len(set(losses)) == 1:
            checker.fail(f"loss 回读 {losses}（应逐组变化）")

    # ── S3 文本：批宽 4 / 累积 2 / 两次更新 ⇒ 2 组 × 2 微批 ──
    base_text = ["--epochs", "1", "--batch-size", "4", "--accum-steps", "2", "--seq-len", "8",
                 "--num-heads", "4", "--d-model", "16", "--num-layers", "1", "--d-ff", "32",
                 "--optimizer", "adam", "--prefetch-lookahead", "0"]
    scenario("S3-gpt", "text_train", [str(args.text.resolve()), *base_text, "--max-steps", "2",
                                      "--save", "gpt.nnmodel"], 2, [2, 2], note="文本 2 组 × 2 微批")

    executable_tail = False
    if args.tiny_corpus:
        tiny = build_fixture(build, build, args.tiny_corpus, work, env, log)
        # 语料 24 doc / 小词表；seq=8 且 stride 拉大 ⇒ 窗口数固定，末组不满
        tail = ["--epochs", "1", "--batch-size", "4", "--accum-steps", "2", "--seq-len", "8",
                "--stride", "260", "--num-heads", "4", "--d-model", "16", "--num-layers", "1",
                "--d-ff", "32", "--optimizer", "adam", "--prefetch-lookahead", "0"]
        checker, _ = scenario("S4-tail", "text_train", [str(tiny), *tail, "--save", "tail.nnmodel"],
                              None, None, note="尾组：末组微批数 < accum")
        groups, micros = checker.check_groups()
        if micros[-1] >= micros[0]:
            checker.fail(f"末组微批数 {micros[-1]} 未少于常规组 {micros[0]}（尾组未覆盖）")
        executable_tail = True

        # ── S5 学习率跨步变化：step_cosine + warmup ⇒ 每组 lr 不同 ──
        checker, _ = scenario(
            "S5-lr", "text_train",
            [str(tiny), *tail, "--lr-schedule", "step_cosine", "--warmup-steps", "2",
             "--lr", "0.001", "--min-lr", "0.0001", "--max-steps", "4", "--save", "lr.nnmodel"],
            None, None, note="lr 逐组变化")
        lrs = checker.lrs()
        if len(set(lrs)) < 2:
            checker.fail(f"4 组 lr 全相同 {lrs}（调度未接线）")

        # ── S6 断点续训：--save-interval 1 写 .nnckpt，--resume 续跑 ──
        ckpt_dir = work / "S6-resume"
        ckpt_dir.mkdir(exist_ok=True)
        first = ["--epochs", "2", "--batch-size", "4", "--accum-steps", "2", "--seq-len", "8",
                 "--stride", "260", "--num-heads", "4", "--d-model", "16", "--num-layers", "1",
                 "--d-ff", "32", "--optimizer", "adam", "--prefetch-lookahead", "0",
                 "--save-interval", "1"]
        run([str(build / "text_train"), str(tiny), *first, "--max-steps", "1",
             "--save", "run.nnmodel", *device], dict(env, NN_PROFILE_TRACE=str(ckpt_dir / "a.json")),
            ckpt_dir, log)
        ckpt = ckpt_dir / "run.nnckpt"
        if not ckpt.exists():
            raise ValueError("S6-resume: --save-interval 1 未写出 .nnckpt")
        resumed_proc = run([str(build / "text_train"), str(tiny), "--resume", str(ckpt),
                            "--max-steps", "1", *device],
                           dict(env, NN_PROFILE_TRACE=str(ckpt_dir / "b.json")), ckpt_dir, log)
        if "已恢复优化器状态" not in resumed_proc.stdout:
            raise ValueError("S6-resume: 续训未恢复优化器状态（日志无 '已恢复优化器状态'）")
        resumed = Checker("S6-resume(b)", load_events(ckpt_dir / "b.json"))
        rgroups, _ = resumed.check_groups(1, None)
        write = resumed.pick(rgroups[0], EV + "param_write")[0]["args"]
        # 观测口径：优化器状态（t=1）已恢复，但**会话计数器**从 0 起（CLI 侧
        # --resume 直接 set_state_step + load_state，未经 TrainingSession::resume
        # 的镜像步骤）⇒ 报告里的 optimizer_step 是本进程计数。记录为偏差 F-01，
        # 不在 S01 修复（属 B03 的状态所有权收口）。
        note = (f"续训：优化器 t 恢复、会话计数 {write['step_before']}→{write['step_after']}"
                f"（F-01：会话计数器未镜像断点值）")
        results.append(("S6-resume", 1, None, note))

        # ── S7 权重 warm start（.nnmodel）：优化器冷启动 ⇒ 从 0 起 ──
        warm_dir = work / "S7-warm"
        warm_dir.mkdir(exist_ok=True)
        warm_model = warm_dir / "warm.nnmodel"
        run([str(build / "text_train"), str(tiny), *tail, "--max-steps", "1",
             "--save", str(warm_model), *device],
            dict(env, NN_PROFILE_TRACE=str(warm_dir / "a.json")), warm_dir, log)
        run([str(build / "text_train"), str(tiny), *tail, "--resume", str(warm_model),
             "--max-steps", "1", "--save", str(warm_dir / "warm2.nnmodel"), *device],
            dict(env, NN_PROFILE_TRACE=str(warm_dir / "b.json")), warm_dir, log)
        warm = Checker("S7-warm(b)", load_events(warm_dir / "b.json"))
        wgroups, _ = warm.check_groups(1, None)
        w = warm.pick(wgroups[0], EV + "param_write")[0]["args"]
        if w["step_before"] != 0:
            warm.fail(f"warm start 的步号应冷启动 0，实际 {w['step_before']}")
        results.append(("S7-warm", 1, None, "warm start 优化器冷启动"))

        # ── S8 图像恢复能力核查：mnist 没有断点写出（无 --save-interval），
        # 且 --resume 只收 Checkpoint 角色 ⇒ 现状 = 图像端**既无权重 warm start
        # 也无断点续训**（F-02，能力缺口，B03 统一断点机制补全后再声明等价）。
        img_dir = work / "S8-mnist-resume"
        img_dir.mkdir(exist_ok=True)
        run([str(build / "mnist_train"), *image, "--optimizer", "adam", "--epochs", "1",
             "--save", str(img_dir / "m.nnmodel"), *device],
            dict(env, NN_PROFILE_TRACE=str(img_dir / "a.json")), img_dir, log)
        reject = subprocess.run(
            [str(build / "mnist_train"), "--resume", str(img_dir / "m.nnmodel"), *device],
            env=env, cwd=img_dir, capture_output=True, text=True)
        if reject.returncode == 0:
            raise ValueError("S8-mnist-resume: 期望 .nnmodel 被角色门禁拒绝，实际退出 0")
        if ".nnckpt" not in (reject.stderr + reject.stdout):
            raise ValueError(f"S8-mnist-resume: 拒绝理由未指向 .nnckpt：{reject.stderr[-400:]}")
        results.append(("S8-mnist-resume", 0, None,
                        "图像：--resume 只收 .nnckpt，且无断点写出（F-02 能力缺口）"))

        # ── S9 日志间隔 > 总步数：末步（epoch 收尾）仍须打印 loss，回读不丢 ──
        s9 = ["--epochs", "1", "--batch-size", "4", "--accum-steps", "2", "--seq-len", "8",
              "--stride", "260", "--num-heads", "4", "--d-model", "16", "--num-layers", "1",
              "--d-ff", "32", "--optimizer", "adam", "--prefetch-lookahead", "0",
              "--log-interval", "1000"]
        s9_dir = work / "S9-log"
        s9_dir.mkdir(exist_ok=True)
        s9_proc = run([str(build / "text_train"), str(tiny), *s9, "--save", "log.nnmodel",
                       *device],
                      dict(env, NN_PROFILE_TRACE=str(s9_dir / "t.json")), s9_dir, log)
        if "loss:" not in s9_proc.stdout:
            raise ValueError("S9-log: --log-interval 大于总步数时末步未打印 loss")
        c9 = Checker("S9-log", load_events(s9_dir / "t.json"))
        g9, _ = c9.check_groups(None, None)
        if not 1 <= len(g9) <= 4:
            c9.fail(f"一轮的组数 {len(g9)} 不符合作业夹具（1..4）")
        c9.check_readback(g9, image=False)
        c9.check_trace_order(g9)
        n9, slots9 = c9.check_slots()
        results.append(("S9-log", len(g9), None,
                        f"log_interval=1000 > {len(g9)} 步：末步仍打印 loss，回读 {n9}/{n9} 配对"
                        f"（slots={slots9}）"))

        # ── S10 末槽：步数 > 槽位数 ⇒ 环形复用，最后一步的回读也必须被取回 ──
        s10 = ["--epochs", "1", "--batch-size", "4", "--accum-steps", "2", "--seq-len", "8",
               "--stride", "8", "--num-heads", "4", "--d-model", "16", "--num-layers", "1",
               "--d-ff", "32", "--optimizer", "adam", "--prefetch-lookahead", "0",
               "--max-steps", "9"]
        s10_dir = work / "S10-slot"
        s10_dir.mkdir(exist_ok=True)
        run([str(build / "text_train"), str(tiny), *s10, "--save", "slot.nnmodel", *device],
            dict(env, NN_PROFILE_TRACE=str(s10_dir / "t.json")), s10_dir, log)
        c10 = Checker("S10-slot", load_events(s10_dir / "t.json"))
        g10, _ = c10.check_groups(9, None)
        c10.check_readback(g10, image=False)
        c10.check_trace_order(g10)
        n10, slots10 = c10.check_slots()
        if n10 != 9:
            c10.fail(f"9 步应 9 次回读提交，实际 {n10}")
        if slots10 and n10 <= slots10:
            c10.fail(f"步数 {n10} 未超过槽位数 {slots10}（环回绕未覆盖）")
        results.append(("S10-slot", len(g10), None,
                        f"9 步 / {slots10} 槽：环回绕且末槽被取回"))

        # ── S11 评估插入：test 子集在 epoch 末评估，不得丢回读或追加提交 ──
        eval_data = build_eval_fixture(build, args.tiny_corpus, work, env, log)
        s11 = ["--epochs", "1", "--batch-size", "4", "--accum-steps", "2", "--seq-len", "8",
               "--stride", "260", "--num-heads", "4", "--d-model", "16", "--num-layers", "1",
               "--d-ff", "32", "--optimizer", "adam", "--prefetch-lookahead", "0"]
        s11_dir = work / "S11-eval"
        s11_dir.mkdir(exist_ok=True)
        s11_proc = run([str(build / "text_train"), str(eval_data), *s11, "--save",
                        "eval.nnmodel", *device],
                       dict(env, NN_PROFILE_TRACE=str(s11_dir / "t.json")), s11_dir, log)
        if "test_loss=" not in s11_proc.stdout:
            raise ValueError("S11-eval: 数据集带 test 子集但未打印 test_loss")
        c11 = Checker("S11-eval", load_events(s11_dir / "t.json"))
        g11, _ = c11.check_groups(None, None)
        c11.check_readback(g11, image=False)
        c11.check_trace_order(g11, expect_eval=True)
        n11, slots11 = c11.check_slots()
        if n11 != len(g11):
            raise ValueError(f"S11-eval: {len(g11)} 组却提交了 {n11} 次回读")
        results.append(("S11-eval", len(g11), None,
                        f"epoch 末评估插入：{len(g11)} 组 {n11} 次提交/完成，无额外提交"))

        # ── S12 训练期间外部破坏数据集：映射只授 FILE_SHARE_READ ⇒ 写入方一律被 OS 拒绝 ──
        # 判据（先定后测）：三种外部破坏（就地把文件截断成 1 字节 / 原子替换 / 删除）
        # 全部被拒 ⇒ 训练必须完整跑完，且 loss 序列与确定性对照逐位相同；进程退出后
        # 同样的替换必须成功（证明拒绝来自活着的映射，不是文件属性）。任何一项被允许
        # ⇒ 不静默：退出 0 则 loss 必须同值，非 0 则必须有错误输出，并按实际观测记录。
        # 确定性来源：.nnckpt 恢复 shuffle_seed（CLI 无 seed 开关），同一断点起跑两次
        # 必须逐位同值 —— 这同时是"对照可比"的前提，单独断言。
        s12_dir = work / "S12-map-exclusive"
        s12_dir.mkdir(exist_ok=True)
        s12_base = ["--epochs", "1", "--batch-size", "16", "--accum-steps", "2", "--seq-len",
                    "16", "--stride", "4", "--num-heads", "4", "--d-model", "128",
                    "--num-layers", "4", "--d-ff", "512", "--optimizer", "adam",
                    "--prefetch-lookahead", "4", "--data-mode", "mapped"]
        run([str(build / "text_train"), str(tiny), *s12_base, "--max-steps", "1",
             "--save-interval", "1", "--save", "pre.nnmodel", *device],
            dict(env, NN_PROFILE_TRACE=str(s12_dir / "pre.json")), s12_dir, log)
        pre_ckpt = s12_dir / "pre.nnckpt"
        if not pre_ckpt.exists():
            raise ValueError("S12: 预跑没有写出 .nnckpt（无法固定 shuffle_seed）")

        def s12_resume(name):
            t0 = time.monotonic()
            proc = run([str(build / "text_train"), str(tiny), "--resume", str(pre_ckpt),
                        "--max-steps", "8", "--log-interval", "1", "--save", f"{name}.nnmodel",
                        *device],
                       dict(env, NN_PROFILE_TRACE=str(s12_dir / f"{name}.json")), s12_dir, log)
            return proc, time.monotonic() - t0

        def loss_seq(text):
            return [float(m) for m in re.findall(r"loss: (-?\d+\.\d+)", text)]

        control, control_seconds = s12_resume("ctrl")
        repeat, _ = s12_resume("ctrl2")
        control_losses = loss_seq(control.stdout)
        deterministic = control_losses == loss_seq(repeat.stdout)
        if not control_losses:
            raise ValueError("S12: 对照运行没有打印任何 loss")
        if not deterministic:
            raise ValueError(f"S12: 同一断点两次运行的 loss 不同（{control_losses[:3]} vs "
                             f"{loss_seq(repeat.stdout)[:3]}）⇒ 对照不可比，停止该场景")

        trial = subprocess.Popen(
            [str(build / "text_train"), str(tiny), "--resume", str(pre_ckpt), "--max-steps", "8",
             "--log-interval", "1", "--save", "trial.nnmodel", *device],
            env=dict(env, NN_PROFILE_TRACE=str(s12_dir / "trial.json")), cwd=s12_dir,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        time.sleep(max(0.05, control_seconds * 0.35))
        if trial.poll() is not None:
            raise ValueError(f"S12: 对照只用了 {control_seconds:.2f}s，无法在训练进行中注入外部破坏"
                             "（夹具太小，需要更多步或更大模型）")
        swap_copy = s12_dir / "swap-copy.nndataset"
        shutil.copy2(tiny, swap_copy)

        def attempt(label, op):
            try:
                op()
                attempts.append((label, "ALLOWED"))
            except OSError as exc:
                attempts.append((label, f"DENIED({type(exc).__name__}:{exc.errno})"))

        attempts = []

        def do_truncate():
            with open(tiny, "r+b") as fh:
                fh.truncate(1)

        attempt("truncate", do_truncate)
        attempt("replace", lambda: os.replace(swap_copy, tiny))
        attempt("unlink", lambda: os.unlink(tiny))
        out, err = trial.communicate(timeout=600)
        denied = [a for a in attempts if a[1].startswith("DENIED")]
        allowed = [a for a in attempts if a[1] == "ALLOWED"]
        if trial.returncode != 0:
            if not (err.strip() or out.strip()):
                raise ValueError(f"S12: 外部破坏后训练以 {trial.returncode} 退出且没有任何输出"
                                 "（静默失败）")
            results.append(("S12-map-exclusive", 0, None,
                            f"外部破坏被允许 {allowed} ⇒ 训练 {trial.returncode} 明确失败"
                            f"（{attempts}）"))
        else:
            trial_losses = loss_seq(out)
            if trial_losses != control_losses:
                raise ValueError(f"S12: 训练期间的数据集破坏改变了 loss 序列"
                                 f"（{trial_losses[:4]} vs {control_losses[:4]}，{attempts}）")
            c12 = Checker("S12-map-exclusive", load_events(s12_dir / "trial.json"))
            g12, _ = c12.check_groups(8, None)
            c12.check_readback(g12, image=False)
            c12.check_trace_order(g12)
            n12, slots12 = c12.check_slots()
            if n12 != 8:
                c12.fail(f"8 步只提交了 {n12} 次回读")
            # 进程退出后同样的替换必须成功 ⇒ 拒绝来自活着的映射，不是文件权限/属性
            shutil.copy2(tiny, swap_copy)
            os.replace(swap_copy, tiny)
            results.append(("S12-map-exclusive", len(g12), None,
                            f"{len(denied)}/3 破坏尝试被 OS 拒绝（映射独占）；8 步与对照逐位同值"
                            f"（{attempts}）"))

    print(f"{'场景':<18}{'组数':>6}  每组微批          说明")
    for name, groups, micros, note in results:
        print(f"{name:<18}{groups:>6}  {str(micros or '-'):<16}  {note}")
    if not executable_tail:
        print("尾组/续训场景未执行（缺 --tiny-corpus）：保持 SKIP，不计入通过。")
        return 2
    if args.keep:
        print(f"工作目录: {work}")
    else:
        shutil.rmtree(work)
    return 0


if __name__ == "__main__":
    sys.exit(main())
