"""Web UI（gui_web/）门禁：schema ↔ CLI ↔ 旧 GUI 三方对拍

复现：`python bench/gui_web_audit.py`
无需 GUI、无需浏览器（只读 schema + 跑一次 CLI `--help`）。

为什么需要它：
  新 UI 的参数表是**重写**的（决策域 + arch 归属），最容易出的错不是界面难看，
  而是"某个参数在迁移中悄悄没了"。所以逐项对拍：

  [1] 每个页面的**默认取值**都能生成一条合法命令行（不抛异常、可执行文件存在）；
  [2] 生成的每个 `--flag` 都真实存在于该 CLI 的 `--help`（没有拼错的旗标）；
  [3] **键集合与旧 GUI（gui.py）逐项一致** —— 迁移不丢参数、也不凭空多出参数；
  [4] 断点续训禁列 ↔ CLI `kForbiddenResumeFlags` 逐项一致；
  [5] 架构归属：训练页里 owner=arch 的字段必须正好是"模型尺寸/结构"那一组，
      且 seq_len 不得留在批次域（它和 d_model 一起决定显存，必须同域）；
  [6] 字段表自洽：`arg` 不重复、`group` 名字都在前端认识的集合里、
      `excludes` 指向真实存在的字段。
"""
from __future__ import annotations

import re
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gui_web import schema as S  # noqa: E402

# 旧 GUI 的 Tab 类（作为"参数面基准"；gui.py 用桩导入，不需要真 GUI）
LEGACY_TABS = {
    "text_train": "GptTrainTab",
    "mnist_train": "MnistTrainTab",
    "text_infer": "GptInferTab",
    "mnist_infer": "MnistInferTab",
    "tokenizer_train": "TokenizerTrainTab",
    "tokenizer_encode": "TokenizerInferTab",
    "tokenizer_decode": "TokenizerInferTab",
    "tokenizer_stats": "TokenizerInferTab",
}

# owner=arch 必须正好是这些（模型尺寸/结构，训练页与架构卡片之间的分工）
TEXT_ARCH_KEYS = {
    "num_layers", "d_model", "num_heads", "d_ff", "seq_len",
    "positional_encoding", "activation", "norm_type", "arch_layout", "cla_group",
}
MNIST_ARCH_KEYS = {
    "arch", "layer_dims", "d_model", "num_heads", "num_layers", "d_ff",
    "patch_size", "eval_samples", "cnn_channels", "cnn_kernels", "cnn_pool",
    "cnn_fc", "norm", "norm_place",
}

KNOWN_GROUPS = {"", "mlp", "tf", "cnn", "place", "sched", "cosine", "step_cosine",
                "prec_slots", "input_single", "input_dir"}


def _legacy_keys() -> dict[str, set[str]]:
    """旧 GUI 每个页面的 kwargs 键集合（桩掉 customtkinter 后导入 gui.py）"""

    class _Any:
        def __init__(self, *a, **k):
            pass

        def __getattr__(self, name):
            return _Any()

        def __call__(self, *a, **k):
            return _Any()

        def __mro_entries__(self, bases):
            return (object,)

    mod = types.ModuleType("customtkinter")
    mod.__getattr__ = lambda name: _Any()
    sys.modules.setdefault("customtkinter", mod)
    import gui  # noqa: E402

    out: dict[str, set[str]] = {}
    for page_key, cls_name in LEGACY_TABS.items():
        cls = getattr(gui, cls_name)
        out[page_key] = {f.key for f in cls.fields() if f.kind != "label" and not f.ui_only}
    return out


def cli_flags(exe: str) -> set[str]:
    text = S.cli_help_text(exe)
    return set(re.findall(r"--[a-z0-9_\-]+", text))


def check(ok: bool, label: str, bad: list[str]) -> None:
    print(f"  [{'OK ' if ok else 'BAD'}] {label}")
    if not ok:
        bad.append(label)


def main() -> int:
    bad: list[str] = []

    # ── [1][2] 默认值可执行 + 旗标真实存在 ──
    print("=== [1][2] 默认取值 → 命令行 → CLI --help ===")
    layout = "rla@32,own:0@64:4:16,share@8"
    hybrid = S.PAGES["text_train"].command({
        "num_layers": "3", "arch_layout": layout, "positional_encoding": "rope", "cla_group": "2",
    })
    check("--arch-layout" in hybrid and hybrid[hybrid.index("--arch-layout") + 1] == layout
          and "--cla-group" not in hybrid and "--model" not in hybrid and "rope" in hybrid,
          "混合注意力排布原样送入 CLI，覆盖旧 CLA 分组", bad)
    help_cache: dict[str, set[str]] = {}
    for key, spec in S.PAGES.items():
        try:
            argv = spec.command({})
        except Exception as exc:
            check(False, f"{key}: 默认取值生成命令失败（{exc}）", bad)
            continue
        flags = {a for a in argv[1:] if a.startswith("--")}
        help_cache.setdefault(spec.exe, cli_flags(spec.exe))
        unknown = sorted(flags - help_cache[spec.exe]) if help_cache[spec.exe] else []
        check(bool(help_cache[spec.exe]) and not unknown,
              f"{key:18s} {spec.exe:17s} flags={len(flags)} 未声明={unknown or '无'}"
              f"{'（--help 无有效输出）' if not help_cache[spec.exe] else ''}",
              bad)

    # ── [3] 键集合与旧 GUI 一致 ──
    print("\n=== [3] 参数面：gui_web/schema.py ↔ gui.py（迁移不丢参数）===")
    try:
        legacy = _legacy_keys()
    except Exception as exc:      # pragma: no cover
        check(False, f"导入旧 gui.py 失败：{exc}", bad)
        legacy = {}
    for key, old_keys in legacy.items():
        spec = S.PAGES[key]
        # 只比"进命令行的键"：ui_only 是纯 UI 状态（预设选择、输入方式…），不是参数
        new_keys = {f.key for f in spec.fields if f.kind != "label" and not f.ui_only}
        missing = sorted(old_keys - new_keys)
        extra = sorted(new_keys - old_keys)
        check(not missing and not extra,
              f"{key:18s} 旧 {len(old_keys):2d} / 新 {len(new_keys):2d} 项"
              f"{'' if not missing and not extra else f' 丢={missing} 多={extra}'}", bad)

    # ── [4] 断点续训禁列 ──
    print("\n=== [4] 断点续训禁列 ↔ CLI kForbiddenResumeFlags ===")
    header = (ROOT / "include/neuralnet.cpp/cli/text_train_config.hpp").read_text(
        encoding="utf-8")
    m = re.search(r"kForbiddenResumeFlags\[\]\s*=\s*\{(.*?)\};", header, re.S)
    if not m:
        check(False, "头文件里找不到 kForbiddenResumeFlags", bad)
    else:
        cli_set = set(re.findall(r'"(--[a-z0-9_\-]+)"', m.group(1)))
        override = {"t1_58": "--t1_58"}
        ours = {override.get(k, "--" + k.replace("_", "-"))
                for k in S.CKPT_RESUME_FORBIDDEN_KEYS}
        check(ours == cli_set, f"禁列 {len(ours)} 项 ↔ CLI {len(cli_set)} 项"
                               f"{'' if ours == cli_set else f' 差={ours ^ cli_set}'}", bad)

    # ── [5] 架构归属与分域约束 ──
    print("\n=== [5] 架构归属（谁接管模型尺寸）+ 分域约束 ===")
    text_arch = {f.name for f in S.PAGES["text_train"].fields if f.owner == "arch"}
    mnist_arch = {f.name for f in S.PAGES["mnist_train"].fields if f.owner == "arch"}
    check(text_arch == TEXT_ARCH_KEYS, f"文本训练 owner=arch 集合"
          f"{'' if text_arch == TEXT_ARCH_KEYS else f' 差={text_arch ^ TEXT_ARCH_KEYS}'}", bad)
    check(mnist_arch == MNIST_ARCH_KEYS, f"图像训练 owner=arch 集合"
          f"{'' if mnist_arch == MNIST_ARCH_KEYS else f' 差={mnist_arch ^ MNIST_ARCH_KEYS}'}", bad)
    seq_domain = {f.domain for f in S.PAGES["text_train"].fields if f.key == "seq_len"}
    check(seq_domain == {"arch"}, f"seq_len 与 d_model 同域（都在 arch，实际 {seq_domain}）", bad)
    d_domain = {f.domain for f in S.PAGES["text_train"].fields if f.key == "d_model"}
    check(seq_domain == d_domain, "seq_len 与 d_model 必须同域（否则改模型尺寸要上下翻）", bad)

    # ── [6] 字段表自洽 ──
    print("\n=== [6] 字段表自洽（arg 不重复 / group 合法 / excludes 指向真实字段）===")
    for key, spec in S.PAGES.items():
        names = {f.name for f in spec.fields}
        args = [f.key for f in spec.fields if f.kind not in ("label", "virtual")
                and not (f.name == "threads" and f.mode == "")]
        dup = sorted({a for a in args if args.count(a) > 1})
        bad_ex = [(f.name, x) for f in spec.fields for x in f.excludes if x not in names]
        bad_grp = sorted({f.group for f in spec.fields if f.group not in KNOWN_GROUPS})
        check(not dup and not bad_ex and not bad_grp,
              f"{key:18s} 重复 arg={dup or '无'} 悬空 excludes={bad_ex or '无'} "
              f"未知 group={bad_grp or '无'}", bad)

    print(f"\n{'PASS' if not bad else 'FAIL'}  可行动问题={len(bad)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
