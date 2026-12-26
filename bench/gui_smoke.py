"""GUI 冒烟（真实 Tk，无窗）：逐页访问 + 关键联动 + 每个字段的 ? 注解齐全。

复现：`python bench/gui_smoke.py`
前提：`customtkinter==6.0.0` + `pillow`；需要一个显示（无头环境返回 77 = SKIP）。
窗口以 withdraw 创建，不会弹到用户桌面上。

检查项：
  [1] 9 个页面都能构建，且 `collect_args` → `_build_command` 能产出可执行命令；
  [2] 每个带注解的字段都真的挂着 "?" 徽标（注解不丢）；
  [3] 独占锁（逐层排布 ↔ CLA 分组）、精度预设 ↔ 手动四槽、断点续训锁定/解锁；
  [4] 锁定行的**程序化写回**不丢（禁用态 insert 曾静默失败）；
  [5] 架构编辑器：形状只读继承训练页，写回只含逐层排布。
"""
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    import customtkinter as ctk  # noqa: E402
except Exception as exc:            # pragma: no cover
    print(f"[SKIP] customtkinter 不可用: {exc}")
    sys.exit(77)

import gui  # noqa: E402


def main() -> int:
    ctk.set_appearance_mode("dark")
    try:
        app = gui.NeuralNetApp()
    except Exception as exc:        # pragma: no cover
        print(f"[SKIP] 无法创建窗口（无显示?）: {exc}")
        return 77
    app.withdraw()
    bad = 0

    keys = [k for _g, items in app._nav_spec() for k, _t, _s, _f in items]
    print(f"页面 {len(keys)} 个：{keys}")

    missing_badge = []
    for key in keys:
        try:
            app.show_page(key)
            app.update_idletasks()
            app.update()
            page = app._current
            if not hasattr(page, "fields"):
                print(f"  [OK ] {key:12s} -> {type(page).__name__}")
                continue
            for sec in getattr(page, "_sections", {}).values():
                sec.expand()
            app.update_idletasks()
            app.update()
            args = page.collect_args()
            argv = page.controller._build_command(**args)
            for f in page.fields():
                if f.kind in ("label", "virtual") or not f.hint:
                    continue
                w = page._fields_w.get(f.name)
                target = getattr(w, "widget", w) if w is not None else None
                badge = (getattr(target, "hint_badge", None)
                         or getattr(w, "hint_badge", None))
                if badge is None:
                    missing_badge.append(f"{key}.{f.name}")
            print(f"  [OK ] {key:12s} -> {type(page).__name__:20s} 参数 {len(args):2d} | "
                  f"{gui.quote_command(argv)[:70]}")
        except Exception as exc:
            bad += 1
            print(f"  [BAD] {key}: {exc}")
            traceback.print_exc()

    try:
        app.show_page("gpt_train")
        gpt = app._current
        gpt._set_field("arch_layout", "own:4,share,own:2")
        gpt.refresh_preview()
        assert "cla_group" in gpt._collect_locks()
        gpt._set_field("arch_layout", "")
        gpt.refresh_preview()
        assert "cla_group" not in gpt._collect_locks()

        gpt._fields_w["precision_manual"].set(True)
        assert "f16" not in gpt.collect_args() and gpt.collect_args()["precision_param"]
        gpt._fields_w["precision_manual"].set(False)

        fd, ckpt = tempfile.mkstemp(suffix=".nnckpt")
        with open(fd, "wb") as f:
            f.write(b"NNNN" + (8).to_bytes(4, "little") + bytes([0, 1]))
        gpt._set_field("resume_path", ckpt)
        gpt.refresh_preview()
        assert "epochs" in gpt._collect_locks(), "断点续训未锁配方"
        # 锁定行的程序化写回不能丢（曾是"禁用态 insert 静默失败"）
        gpt._set_field("epochs", "3")
        assert gpt._fields_w["epochs"].get() == "3", "锁定行写回丢失"
        gpt._set_field("resume_path", "")      # 退出续训模式
        gpt.refresh_preview()
        assert not gpt._collect_locks(), f"退出续训后仍有锁定：{gpt._collect_locks()}"
        Path(ckpt).unlink(missing_ok=True)
        print("  [OK ] 独占锁 / 精度互斥 / 断点续训锁定与解锁")

        app.show_page("arch")
        arch = app._current
        gpt._set_field("d_model", "256")
        arch.refresh_shape()
        assert arch._num("d_model", 0) == 256, "编辑器未跟随训练页"
        arch._apply()
        assert gpt._fields_w["d_model"].get() == "256", "编辑器回写了形状"
        print("  [OK ] 架构编辑器只读形状 + 只写逐层排布")
    except Exception as exc:
        bad += 1
        print(f"  [BAD] 联动检查: {exc}")
        traceback.print_exc()

    print("缺少 ? 注解的字段:", missing_badge or "无")
    bad += len(missing_badge)
    app.destroy()
    print(f"\n{'PASS' if bad == 0 else 'FAIL'}  可行动问题={bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
