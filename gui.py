"""
neuralnet.cpp GUI —— 工作台式控制台

设计（2026-12 重置版，取代早期"7 个平级标签页"的布局）：

  顶栏      设备（CPU / GPU，**唯一真源**）· 最近产物（训练完成 → 一键去推理）
  左侧导航  训练 · 推理 · 分词器 · 模型 —— 分组，组内分项
  参数区    三层：**基本**（每次都要看的）→ **高级**（偶尔改，折叠）→
            **专家**（危险 / 诊断，默认收起）
  运行面板  状态 · 关键指标 · 图表 · 日志 · **命令预览**（你到底在跑什么）

三条不变式：
  1. **一个概念一个控件** —— 设备只在上栏、精度只留预设、分词器一个页面一种操作；
     不再出现"预设会静默覆盖四槽"这类双真源。
  2. **说到做到** —— 选到 `.nnckpt` 断点时，配方项真的被禁用并给出横幅说明，
     而不是照旧可编辑、收集时悄悄丢弃。
  3. **机器可核对** —— 参数仍由声明式字段表（`Field` / `fields()`）单一描述，
     `bench/gui_cli_audit.py` 的 [1][3][5][6][7] 节直接检查这张表与 CLI 的一致性。

所有 CLI 操作经 `cli_controllers` 的 Controller 以子进程运行；GUI 不复制 CLI 语义。
"""

import customtkinter as ctk
import queue
import subprocess
import tempfile
import threading
import time
import os
import sys
import re
from pathlib import Path
from dataclasses import dataclass
from typing import Callable, Optional, Dict, Any, List, Tuple
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageDraw, ImageFont, ImageTk

from cli_controllers import (
    MnistTrainController,
    MnistInferController,
    TokenizerTrainController,
    TokenizerInferController,
    GptTrainController,
    GptInferController,
    ChatSession,
    DEFAULT_SYSTEM_PROMPT,
    RunState,
    Metric,
    EXPERIMENTAL_OPTIONS,
    child_env_for,
)
from memory_estimate import memory_lines
from train_pkg import pack, PKG_EXT

# ---------- 主题 ----------
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

APP_TITLE = "neuralnet.cpp 控制台"

# 调色板（统一取自一处，避免各页各写一个十六进制）
C_BG = "#111318"
C_PANEL = "#181b22"
C_PANEL_2 = "#1e222b"
C_LINE = "#2a2f3a"
C_TEXT = "#e6e8ec"
C_DIM = "#8b93a1"
C_ACCENT = "#3b82f6"
C_ACCENT_D = "#1d4ed8"
C_OK = "#22c55e"
C_BAD = "#ef4444"
C_WARN = "#f59e0b"

# ---------- 常量 ----------
PROJECT_DIR = Path(__file__).parent
DATASETS_DIR = PROJECT_DIR / "datasets"
PRETRAINED_DIR = PROJECT_DIR / "pretrained"
BUILD_DIR = PROJECT_DIR / "build"

# ---------- 枚举选项 ----------
ARCH_OPTIONS = ["mlp", "transformer", "cnn"]
# 优化器名单（RV-04）：**唯一真源**在 C++ —— include/neuralnet.cpp/compute_optimizer.hpp
# 的 kOptimizerTable；CLI 的 --help 文本与 --optimizer 校验都由该表生成。GUI 不再
# 单独维护这份名单：向对应 CLI 取一次 --help 并解析（按可执行名缓存），取不到
# （未构建 / 平台无该进程）时退回 _OPTIMIZER_FALLBACK —— bench/gui_cli_audit.py
# 的 [4] 节会断言退回名单与 CLI 声明逐项一致，故"改了表忘了改 GUI"不会静默通过。
_OPTIMIZER_FALLBACK = ["sgd", "sgd_momentum", "adam", "adamw", "adamwquant", "adamwint8", "muon"]
_OPTIMIZER_CACHE: Dict[str, List[str]] = {}
_OPTIMIZER_RE = re.compile(r"优化器:([a-z0-9_/]+)")


def cli_help_text(exe_name: str) -> str:
    """跑一次 CLI 的 --help 取帮助文本；未构建 / 超时 / 进程失败 → 空串。

    进程层面的失败退回空串是**有意**的（未构建时 GUI 仍要能用，优化器下拉
    退回 `_OPTIMIZER_FALLBACK`，由 bench/gui_cli_audit.py [4] 节核对退回名单）；
    但兜底范围只限进程/OS 异常 —— 编程错误（AttributeError / TypeError 等）
    必须继续抛出，不能被伪装成"没构建"。
    """
    name = exe_name + (".exe" if os.name == "nt" else "")
    # 所有候选（build/<name> 与 preset 的 build/<preset>/<name>）里取**最新**的一份：
    # 根目录那份往往是旧的，用它解析 --help 会读到过期帮助（"CLI 明明有这个选项"）
    cands = [p for p in [BUILD_DIR / name, *BUILD_DIR.glob(f"*/{name}")] if p.is_file()]
    if not cands:
        return ""
    exe = max(cands, key=lambda p: p.stat().st_mtime)
    try:
        proc = subprocess.run([str(exe), "--help"], capture_output=True,
                              text=True, errors="replace", timeout=15,
                              env=child_env_for(str(exe)))
    except (OSError, subprocess.SubprocessError):
        return ""
    return (proc.stdout or "") + (proc.stderr or "")


def parse_optimizer_options(help_text: str) -> List[str]:
    """从帮助文本抽优化器名单（与 bench/gui_cli_audit.py 的 [4] 节同口径）。

    帮助渲染器按宽度折行：先去掉所有空白再匹配 `优化器:<a/b/c>`，
    折行插入的换行/缩进因此不影响解析。
    """
    m = _OPTIMIZER_RE.search(re.sub(r"\s+", "", help_text))
    return m.group(1).split("/") if m else []


def optimizer_options(exe_name: str = "mnist_train") -> List[str]:
    """GUI 优化器下拉项：CLI 声明优先，取不到时退回 _OPTIMIZER_FALLBACK。"""
    if exe_name not in _OPTIMIZER_CACHE:
        parsed = parse_optimizer_options(cli_help_text(exe_name))
        _OPTIMIZER_CACHE[exe_name] = parsed if parsed else list(_OPTIMIZER_FALLBACK)
    return _OPTIMIZER_CACHE[exe_name]


# 后端仅 CPU / Vulkan，**本项目不支持 CUDA**（AGENTS §2）→ 不提供 CUDA 选项
DEVICE_CPU = "CPU"
DEVICE_GPU = "GPU (Vulkan)"
DEVICE_OPTIONS = [DEVICE_CPU, DEVICE_GPU]

LR_SCHEDULE_OPTIONS = ["fixed", "cosine"]
GPT_LR_SCHEDULE_OPTIONS = ["fixed", "cosine", "step_cosine"]
TOKENIZER_OPTIONS = ["bpe", "charbpe"]
POSITIONAL_ENCODING_OPTIONS = ["learned", "sinusoidal", "alibi", "rope"]
ACTIVATION_OPTIONS = ["gelu", "swiglu", "relu2"]
NORM_OPTIONS = ["auto", "layernorm", "rmsnorm", "batchnorm"]
# 归一化挂载位置（仅 CNN/ViT 需要；MLP 的挂载位置由结构固定，GUI 隐藏该行）
# auto = 按架构默认：CNN = conv, ViT = final（与 mnist_train 默认一致）
NORM_PLACE_OPTIONS = ["auto", "none", "conv", "head", "both", "final"]
GPT_NORM_OPTIONS = ["layernorm", "rmsnorm"]  # GPT 仅支持 LayerNorm/RMSNorm
# 混合精度选项（compute/stable/optimizer 三槽：只接受数值精度）
PRECISION_OPTIONS = ["f32", "f16"]
# param 槽额外接受三值权重（1.58-bit，BitLinear）：
#   t1_58 = 权重三值化 + STE（docs/internal/21-quantized-weights.md）。
#   已接线：文本侧 GPT（--model gpt：4 投影 + fc1/fc2 + 未 tie 的 LM head）、
#   图像侧 --arch mlp。未接线（选它=明确报错，非静默失效）：--model rapt 前置拒绝，
#   --arch transformer/cnn 在层能力校验处报错。
PRECISION_PARAM_OPTIONS = ["f32", "f16", "t1_58"]
# 精度预设 = CLI 的 --f16 / --t1_58 两个别名（选中即丢掉四槽位字段）；
# 「自定义」= 手动四槽（专家区开关打开时才出现，见 ParamsMixin 的精度锁定）
PRESET_CUSTOM = "自定义（手动四槽）"
PRECISION_PRESETS = ["f32 (默认)", "f16 (存储)", "t1_58 (BitLinear + f16 存储)", PRESET_CUSTOM]
# 模型架构：zipt(AttnZip) 已于 2026-10-01 移除（恢复前提见 docs/history/history.md / AGENTS §12）
# 语料取数后端（docs/internal/39 流式加载）：mapped = 只读映射直读；materialize = 整段常驻
DATA_MODE_OPTIONS = ["mapped", "materialize"]

# ================================================================
#  进程级上下文：设备
# ================================================================
class DeviceContext:
    """设备选择的**唯一真源**（顶栏写，各页 `collect_args` 读）。

    以前 6 个页面各放一行「计算引擎」，同一个开关被抄了 6 份、还要每页各改一次；
    设备是进程级事实，不是页面参数。
    """

    _name = DEVICE_CPU

    @classmethod
    def get(cls) -> str:
        return cls._name

    @classmethod
    def set(cls, name: str) -> None:
        cls._name = name if name in DEVICE_OPTIONS else DEVICE_CPU

    @classmethod
    def is_gpu(cls) -> bool:
        return cls._name == DEVICE_GPU


# ================================================================
#  声明式参数表：**UI 行与 collect_args 的唯一真源**
# ================================================================
# 每个参数在 `fields()` 里声明一次：行怎么建（kind）、默认值、发到 `collect_args`
# 的哪个键（arg）、空值发不发（emit）、属于哪个显隐分组（group）、**属于哪一层**
# （tier）、以及一句话说明（hint，悬停显示在参数区底部）。
#
# 门禁（`bench/gui_cli_audit.py` 第 [5] 节）：**无 GUI** 导入本表的 fields()，
# 用默认值/满值两趟驱动 `collect_fields` → 把 kwargs 交给对应 Controller →
# 断言生成的 `--flag` 都真实存在；表里声明了而 Controller 不认的键、或
# Controller 认而没人声明的键都会被点名。

TIER_BASIC = "basic"
TIER_ADVANCED = "advanced"
TIER_EXPERT = "expert"


@dataclass(frozen=True)
class Field:
    """一个参数行。kind：

    entry/int/float —— 文本框（int/float 会转换后发送）
    option          —— 下拉框（**总是**发送；emit="always"）
    segment         —— 分段按钮（同 option，选项少时更好点）
    check           —— 复选框（给了 literal 就按字面量总是发送，否则仅在与默认不同时发送）
    file/dir/save   —— 文本框 + 文件/目录/另存为按钮（空则不发送）
    text            —— 多行文本框（当前只用于 prompt）
    label           —— 分组标题（不产生参数）
    virtual         —— **无 UI**：仅声明"本 Tab 会从代码里发出这个 kwargs 键"，
                       供门禁把该 Tab 的参数面收全（如 gpu / t1_58 / precision_*）

    tier  —— basic / advanced / expert：决定这一行落在哪一层（见 ParamsMixin）
    hint  —— 一句话说明（悬停该行时显示在参数区底部；空 = 无说明）
    mode  —— 只在某种操作模式下出现（"" = 所有模式；见 TokenizerInferTab）
    excludes —— **独占关系**：本字段一旦有值（check = 为真），它列出的这些字段
                就失去意义 → 由 `_collect_locks` 统一禁用并给出理由。
                用于"两个控件说同一件事"（e.g. 逐层排布 vs CLA 分组、
                每轮 lr vs 学习率调度），让"到底听谁的"在界面上有明确答案。
    """
    name: str
    label: str = ""
    kind: str = "entry"
    default: Any = ""
    options: Tuple[str, ...] = ()
    arg: Optional[str] = None          # collect_args 的 kwargs 键（默认 = name）
    emit: str = "changed"              # changed | always
    literal: Optional[Tuple[Any, Any]] = None   # 复选框的 (真, 假) CLI 字面量
    filetypes: Any = None
    width: int = 220
    group: str = ""                    # 显隐分组（子类给激活规则）
    cast: Optional[Callable[[str], Any]] = None
    skip_zero: bool = False            # int 字段：值 == 0 时不发送（旧手写口径）
    ui_only: bool = False              # UI 状态：由 collect_args 后处理映射成别的键，自身不进命令
    tier: str = TIER_BASIC
    hint: str = ""
    mode: str = ""
    excludes: Tuple[str, ...] = ()

    @property
    def key(self) -> str:
        """collect_args 里的 kwargs 键"""
        return self.arg or self.name


# ── 紧凑构造器（表本身要能一眼扫完，故不写 Field(...) 全参）──────────────
def _e(name, label, default="", **kw):   return Field(name, label, "entry", default, **kw)
def _i(name, label, default="", **kw):   return Field(name, label, "int", default, cast=int, **kw)
def _fl(name, label, default="", **kw):  return Field(name, label, "float", default, cast=float, **kw)
def _o(name, label, options, default=None, **kw):
    return Field(name, label, "option", options[0] if default is None else default,
                 tuple(options), emit="always", **kw)
def _seg(name, label, options, default=None, **kw):
    return Field(name, label, "segment", options[0] if default is None else default,
                 tuple(options), emit="always", **kw)
def _b(name, label, default=False, **kw):  return Field(name, label, "check", default, **kw)
def _file(name, label, filetypes=None, **kw):
    return Field(name, label, "file", "", filetypes=filetypes, **kw)
def _dir(name, label, default="", **kw):  return Field(name, label, "dir", default, **kw)
def _save(name, label, default="", filetypes=None, **kw):
    return Field(name, label, "save", default, filetypes=filetypes, **kw)
def _sep(label, group="", **kw):          return Field("", label, "label", group=group, **kw)
def _v(key, note=""):                     return Field(key, note, "virtual")


# ── 断点续训（`.nnckpt`）的禁列（与 CLI 同一口径）──────────────────────
# 指向带训练状态段的断点时，形状 / 配方 / 计数器一律由断点决定；显式给出即报错
# （docs/internal/18 §4.2 P1-2、docs/internal/23 §2.1.1）。**唯一真源** =
# `include/neuralnet.cpp/cli/text_train_config.hpp` 的 `kForbiddenResumeFlags`
# （本集合存的是 kwargs 键；→ CLI 旗标的映射由各字段的 arg/name 决定，
#  门禁 `bench/gui_cli_audit.py` [6] 节按该映射核对两边一致）。
# 不含在本集合里的键（--save / --log-interval / --max-steps / --gpu …）续训时照发。
CKPT_RESUME_FORBIDDEN_KEYS = frozenset({
    "resume_epoch", "resume_step",
    "epochs", "lr", "batch_size", "accum_steps", "seq_len", "stride",
    "optimizer", "weight_decay", "beta1", "beta2",
    "d_model", "num_heads", "num_layers", "d_ff",
    "f16", "t1_58",
    "precision_param", "precision_compute", "precision_stable", "precision_optimizer",
    "lr_schedule", "warmup_epochs", "warmup_steps", "min_lr", "lr_per_epoch",
    "max_norm", "positional_encoding", "activation", "norm_type", "cla_group",
    "arch_layout", "model",  # legacy CLI alias remains forbidden on checkpoint resume
})


def model_file_role(path: str) -> Optional[str]:
    """读模型文件头的 role 字节（v7+）：'model' / 'checkpoint' / None。

    布局 = `magic u32 | version u32 | precision u8 | role u8`
    （见 `model_serialization.hpp` 的文件格式注释）。读不到 / 版本 < 7 /
    魔数不符 ⇒ None（按"命令行全权"处理，交给 CLI 自己判）。
    """
    try:
        with open(path, "rb") as f:
            head = f.read(10)
    except OSError:
        return None
    if len(head) < 10 or head[0:4] != b"NNNN":
        return None
    version = int.from_bytes(head[4:8], "little")
    if version < 7:
        return None
    role = head[9]
    return {0: "model", 1: "checkpoint"}.get(role)


def collect_fields(fields, value_of, active=None) -> Dict[str, Any]:
    """按声明式表收集 kwargs —— **参数语义的唯一实现**（纯函数：门禁可直接测）。

    · option / segment 总是发送；entry/int/float/file/dir/save 空值不发（与旧手写口径一致）；
    · int/float 按 cast 转换（值非法时抛 ValueError，与旧 `int(...)` 行为同）；
    · check 给了 literal 就总是按字面量发送（`--shuffle-steps true|false`），
      否则仅在与默认不同时发送（旧口径：`if var.get(): args[x] = True`）；
    · label / virtual 不产生参数；`active` 为假（如按架构隐藏）的字段不发。
    """
    out: Dict[str, Any] = {}
    for f in fields:
        if f.kind in ("label", "virtual"):
            continue
        if active is not None and not active(f):
            continue
        key = f.key
        value = value_of(f)
        if f.kind == "check":
            if f.literal is not None:
                out[key] = f.literal[0] if bool(value) else f.literal[1]
            elif f.emit == "always" or bool(value) != bool(f.default):
                out[key] = bool(value)
            continue
        text = "" if value is None else str(value)
        if text == "" and f.emit != "always":
            continue
        if f.skip_zero and f.cast is not None and f.cast(text) == 0:
            continue
        if f.emit == "always":
            out[key] = f.cast(text) if f.cast else text
        else:
            out[key] = f.cast(text) if f.cast else text
    return out


def quote_command(argv: List[str]) -> str:
    """把 argv 渲染成一行可复制的命令（含空格/中文的项加引号）"""
    out = []
    for a in argv:
        a = str(a)
        out.append(f'"{a}"' if (" " in a or "\t" in a) else a)
    return " ".join(out)


# ================================================================
#  基础控件
# ================================================================
# 参数区统一三列网格：**标签 | 控件（可伸缩） | ?（悬停注解）**
#   · 控件一律 sticky="ew"，窗口变窄时收缩而不是被裁掉；
#   · 标签列有最小宽度且允许折行（长标签不再被截成 "从断点继续 (.nnckpt / .nn"）；
#   · 每个非自明参数右侧一个 "?" 徽标，悬停弹注解（不再占用底部行）。
LABEL_COL_MIN = 108          # 标签列最小宽度
BADGE_COL_MIN = 24           # "?" 徽标列宽度（同时给滚动条留出位置）


def _prep_grid(host) -> None:
    """把一个参数容器配成三列网格（标签 / 控件 / 注解徽标）"""
    host.grid_columnconfigure(0, weight=0, minsize=LABEL_COL_MIN)
    host.grid_columnconfigure(1, weight=1)
    host.grid_columnconfigure(2, weight=0, minsize=BADGE_COL_MIN)


def _row_widgets(f, w):
    """一行里"被几何管理器管着的"全部控件：主控件 + 行标签 + "?" 徽标。

    显隐时必须一起处理 —— 只藏主控件会留下孤零零的标签或徽标。
    """
    if f.kind == "label":
        return [w]
    target = getattr(w, "widget", w)
    owned = getattr(target, "browse_frame", None) or target
    label = getattr(w, "row_label", None) or getattr(target, "row_label", None)
    badge = getattr(target, "hint_badge", None) or getattr(w, "hint_badge", None)
    out = [owned]
    if label is not None:
        out.append(label)
    if badge is not None:
        out.append(badge)
    return out


class _ToolTip:
    """轻量悬停注解：不抢焦点，出现在控件右侧，移开即消失。

    同一时刻只保留一个（模块级 `_OPEN_TIPS`），切页/销毁时统一清掉，
    避免出现"悬停后切页、气泡留在屏幕上"的残影。
    """

    _OPEN: List["_ToolTip"] = []
    _DELAY_MS = 220
    _WRAP = 320

    def __init__(self, widget, text: str):
        self.widget = widget
        self.text = text
        self._tip = None
        self._after_id = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")
        widget.bind("<Destroy>", self._hide, add="+")

    # 兼容旧调用名
    def hide(self):
        self._hide()

    def _schedule(self, event=None):
        self._cancel()
        try:
            self._after_id = self.widget.after(self._DELAY_MS, self._show)
        except Exception:
            self._after_id = None

    def _cancel(self):
        if self._after_id is not None:
            try:
                self.widget.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None

    def _show(self):
        self._after_id = None
        if self._tip is not None or not self.text:
            return
        for other in list(_ToolTip._OPEN):
            other._hide()
        tip = tk.Toplevel(self.widget)
        tip.wm_overrideredirect(True)
        tip.attributes("-topmost", True)
        ctk.CTkLabel(tip, text=self.text, justify="left", wraplength=self._WRAP,
                     fg_color="#22262e", corner_radius=6, text_color=C_TEXT,
                     font=ctk.CTkFont(size=11)).pack(padx=2, pady=2)
        # 贴着徽标右侧；超出屏幕就翻到左侧
        try:
            x = self.widget.winfo_rootx() + self.widget.winfo_width() + 10
            y = self.widget.winfo_rooty() - 4
            screen_w = self.widget.winfo_screenwidth()
            if x + self._WRAP + 24 > screen_w:
                x = max(0, self.widget.winfo_rootx() - self._WRAP - 20)
            tip.wm_geometry(f"+{int(x)}+{int(y)}")
        except Exception:
            pass
        self._tip = tip
        _ToolTip._OPEN.append(self)

    def _hide(self, event=None):
        self._cancel()
        if self._tip is not None:
            try:
                self._tip.destroy()
            except Exception:
                pass
            self._tip = None
        if self in _ToolTip._OPEN:
            _ToolTip._OPEN.remove(self)

    @classmethod
    def hide_all(cls):
        for tip in list(cls._OPEN):
            tip._hide()


def _row_label(parent, text, row, span=1):
    """标签列：最小宽度 + 折行（长标签不会被裁掉）"""
    lbl = ctk.CTkLabel(parent, text=text, anchor="w", justify="left",
                       wraplength=LABEL_COL_MIN + 28, text_color=C_TEXT)
    lbl.grid(row=row, column=0, columnspan=span, sticky="w", padx=(0, 8), pady=3)
    return lbl


def _hint_badge(parent, row, text, on_click=None):
    """控件右侧的 "?" 徽标：悬停显示注解（没有注解就不占位）"""
    if not text:
        return None
    badge = ctk.CTkLabel(parent, text="?", width=16, height=16, corner_radius=8,
                         fg_color=C_PANEL_2, text_color=C_DIM, cursor="question_arrow",
                         font=ctk.CTkFont(size=11, weight="bold"))
    badge.grid(row=row, column=2, sticky="w", padx=(4, 2), pady=3)
    _ToolTip(badge, text)
    badge.hint_text = text
    if on_click is not None:
        badge.bind("<Button-1>", on_click)
    return badge


def _attach_row_extras(widget, label, badge):
    """把同行附属件挂在主控件上（显隐/禁用时一起处理）"""
    widget.row_label = label
    widget.hint_badge = badge


def _make_entry_row(parent, label_text, row, default="", hint="", compact=False):
    """一行 标签 + 文本框（文本框随可用宽度伸缩）"""
    lbl = _row_label(parent, label_text, row)
    entry = ctk.CTkEntry(parent)
    entry.grid(row=row, column=1, sticky="ew", padx=(0, 2), pady=3)
    if default != "":
        entry.insert(0, str(default))
    _attach_row_extras(entry, lbl, _hint_badge(parent, row, hint))
    return entry


def _make_option_row(parent, label_text, row, options, default=None, hint=""):
    """一行 标签 + 下拉框"""
    lbl = _row_label(parent, label_text, row)
    var = ctk.StringVar(value=default if default is not None else options[0])
    menu = ctk.CTkOptionMenu(parent, variable=var, values=list(options),
                             dynamic_resizing=False)
    menu.grid(row=row, column=1, sticky="ew", padx=(0, 2), pady=3)
    var.widget = menu       # 显隐 / 禁用时拿到真正的控件
    _attach_row_extras(var, lbl, _hint_badge(parent, row, hint))
    return var


def _make_segment_row(parent, label_text, row, options, default=None, hint=""):
    """一行 标签 + 分段按钮（选项少时比下拉更"一看就知道有什么"）"""
    lbl = _row_label(parent, label_text, row)
    var = ctk.StringVar(value=default if default is not None else options[0])
    seg = ctk.CTkSegmentedButton(parent, variable=var, values=list(options), height=26,
                                 dynamic_resizing=False)
    seg.grid(row=row, column=1, sticky="ew", padx=(0, 2), pady=3)
    var.widget = seg
    _attach_row_extras(var, lbl, _hint_badge(parent, row, hint))
    return var


def _make_path_row(parent, label_text, row, browse, default="", hint=""):
    """一行 标签 + [文本框 | 浏览] —— 文本框吃完剩余宽度"""
    lbl = _row_label(parent, label_text, row)
    frame = ctk.CTkFrame(parent, fg_color="transparent")
    frame.grid(row=row, column=1, sticky="ew", padx=(0, 2), pady=3)
    entry = ctk.CTkEntry(frame)
    entry.pack(side="left", fill="x", expand=True, padx=(0, 4))
    if default:
        entry.insert(0, str(default))
    ctk.CTkButton(frame, text="…", width=32, fg_color=C_PANEL_2,
                  hover_color=C_LINE, command=lambda: browse(entry)).pack(side="left")
    # 主控件是 entry（取值/禁用都作用于它），浏览按钮保留（浏览本身无副作用）
    entry.browse_frame = frame
    _attach_row_extras(entry, lbl, _hint_badge(parent, row, hint))
    return entry


def _make_file_row(parent, label_text, row, filetypes=None, hint=""):
    def browse(entry):
        path = filedialog.askopenfilename(filetypes=filetypes or [("所有文件", "*.*")])
        if path:
            entry.delete(0, "end")
            entry.insert(0, path)
    return _make_path_row(parent, label_text, row, browse, hint=hint)


def _make_dir_row(parent, label_text, row, default="", hint=""):
    def browse(entry):
        path = filedialog.askdirectory()
        if path:
            entry.delete(0, "end")
            entry.insert(0, path)
    return _make_path_row(parent, label_text, row, browse, default=default, hint=hint)


def _make_save_row(parent, label_text, row, default_name="", filetypes=None, hint=""):
    def browse(entry):
        path = filedialog.asksaveasfilename(
            initialfile=default_name or entry.get().split("/")[-1],
            filetypes=filetypes or [("所有文件", "*.*")])
        if path:
            entry.delete(0, "end")
            entry.insert(0, path)
    return _make_path_row(parent, label_text, row, browse,
                          default=default_name, hint=hint)


def _make_checkbox_row(parent, label_text, row, default=False, hint=""):
    """一行 复选框（自带文字标签，横跨两列）+ 注解徽标"""
    var = ctk.BooleanVar(value=default)
    cb = ctk.CTkCheckBox(parent, text=label_text, variable=var,
                         checkbox_width=18, checkbox_height=18,
                         border_color=C_DIM, text_color=C_TEXT)
    cb.grid(row=row, column=0, columnspan=2, sticky="w", padx=(0, 2), pady=3)
    var.widget = cb
    _attach_row_extras(var, None, _hint_badge(parent, row, hint))
    return var


def _make_label(parent, text, row, font_size=12, bold=True):
    """分组标题行"""
    weight = "bold" if bold else "normal"
    lbl = ctk.CTkLabel(parent, text=text, font=ctk.CTkFont(size=font_size, weight=weight),
                       text_color=C_DIM, anchor="w", justify="left",
                       wraplength=LABEL_COL_MIN + 150)
    lbl.grid(row=row, column=0, columnspan=3, sticky="w", pady=(10, 2))
    return lbl


class _Section(ctk.CTkFrame):
    """可折叠分区：标题行（▾/▸ + 标题 + 项数）+ 内容体。

    参数区从"43 行一路滚到底"变成"基本常显 / 高级折叠 / 专家收起"，
    折叠状态是**页面级**的（各页互不影响）。
    """

    def __init__(self, master, title, count=0, collapsed=True, accent=C_DIM):
        super().__init__(master, fg_color="transparent")
        self._collapsed = collapsed
        self._title = title
        self._count = count
        self.body = ctk.CTkFrame(self, fg_color="transparent")
        # 额外内容区：字段行用 grid 铺在 body 里，非字段内容（实验性选项等）
        # 放在 footer（独立容器，避免在同一父容器里混用 grid / pack）
        self.footer = ctk.CTkFrame(self, fg_color="transparent", height=0)
        self.header = ctk.CTkButton(
            self, text=self._header_text(), anchor="w", height=28,
            fg_color="transparent", hover_color=C_PANEL_2, text_color=accent,
            font=ctk.CTkFont(size=12, weight="bold"), command=self.toggle)
        self.header.pack(fill="x", pady=(8, 0))
        if not collapsed:
            self.body.pack(fill="x", pady=(2, 0))
            self.footer.pack(fill="x")

    def _header_text(self) -> str:
        arrow = "▸" if self._collapsed else "▾"
        cnt = f" · {self._count} 项" if self._count else ""
        return f"{arrow} {self._title}{cnt}"

    def toggle(self, force: Optional[bool] = None):
        self._collapsed = (not self._collapsed) if force is None else bool(force)
        self.header.configure(text=self._header_text())
        if self._collapsed:
            self.body.pack_forget()
            self.footer.pack_forget()
        else:
            self.body.pack(fill="x", pady=(2, 0))
            self.footer.pack(fill="x")

    def expand(self):
        self.toggle(False)


class ParamsMixin:
    """把 `fields()` 声明翻译成"建控件 + 取值 + 分层 + 显隐 + 禁用"的通用实现。"""

    # 控件表 / 行表：由 `_build_fields` 填充。这里只做**类级声明**（注解不产生
    # 共享的可变默认值），同时让 `bench/gui_cli_audit.py` 的 [3] 节静态检查
    # 认得这两个属性（子类里读 self._fields_w 不会被误报"从未赋值"）。
    _fields_w: Dict[str, Any]
    _rows: List[Tuple["Field", Any]]

    @classmethod
    def fields(cls) -> Tuple[Field, ...]:
        return ()

    # ── 建行 ─────────────────────────────────────────────────────
    def _build_fields(self, host) -> None:
        """把字段表按 tier 铺进 host（基本区 + 两个折叠分区 + 锁定提示）。"""
        self._fields_w = {}
        self._rows = []
        self._tier_bodies: Dict[str, Any] = {}
        self._sections: Dict[str, _Section] = {}
        self._row_of: Dict[str, Any] = {}
        _prep_grid(host)

        basic = ctk.CTkFrame(host, fg_color="transparent")
        basic.pack(fill="x")
        _prep_grid(basic)
        self._tier_bodies[TIER_BASIC] = basic

        counts = {TIER_ADVANCED: 0, TIER_EXPERT: 0}
        for f in self.fields():
            if f.kind in ("label", "virtual"):
                continue
            if f.tier in counts:
                counts[f.tier] += 1

        adv = _Section(host, "高级设置", counts[TIER_ADVANCED], collapsed=True)
        adv.pack(fill="x")
        _prep_grid(adv.body)
        _prep_grid(adv.footer)
        self._sections[TIER_ADVANCED] = adv
        self._tier_bodies[TIER_ADVANCED] = adv.body

        exp = _Section(host, "专家 / 诊断", counts[TIER_EXPERT], collapsed=True,
                       accent=C_WARN)
        exp.pack(fill="x")
        _prep_grid(exp.body)
        _prep_grid(exp.footer)
        self._sections[TIER_EXPERT] = exp
        self._tier_bodies[TIER_EXPERT] = exp.body

        cursors = {TIER_BASIC: 0, TIER_ADVANCED: 0, TIER_EXPERT: 0}
        for f in self.fields():
            if f.kind == "virtual":
                continue
            body = self._tier_bodies.get(f.tier, basic)
            r = cursors.get(f.tier, 0)
            if f.kind == "label":
                self._rows.append((f, _make_label(body, f.label, r)))
                cursors[f.tier] = r + 1
                continue
            widget, used = self._make_field_widget(body, f, r)
            self._fields_w[f.name] = widget
            self._rows.append((f, widget))
            self._row_of[f.name] = body
            cursors[f.tier] = r + used

        # 页面自有控件（画板 / 对话面板…）的落位：参数行之后、锁定提示之前
        # height=0：空容器不占位（CTkFrame 无子控件时会保留默认 200px 高度）
        self.extras_host = ctk.CTkFrame(host, fg_color="transparent", height=0)
        self.extras_host.pack(fill="x", pady=(8, 0))
        _prep_grid(self.extras_host)

        # 独占关系的理由（"为什么这一行是灰的"）
        self._lock_label = ctk.CTkLabel(
            host, text="", anchor="w", justify="left", wraplength=400,
            text_color=C_WARN, font=ctk.CTkFont(size=11))
        self._lock_label.pack(fill="x")

    @staticmethod
    def _make_field_widget(p, f: Field, r: int) -> Tuple[Any, int]:
        """建一个字段的控件；返回 (控件, 占用的网格行数)

        每个非自明字段都会带一个 "?" 徽标（悬停注解），注解文本来自 `Field.hint`。
        """
        if f.kind == "option":
            return _make_option_row(p, f.label, r, list(f.options), f.default,
                                    hint=f.hint), 1
        if f.kind == "segment":
            return _make_segment_row(p, f.label, r, list(f.options), f.default,
                                     hint=f.hint), 1
        if f.kind == "check":
            return _make_checkbox_row(p, f.label, r, f.default, hint=f.hint), 1
        if f.kind == "file":
            return _make_file_row(p, f.label, r, filetypes=f.filetypes,
                                  hint=f.hint), 1
        if f.kind == "dir":
            return _make_dir_row(p, f.label, r, default=str(f.default),
                                 hint=f.hint), 1
        if f.kind == "save":
            return _make_save_row(p, f.label, r, default_name=str(f.default),
                                  filetypes=f.filetypes, hint=f.hint), 1
        if f.kind == "text":
            lbl = _row_label(p, f.label, r, span=2)
            box = ctk.CTkTextbox(p, height=76, wrap="word",
                                 font=ctk.CTkFont(family="Consolas", size=12))
            box.grid(row=r + 1, column=0, columnspan=3, sticky="nsew", pady=(0, 4))
            if f.default:
                box.insert("1.0", str(f.default))
            _attach_row_extras(box, lbl, _hint_badge(p, r, f.hint))
            return box, 2
        return _make_entry_row(p, f.label, r, f.default, hint=f.hint), 1

    # ── 取值 / 收集 ──────────────────────────────────────────────
    def _value_of(self, f: Field):
        w = self._fields_w[f.name]
        if f.kind == "text":
            return w.get("1.0", "end").strip()
        return w.get()

    def _field_active(self, f: Field) -> bool:
        return True

    def _field(self, name: str) -> Field:
        """按表名取 Field（取值/设值走 `_value_of` / `_set_field`）"""
        for f in self.fields():
            if f.name == name:
                return f
        raise KeyError(f"字段表里没有 {name}")

    def collect_args(self) -> Dict[str, Any]:
        return collect_fields(self.fields(), self._value_of, self._field_active)

    def _set_field(self, name: str, value):
        """按表名设置控件值（option/segment 的 var 需经 .widget.set）

        被锁定的行是 `state=disabled` 的，而 CTkEntry 在禁用态下 `delete/insert`
        不生效 —— 程序化写回（架构编辑器、训练产物接力）会**静默丢失**。
        因此写入前后临时切换 state（禁用是给用户看的，不该拦截代码）。
        """
        w = self._fields_w[name]
        target = getattr(w, "widget", w)
        was_disabled = False
        try:
            was_disabled = str(target.cget("state")) == "disabled"
        except Exception:
            was_disabled = False
        if was_disabled:
            target.configure(state="normal")
        try:
            if self._field(name).kind == "text":
                w.delete("1.0", "end")
                w.insert("1.0", str(value))
            elif hasattr(w, "widget") and hasattr(w.widget, "set"):
                w.widget.set(value)
            else:
                w.delete(0, "end")
                w.insert(0, str(value))
        finally:
            if was_disabled:
                target.configure(state="disabled")

    def _apply_groups(self):
        """按 `_field_active`（默认看 group / mode）统一显隐。

        只操作**被几何管理器管着的那一个**控件：路径行是 `entry(内层 pack)` +
        `frame(外层 grid)` 的组合，对 entry 调 grid() 会与 pack 冲突
        （"pack is already managing its content windows"）。行标签与 "?" 徽标
        跟着一起显隐，避免出现"标签还在、输入框没了"的半行。
        """
        for f, w in self._rows:
            if f.kind == "virtual":
                continue
            shown = self._field_active(f)
            for widget in _row_widgets(f, w):
                widget.grid() if shown else widget.grid_remove()

    # ── 禁用（"说到做到"）────────────────────────────────────────
    @staticmethod
    def _set_widget_state(w, enabled: bool) -> None:
        target = getattr(w, "widget", w)
        try:
            target.configure(state="normal" if enabled else "disabled")
        except Exception:
            # 个别控件（容器）没有 state；行本身不承载语义，忽略即可
            pass

    def _set_row_enabled(self, name: str, enabled: bool) -> None:
        w = self._fields_w.get(name)
        if w is not None:
            self._set_widget_state(w, enabled)

    def set_rows_enabled(self, names, enabled: bool) -> None:
        for name in names:
            self._set_row_enabled(name, enabled)

    # ── 独占关系（"两个控件说同一件事"）──────────────────────────
    def _field_filled(self, f: Field) -> bool:
        """本字段是否"有值"（决定它 excluded 的行是否还生效）"""
        w = self._fields_w.get(f.name)
        if w is None:
            return False
        if f.kind == "check":
            return bool(self._value_of(f))
        return str(self._value_of(f) or "").strip() != ""

    def explicit_locks(self) -> Dict[str, str]:
        """按声明式 `excludes` 算出"被禁用的字段 → 禁令来源"。"""
        locks: Dict[str, str] = {}
        for f in self.fields():
            if not f.excludes or not self._field_filled(f):
                continue
            for name in f.excludes:
                locks.setdefault(name, f.label or f.name)
        return locks


# ================================================================
#  实时图表（PIL 离屏渲染 + 后台增量降采样）
# ================================================================
class _SeriesState:
    """单系列的后台降采样状态（仅 worker 线程访问）"""
    __slots__ = ("raw", "recent", "hist", "compressed",
                 "min_v", "max_v", "last", "last_merge")

    def __init__(self):
        self.raw: List[float] = []           # 全量原始点（append-only）
        self.recent: List[float] = []        # 最近 _RECENT 个点（滑动窗口）
        self.hist: List[float] = []          # 从 recent 挤出、待归并的点
        self.compressed: List[float] = []    # 历史区间压缩成的 _BUCKETS 个代表点
        self.min_v: Optional[float] = None
        self.max_v: Optional[float] = None
        self.last: Optional[float] = None
        self.last_merge: float = 0.0


class ChartWidget(ctk.CTkFrame):
    """高性能实时图表——PIL 离屏渲染 + 后台线程增量降采样

    策略：
    - 最近 _RECENT 个点全精度保留（滑动窗口，O(1) 追加）
    - 更早的点压缩到 _BUCKETS 个桶（每桶取偏离最大的点，保留尖峰/谷底）
    - 历史桶攒够 _REBUCKET 个溢出点（或超 _MERGE_AGE 秒）才归并一次，
      归并 = 对历史区间做一次全量桶采样，故归并后输出与全量重采样精确一致、
      无累积漂移；输出长度恒为 _BUCKETS + _RECENT，X 轴缩放稳定。
    - 全部降采样/归并在独立 worker 线程执行，GUI 线程只做 O(320) 离屏绘制，
      高开销计算不阻塞界面。
    - 快照为不可变引用：worker 只整体替换、不就地修改，读侧线程安全。
    - **不可见页不渲染**（`set_active`）：重置版用「左侧导航 + 单页可见」，
      切走的页面不需要每 250ms 重绘一张没人看的图。
    """

    _RECENT = 200           # 最近 N 个点全精度
    _BUCKETS = 120          # 历史数据压缩到 M 个桶
    _REBUCKET = 32          # 历史桶攒够多少溢出点归并一次
    _MERGE_AGE = 0.5        # 距上次归并超过该秒数也归并（稀疏数据）
    _RENDER_MS = 250        # 渲染节流间隔

    def __init__(self, master, title="", **kw):
        super().__init__(master, fg_color=C_PANEL_2, **kw)
        self.grid_propagate(False)
        self._title = title
        self._colors = ["#3b82f6", "#ef4444", "#22c55e", "#f59e0b", "#8b5cf6",
                        "#ec4899", "#06b6d4", "#84cc16"]

        # 渲染状态（GUI 线程）
        self._dirty = False
        self._timer_id: Optional[str] = None
        self._active = True
        self._photo: Optional[ImageTk.PhotoImage] = None   # 防 GC

        # 后台降采样状态（worker 线程独占；GUI 线程只读快照）
        self._states: Dict[str, _SeriesState] = {}
        self._inbox = queue.Queue()
        self._lock = threading.Lock()
        self._snapshot: Optional[Tuple[Dict[str, List[float]],
                                       Tuple[float, float],
                                       Dict[str, float]]] = None
        self._closed = False
        self._worker = threading.Thread(
            target=self._worker_loop,
            name=f"chart-{title or id(self)}",
            daemon=True)
        self._worker.start()

        # 字体（带 fallback）
        try:
            self._font_sm = ImageFont.truetype("arial.ttf", 9)
            self._font_md = ImageFont.truetype("arial.ttf", 11)
        except OSError:
            try:
                self._font_sm = ImageFont.truetype("DejaVuSans.ttf", 9)
                self._font_md = ImageFont.truetype("DejaVuSans.ttf", 11)
            except OSError:
                self._font_sm = ImageFont.load_default()
                self._font_md = self._font_sm

        # Canvas 只做贴图容器
        self._canvas = ctk.CTkCanvas(self, bg=C_PANEL_2, highlightthickness=0)
        self._canvas.pack(fill="both", expand=True, padx=2, pady=2)
        self._canvas.bind("<Configure>", lambda e: self._on_resize(e))
        self._start_ticker()

    # ------------------------------------------------------------------
    #  后台 worker：增量降采样（recent 滑动 + 历史周期性归并）
    # ------------------------------------------------------------------
    @classmethod
    def _bucket_sample(cls, values: List[float], n_buckets: int) -> List[float]:
        """桶偏离采样：每桶取与上一保留点偏差最大的点（保尖峰/谷底）"""
        n = len(values)
        if n == 0:
            return []
        if n <= n_buckets:
            return list(values)
        bucket_sz = n / n_buckets
        out: List[float] = []
        for i in range(n_buckets):
            lo = int(i * bucket_sz)
            hi = min(int((i + 1) * bucket_sz), n)
            ref = out[-1] if out else values[lo]
            best = values[lo]
            best_d = abs(best - ref)
            for j in range(lo + 1, hi):
                d = abs(values[j] - ref)
                if d > best_d:
                    best_d = d
                    best = values[j]
            out.append(best)
        return out

    def _append(self, st: _SeriesState, value: float) -> None:
        """O(1) 追加一个点：滑动 recent 窗口，溢出点进入待归并池"""
        st.raw.append(value)
        st.last = value
        if st.min_v is None:
            st.min_v = st.max_v = value
        else:
            if value < st.min_v:
                st.min_v = value
            if value > st.max_v:
                st.max_v = value
        st.recent.append(value)
        if len(st.recent) > self._RECENT:
            st.hist.append(st.recent.pop(0))

    def _rebucket(self, st: _SeriesState) -> None:
        """历史区间全量桶采样（精确，无累积漂移；输出长度恒 _BUCKETS+_RECENT）"""
        h = len(st.raw) - self._RECENT
        st.compressed = self._bucket_sample(st.raw[:h], self._BUCKETS) if h > 0 else []
        st.hist = []
        st.last_merge = time.monotonic()

    def _maybe_merge(self, st: _SeriesState) -> None:
        if not st.hist:
            return
        if (len(st.hist) >= self._REBUCKET
                or time.monotonic() - st.last_merge >= self._MERGE_AGE):
            self._rebucket(st)

    def _publish(self) -> None:
        """把当前状态打包成不可变快照（只替换引用，不就地修改，读侧安全）"""
        series: Dict[str, List[float]] = {}
        last_vals: Dict[str, float] = {}
        lo, hi = float("inf"), float("-inf")
        for name, st in self._states.items():
            out = st.compressed + st.recent
            if out:
                series[name] = out
            if st.last is not None:
                last_vals[name] = st.last
            if st.min_v is not None:
                lo = min(lo, st.min_v)
                hi = max(hi, st.max_v)
        if lo == float("inf"):
            y_range = (0.0, 1.0)
        else:
            margin = (hi - lo) * 0.05 or 0.1
            y_range = (lo - margin, hi + margin)
        with self._lock:
            self._snapshot = (series, y_range, last_vals)

    def _handle(self, item):
        if item is None:
            self._closed = True
            return
        if isinstance(item, tuple) and item and item[0] == "__reset__":
            self._states.clear()
            with self._lock:
                self._snapshot = None
            return
        name, value = item
        st = self._states.get(name)
        if st is None:
            st = _SeriesState()
            self._states[name] = st
        self._append(st, value)

    def _worker_loop(self):
        while not self._closed:
            try:
                item = self._inbox.get(timeout=self._MERGE_AGE)
            except queue.Empty:
                # 无新数据也检查时间触发的归并（兜底）
                for st in self._states.values():
                    self._maybe_merge(st)
                continue
            self._handle(item)
            # 批量消费积压，减少发布/唤醒次数
            while True:
                try:
                    nxt = self._inbox.get_nowait()
                except queue.Empty:
                    break
                self._handle(nxt)
            for st in self._states.values():
                self._maybe_merge(st)
            self._publish()

    # ------------------------------------------------------------------
    #  渲染核心 —— PIL 离屏绘制
    # ------------------------------------------------------------------
    def _on_resize(self, event):
        self._force_redraw()

    def _force_redraw(self):
        self._dirty = False
        self._render_data()

    def _start_ticker(self):
        if self._timer_id is not None or self._closed:
            return
        self._timer_id = self.after(self._RENDER_MS, self._tick_render)

    def _stop_ticker(self):
        if self._timer_id is not None:
            try:
                self.after_cancel(self._timer_id)
            except Exception:
                pass
            self._timer_id = None

    def set_active(self, active: bool):
        """页面可见性 → 渲染节拍器开关（不可见页不重绘）"""
        active = bool(active)
        if active == self._active:
            return
        self._active = active
        if active:
            self._start_ticker()
            self._force_redraw()
        else:
            self._stop_ticker()

    def _tick_render(self):
        """主线程持续节拍器：每 _RENDER_MS 检查是否有新数据并渲染"""
        self._timer_id = None
        if self._closed or not self._active:
            return
        self._start_ticker()
        if self._dirty:
            self._dirty = False
            self._render_data()

    def _render_data(self):
        c = self._canvas
        w = max(c.winfo_width(), 100)
        h = max(c.winfo_height(), 60)
        ml, mr, mt, mb = 50, 10, 24, 22
        pw, ph = w - ml - mr, h - mt - mb

        # 取最新快照（只复制引用，O(1)）
        with self._lock:
            snap = self._snapshot
        if snap is None:
            series, y_range, last_vals = {}, (0.0, 1.0), {}
        else:
            series, y_range, last_vals = snap
        y_min, y_max = y_range
        span = y_max - y_min or 1.0

        # --- PIL 绘制 ---
        img = Image.new("RGB", (w, h), C_PANEL_2)
        draw = ImageDraw.Draw(img)

        # 标题
        if self._title:
            bbox = draw.textbbox((0, 0), self._title, font=self._font_md)
            tw = bbox[2] - bbox[0]
            draw.text(((w - tw) // 2, 4), self._title,
                      fill="#aaaaaa", font=self._font_md)

        # Y 轴网格 + 刻度
        for i in range(5):
            yv = y_min + span * i / 4
            yp = int(mt + ph - (ph * i / 4))
            draw.line([(ml, yp), (w - mr, yp)], fill="#333333", width=1)
            label = f"{yv:.3g}"
            lb = draw.textbbox((0, 0), label, font=self._font_sm)
            lw = lb[2] - lb[0]
            draw.text((ml - lw - 6, yp - 5), label,
                      fill="#777777", font=self._font_sm)

        # X 轴底部线
        draw.line([(ml, mt + ph), (w - mr, mt + ph)], fill="#333333", width=1)

        # 逐系列绘制
        series_keys = list(series.keys())
        for idx, name in enumerate(series_keys):
            vals = series[name]
            if len(vals) < 2:
                continue
            color = self._colors[idx % len(self._colors)]
            n = len(vals)
            points = []
            for i, v in enumerate(vals):
                x = int(ml + (i / max(n - 1, 1)) * pw)
                y = int(mt + ph - ((v - y_min) / span) * ph)
                points.append((x, y))
            draw.line(points, fill=color, width=2)

            # 标记尾部（最近点用圆点高亮）
            if points:
                lx, ly = points[-1]
                r = 3
                draw.ellipse((lx - r, ly - r, lx + r, ly + r), fill=color)

        # 图例（右上角）
        lx = w - mr - 4
        ly = mt + 4
        for idx, name in enumerate(series_keys):
            last = last_vals.get(name)
            if last is None:
                continue
            color = self._colors[idx % len(self._colors)]
            draw.line([(lx - 28, ly), (lx - 12, ly)], fill=color, width=2)
            label = f"{name}={last:.4g}"
            draw.text((lx - 10, ly - 5), label,
                      fill=color, font=self._font_sm, anchor="ra")
            ly += 14

        # 贴到 Canvas
        self._photo = ImageTk.PhotoImage(img)
        c.delete("all")
        c.create_image(0, 0, anchor="nw", image=self._photo)

    # ------------------------------------------------------------------
    #  公开接口
    # ------------------------------------------------------------------
    def add_point(self, series_name: str, value: float):
        """O(1) 入队（可在任意线程调用）；渲染由主线程节拍器驱动"""
        self._inbox.put((series_name, value))
        self._dirty = True

    def clear_data(self):
        """清空所有数据（GUI 立即清显示，worker 异步重置状态）"""
        self._dirty = False
        with self._lock:
            self._snapshot = None
        self._photo = None
        self._canvas.delete("all")
        self._inbox.put(("__reset__",))

    def destroy(self):
        """销毁时停掉节拍器并通知后台线程退出（不依赖 <Destroy> 事件）"""
        self._closed = True
        self._stop_ticker()
        try:
            self._inbox.put(None)
        except Exception:
            pass
        super().destroy()


# ================================================================
#  运行面板：状态 · 指标 · 图表 · 命令预览 · 日志 · 主操作
# ================================================================
class RunConsole(ctk.CTkFrame):
    """右侧运行面板（原「输出面板 + 底部控制栏」合并）。

    重置要点：
      · **命令预览**常显 —— 用户永远能看见"这次到底会执行什么"，并可一键复制；
        这是"语义模糊"的终极解药：参数区的每个改动都能立刻在命令行上对账。
      · **主操作（运行/停止）在日志旁边**，不再与「导出训练包」这类低频动作同级。
      · 指标用固定位置的小胶囊（最多 5 个），不再把十几种 metric 名散在日志里。
    """

    _LOG_MAX_LINES = 4000
    _CHIP_ORDER = ("train_loss", "test_loss", "perplexity", "train_acc",
                   "test_acc", "lr", "grad_norm", "tokens", "speed")

    def __init__(self, master, on_run, on_stop, chart_configs=None, **kw):
        super().__init__(master, fg_color=C_PANEL, corner_radius=8, **kw)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=3)
        self.grid_rowconfigure(3, weight=2)
        self._on_run_cb = on_run
        self._on_stop_cb = on_stop
        self._metric_lbls: Dict[str, Any] = {}
        self._metric_to_chart: Dict[str, ChartWidget] = {}
        self._charts: List[ChartWidget] = []

        # ── 行 0：状态 + 指标胶囊 ──
        status_bar = ctk.CTkFrame(self, fg_color="transparent")
        status_bar.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 4))
        self.dot = ctk.CTkLabel(status_bar, text="●", text_color=C_DIM,
                                font=ctk.CTkFont(size=14))
        self.dot.pack(side="left")
        self.status_lbl = ctk.CTkLabel(status_bar, text="就绪", text_color=C_DIM,
                                       font=ctk.CTkFont(size=13, weight="bold"))
        self.status_lbl.pack(side="left", padx=(4, 12))
        self.chip_host = ctk.CTkFrame(status_bar, fg_color="transparent", height=0)
        self.chip_host.pack(side="left", fill="x", expand=True)

        # ── 行 1：命令预览 ──
        cmd_bar = ctk.CTkFrame(self, fg_color=C_BG, corner_radius=6)
        cmd_bar.grid(row=1, column=0, sticky="ew", padx=10, pady=(2, 6))
        ctk.CTkLabel(cmd_bar, text="$", text_color=C_ACCENT,
                     font=ctk.CTkFont(family="Consolas", size=12, weight="bold")
                     ).pack(side="left", padx=(8, 4))
        self.cmd_entry = ctk.CTkEntry(cmd_bar, border_width=0, fg_color=C_BG,
                                      text_color=C_TEXT,
                                      font=ctk.CTkFont(family="Consolas", size=11))
        self.cmd_entry.pack(side="left", fill="x", expand=True)
        self._command = ""
        self.copy_btn = ctk.CTkButton(cmd_bar, text="复制", width=48, height=22,
                                      fg_color=C_PANEL_2, hover_color=C_LINE,
                                      font=ctk.CTkFont(size=11),
                                      command=self._copy_command)
        self.copy_btn.pack(side="right", padx=4, pady=4)
        self.cmd_entry.bind("<FocusIn>", lambda e: self.copy_btn.configure(text="复制"))
        self.set_command("")

        # ── 行 2：图表 ──
        self.chart_host = ctk.CTkFrame(self, fg_color="transparent")
        self.chart_host.grid(row=2, column=0, sticky="nsew", padx=10, pady=4)
        cfgs = chart_configs or []
        for i, cfg in enumerate(cfgs):
            ch = ChartWidget(self.chart_host, title=cfg["title"])
            ch.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 6, 0))
            self.chart_host.grid_columnconfigure(i, weight=1)
            self.chart_host.grid_rowconfigure(0, weight=1)
            self._charts.append(ch)
            for metric in cfg.get("metrics", []):
                self._metric_to_chart[metric] = ch
        if not cfgs:
            self.chart_host.grid_remove()

        # ── 行 3：日志 ──
        log_wrap = ctk.CTkFrame(self, fg_color="transparent")
        log_wrap.grid(row=3, column=0, sticky="nsew", padx=10, pady=4)
        log_head = ctk.CTkFrame(log_wrap, fg_color="transparent")
        log_head.pack(fill="x")
        ctk.CTkLabel(log_head, text="日志", text_color=C_DIM,
                     font=ctk.CTkFont(size=11)).pack(side="left")
        ctk.CTkButton(log_head, text="清空", width=48, height=20, fg_color="transparent",
                      hover_color=C_LINE, text_color=C_DIM,
                      font=ctk.CTkFont(size=11),
                      command=self.clear_output).pack(side="right")
        self.log = ctk.CTkTextbox(log_wrap, fg_color=C_BG, corner_radius=6,
                                  font=ctk.CTkFont(family="Consolas", size=11),
                                  wrap="none", state="disabled")
        self.log.pack(fill="both", expand=True, pady=(2, 0))

        # ── 行 4：主操作 ──
        actions = ctk.CTkFrame(self, fg_color="transparent")
        actions.grid(row=4, column=0, sticky="ew", padx=10, pady=(4, 10))
        self.run_btn = ctk.CTkButton(actions, text="▶ 运行  (F5)", width=150, height=32,
                                     fg_color=C_ACCENT, hover_color=C_ACCENT_D,
                                     font=ctk.CTkFont(size=13, weight="bold"),
                                     command=self._on_run_cb)
        self.run_btn.pack(side="left")
        self.stop_btn = ctk.CTkButton(actions, text="■ 停止", width=90, height=32,
                                      fg_color="#3a1d1d", hover_color="#552525",
                                      text_color="#f0a0a0", state="disabled",
                                      command=self._on_stop_cb)
        self.stop_btn.pack(side="left", padx=(8, 0))
        self.extra_host = ctk.CTkFrame(actions, fg_color="transparent", height=0)
        self.extra_host.pack(side="right")

    # ── 状态 ─────────────────────────────────────────────────────
    def set_status(self, text: str, color: str = C_DIM):
        self.status_lbl.configure(text=text, text_color=color)
        self.dot.configure(text_color=color)

    def set_running(self, running: bool):
        self.run_btn.configure(state="disabled" if running else "normal")
        self.stop_btn.configure(state="normal" if running else "disabled")

    # ── 命令预览 ─────────────────────────────────────────────────
    def set_command(self, text: str):
        self._command = text
        self.cmd_entry.configure(state="normal")
        self.cmd_entry.delete(0, "end")
        if text:
            self.cmd_entry.insert(0, text)
        self.cmd_entry.configure(state="readonly")

    def _copy_command(self):
        if not self._command:
            return
        self.clipboard_clear()
        self.clipboard_append(self._command)
        self.copy_btn.configure(text="已复制")
        self.after(1200, lambda: self.copy_btn.configure(text="复制"))

    # ── 指标胶囊 ─────────────────────────────────────────────────
    def set_metric(self, name: str, value: str):
        lbl = self._metric_lbls.get(name)
        if lbl is None:
            if len(self._metric_lbls) >= 3:
                return                      # 位置有限：多余的只在图表 / 日志里
            lbl = ctk.CTkLabel(self.chip_host, text="", text_color=C_DIM,
                               fg_color=C_PANEL_2, corner_radius=4,
                               font=ctk.CTkFont(family="Consolas", size=11))
            lbl.pack(side="left", padx=(0, 6), ipadx=6, ipady=1)
            self._metric_lbls[name] = lbl
        lbl.configure(text=f"{name} {value}")

    def clear_metrics(self):
        for lbl in self._metric_lbls.values():
            lbl.destroy()
        self._metric_lbls.clear()

    # ── 日志 ─────────────────────────────────────────────────────
    def append(self, text: str):
        self.log.configure(state="normal")
        self.log.insert("end", text if text.endswith("\n") else text + "\n")
        # 行数超限时裁掉最旧的（长训练不至于把内存吃满）
        try:
            total = int(self.log.index("end-1c").split(".")[0])
            if total > self._LOG_MAX_LINES:
                self.log.delete("1.0", f"{total - self._LOG_MAX_LINES}.0")
        except Exception:
            pass
        self.log.see("end")
        self.log.configure(state="disabled")

    def clear_output(self):
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self.clear_metrics()

    # ── 图表 ─────────────────────────────────────────────────────
    def reset_charts(self):
        for ch in self._charts:
            ch.clear_data()

    def set_active(self, active: bool):
        for ch in self._charts:
            ch.set_active(active)

    def add_extra_button(self, text: str, command, color: str = C_PANEL_2):
        """在运行按钮右侧挂一个次级动作（导出训练包等，不再是主操作同级）"""
        btn = ctk.CTkButton(self.extra_host, text=text, width=0, height=28,
                            fg_color=color, hover_color=C_LINE,
                            font=ctk.CTkFont(size=12), command=command)
        btn.pack(side="right", padx=(6, 0))
        return btn


# ================================================================
#  页面基类：左「参数」/ 右「运行」
# ================================================================
class PageBase(ParamsMixin, ctk.CTkFrame):
    """一个工作页 = 左参数（三层）+ 右运行面板。

    `ParamsMixin` 提供声明式字段表；本类只保留布局/运行/输出/独占锁这些通用逻辑。
    子类：覆写 `fields()` 声明参数，必要时覆写 `_build_params` / `_after_build` /
    `_field_active` / `collect_args` / `_collect_locks`。
    """

    TITLE = ""
    SUBTITLE = ""
    # 训练产物接力：跑成功后把 ARTIFACT_FIELD 的值交给 App（"拿去推理"）
    ARTIFACT_KIND: Optional[str] = None
    ARTIFACT_FIELD = "save"

    def __init__(self, master, controller, chart_configs=None,
                 params_width=420, on_artifact=None):
        super().__init__(master, fg_color="transparent")
        self.controller = controller
        self.on_artifact = on_artifact
        self._running = False
        self._locks: Dict[str, str] = {}

        # 左列参数（固定"控制面板"宽度，不随窗口膨胀）+ 右列运行面板（吃掉剩余宽度）
        # 窄窗口下的表现：参数控件收缩而不是被裁掉（见各 _make_*_row 的 sticky="ew"）
        self.grid_columnconfigure(0, minsize=params_width, weight=0)
        self.grid_columnconfigure(1, minsize=340, weight=1)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # ── 左：参数 ──
        left = ctk.CTkFrame(self, fg_color=C_PANEL, corner_radius=8)
        left.grid(row=0, column=0, sticky="nsew", padx=(10, 5), pady=10)
        self.left_panel = left

        head = ctk.CTkFrame(left, fg_color="transparent")
        head.pack(fill="x", padx=14, pady=(12, 0))
        ctk.CTkLabel(head, text=self.TITLE, anchor="w", text_color=C_TEXT,
                     font=ctk.CTkFont(size=15, weight="bold")).pack(anchor="w")
        if self.SUBTITLE:
            ctk.CTkLabel(head, text=self.SUBTITLE, anchor="w", justify="left",
                         wraplength=params_width - 44, text_color=C_DIM,
                         font=ctk.CTkFont(size=11)).pack(anchor="w", pady=(3, 0))

        # 横幅（错误 / 模式说明）：固定占据 head 与参数区之间的位置，
        # 无内容时高度为 0（height=0 + 无子控件 ⇒ 不占位）
        self.banner_slot = ctk.CTkFrame(left, fg_color="transparent", height=0)
        self.banner_slot.pack(fill="x")
        self.banner = ctk.CTkLabel(self.banner_slot, text="", anchor="w", justify="left",
                                   wraplength=params_width - 40, fg_color=C_PANEL_2,
                                   corner_radius=6, text_color=C_WARN,
                                   font=ctk.CTkFont(size=11))

        self.params_frame = ctk.CTkScrollableFrame(left, fg_color="transparent")
        self.params_frame.pack(fill="both", expand=True, padx=(10, 4), pady=(8, 8))

        self._build_params()

        # ── 右：运行 ──
        self.output = RunConsole(self, self._on_run, self._on_stop,
                                 chart_configs=chart_configs)
        self.output.grid(row=0, column=1, sticky="nsew", padx=(5, 10), pady=10)

        self._after_build()

    # ── 构建钩子 ─────────────────────────────────────────────────
    def _build_params(self):
        self._build_fields(self.params_frame)
        # 按 group / mode 的显隐统一在这里跑一次（子类可再追加 trace）
        self._apply_groups()

    def _after_build(self):
        pass

    def _on_state_change(self):
        """字段发生变化的额外联动（子类覆写：如断点续训的锁定、精度联动）"""
        pass

    # ── 横幅 ─────────────────────────────────────────────────────
    def set_banner(self, text: str, color: str = C_WARN):
        if text:
            self.banner.configure(text=text, text_color=color)
            self.banner.pack(fill="x", padx=12, pady=(8, 0))
        else:
            self.banner.configure(text="")
            self.banner.pack_forget()

    # ── 独占锁 ───────────────────────────────────────────────────
    def _collect_locks(self) -> Dict[str, str]:
        """被"另一个更具体的控件"决定的行 → 禁令来源（子类可追加）。"""
        return self.explicit_locks()

    def _sync_locks(self):
        locks = self._collect_locks()
        if locks == self._locks:
            return
        self._locks = locks
        for f in self.fields():
            if f.kind in ("label", "virtual") or f.name not in self._fields_w:
                continue
            self._set_row_enabled(f.name, f.name not in locks)
        self._apply_groups()
        sources = sorted(set(locks.values()))
        self._lock_label.configure(
            text=("已锁定：" + "、".join(f"「{s}」决定" for s in sources))
            if sources else "")

    # ── 命令预览 ─────────────────────────────────────────────────
    def refresh_preview(self):
        """把当前参数渲染成命令行（常显在运行面板上，可复制）。

        预览绝不允许把界面搞崩：参数填一半（空整数等）时显示提示而不是抛异常。
        """
        self._sync_locks()
        self._on_state_change()
        try:
            argv = self.controller._build_command(**self.collect_args())
            self.output.set_command(quote_command(argv))
        except Exception as exc:      # 预览路径：任何转换失败都只是"还不能跑"
            self.output.set_command(f"（参数尚未完整：{exc}）")

    # ── 运行 ─────────────────────────────────────────────────────
    def _on_run(self):
        if self._running:
            return
        try:
            args = self.collect_args()
        except (ValueError, TypeError) as exc:
            self.set_banner(f"参数不合法：{exc}", C_BAD)
            self.output.set_status("参数不合法", C_BAD)
            return
        self.set_banner("")
        self._on_state_change()
        self.output.clear_output()
        self.output.reset_charts()
        self._run_args(args)

    def _run_args(self, args: Dict[str, Any], on_done: Optional[Callable[[int], None]] = None):
        """统一的运行路径（`_on_run` 与多轮对话等功能共用）。

        `on_done(code)` 在 **worker 线程**里于子进程退出后调用 —— 需要摸 UI 的
        收尾动作必须自己 `self.after(0, …)` 回主线程（见 `GptInferTab._on_send`）。
        """
        if self._running:
            return
        self._running = True
        # 实验性选项（有面板才注入；无面板 = 控制器保持空 overrides）
        if getattr(self, "_exp_vars", None):
            self.controller.set_experimental(self._experimental_selection())
        self.output.set_running(True)
        self.output.set_status("运行中", C_OK)
        self.controller.set_output_callback(
            lambda line: self.after(0, self.output.append, line))
        self.controller.set_error_callback(
            lambda line: self.after(0, self.output.append, f"[ERR] {line}"))
        self.controller.set_metric_callback(
            lambda m: self.after(0, self._on_metric, m))
        self.controller.set_completion_callback(
            lambda code: self.after(0, self._on_complete, code))

        def worker():
            try:
                code = self.controller.run(**args)
            except Exception as exc:
                self.after(0, self.output.append, f"[异常] {exc}")
                self.after(0, self._finish)
                return
            if on_done is not None:
                try:
                    on_done(code)
                except Exception as exc:   # 收尾异常不吞：显示出来，别让对话静默停住
                    self.after(0, self.output.append, f"[收尾异常] {exc}")

        threading.Thread(target=worker, daemon=True).start()

    def _on_stop(self):
        self.controller.cancel()
        self.after(0, self.output.append, "[系统] 已请求停止")

    def _on_metric(self, m: Metric):
        dispatch = {
            "batch_loss":       lambda: ("batch_loss", f"{m.value:.4f}"),
            "train_loss":       lambda: ("train_loss", f"{m.value:.4f}"),
            "test_loss":        lambda: ("test_loss", f"{m.value:.4f}"),
            "learning_rate":    lambda: ("lr", f"{m.value:.6f}"),
            "train_accuracy":   lambda: ("train_acc", f"{m.value:.1f}%"),
            "test_accuracy":    lambda: ("test_acc", f"{m.value:.1f}%"),
            "perplexity":       lambda: ("perplexity", f"{m.value:.2f}"),
            "grad_norm":        lambda: ("grad_norm", f"{m.value:.4f}"),
            "merge_progress":   lambda: ("merge", f"{m.value:.1f}%"),
            "vocab_size":       lambda: ("vocab", str(int(m.value))),
            "generated_tokens": lambda: ("tokens", str(int(m.value))),
            "generation_speed": lambda: ("speed", f"{m.value:.1f} tok/s"),
            "prediction":       lambda: ("预测", str(int(m.value))),
            "generation_time":  lambda: ("耗时", f"{m.value:.2f}s"),
        }
        if m.name in dispatch:
            name, value = dispatch[m.name]()
            self.output.set_metric(name, value)
        # 送入对应图表
        chart = self.output._metric_to_chart.get(m.name)
        if chart is not None:
            chart.add_point(m.name, m.value)

    def _on_complete(self, code: int):
        ok = code == 0
        self.output.set_status("完成" if ok else f"失败（退出码 {code}）",
                               C_OK if ok else C_BAD)
        self.output.set_running(False)
        self._running = False
        self.output.append(f"--- 进程退出，退出码: {code} ---")
        if ok and self.ARTIFACT_KIND and self.on_artifact is not None:
            try:
                path = str(self._value_of(self._field(self.ARTIFACT_FIELD)) or "").strip()
            except KeyError:
                path = ""
            if path:
                self.on_artifact(path, self.ARTIFACT_KIND, self.TITLE)

    def _finish(self):
        self.output.set_status("异常终止", C_BAD)
        self.output.set_running(False)
        self._running = False

    # ── 可见性（不可见页不重绘图表）─────────────────────────────
    def on_show(self):
        self.output.set_active(True)
        self.refresh_preview()

    def on_hide(self):
        self.output.set_active(False)

    # ── 实验性选项（环境变量注入，独立于 fields() 体系）──────────
    def _add_experimental_panel(self, host) -> None:
        """在专家分区追加"实验性选项"区（勾选 → 子进程 env）。

        这些是**环境变量**、不是 CLI 参数，因此不参与 fields→--flag 门禁；
        它们放在"专家 / 诊断"折叠区里，不再铺在训练页参数列表末尾。
        容器内只用 grid（与字段行同一种几何管理器）。
        """
        title = ctk.CTkLabel(host, text="实验性选项（环境变量注入，非命令行参数）",
                             anchor="w", text_color=C_DIM,
                             font=ctk.CTkFont(size=11))
        title.grid(row=0, column=0, columnspan=3, sticky="w", pady=(10, 2))
        self._exp_vars: Dict[str, Any] = {}
        r = 1
        for key, opt in EXPERIMENTAL_OPTIONS.items():
            if opt["kind"] == "int":
                w = _make_entry_row(host, opt["label"], r,
                                    default=opt.get("default", "0"))
            else:
                w = _make_checkbox_row(host, opt["label"], r, False)
            self._exp_vars[key] = w
            r += 1
        ctk.CTkLabel(host, anchor="w", text_color=C_DIM,
                     font=ctk.CTkFont(size=11),
                     text="探针类 = 输出无效仅计时；原子 K 切分破坏运行间确定性。"
                     ).grid(row=r, column=0, columnspan=3, sticky="w", pady=(2, 6))

    def _experimental_selection(self) -> Dict[str, Any]:
        """面板取值 → EXPERIMENTAL_OPTIONS key → bool/int（int 越界钳位）。"""
        sel: Dict[str, Any] = {}
        for key, w in getattr(self, "_exp_vars", {}).items():
            opt = EXPERIMENTAL_OPTIONS[key]
            if opt["kind"] == "int":
                try:
                    iv = int(str(w.get()).strip() or "0")
                except (TypeError, ValueError):
                    iv = 0
                sel[key] = max(int(opt.get("min", 0)), min(int(opt.get("max", 64)), iv))
            else:
                sel[key] = bool(w.get())
        return sel

    # ── 训练包导出（次级动作，挂在运行按钮右侧）──────────────────
    def build_pack_config(self) -> Dict[str, Any]:
        """子类实现：把当前 UI 参数构造成训练包配置 dict"""
        raise NotImplementedError

    def _add_export_button(self):
        self.output.add_extra_button("导出训练包", self._on_export)

    def _on_export(self):
        """把当前训练配置 + 训练集打包成 .nnpkg，便于跨设备复现训练"""
        try:
            cfg = self.build_pack_config()
        except Exception as exc:
            messagebox.showerror("导出失败", str(exc))
            return
        if not (cfg.get("data") or {}).get("train"):
            messagebox.showwarning("导出训练包", "未设置训练数据路径，无法导出")
            return
        out = filedialog.asksaveasfilename(
            defaultextension=PKG_EXT,
            initialfile=f"{cfg.get('name', 'run')}{PKG_EXT}",
            filetypes=[("训练包", f"*{PKG_EXT}"), ("所有文件", "*.*")],
        )
        if not out:
            return
        try:
            manifest = pack(cfg, out, base_dir=PROJECT_DIR)
            n = len(manifest["package"]["data"])
            messagebox.showinfo(
                "导出成功",
                f"已生成训练包:\n{out}\n\n"
                f"数据文件: {n} 个\n压缩: {manifest['package']['compress']}\n"
                f"包大小: {Path(out).stat().st_size:,} bytes",
            )
        except Exception as exc:
            messagebox.showerror("导出失败", str(exc))


# 精度四槽（只有"手动四槽"模式才发送；否则由预设别名决定）
PRECISION_SLOTS = ("precision_param", "precision_compute",
                   "precision_stable", "precision_optimizer")


# ================================================================
#  训练：图像（MNIST）
# ================================================================
class MnistTrainTab(PageBase):
    TITLE = "训练 · 图像模型"
    SUBTITLE = "MLP / Transformer / CNN 三选一；训练完可直接去「推理 · 图像识别」试笔迹。"
    ARTIFACT_KIND = "mnist"

    def __init__(self, master, on_artifact=None):
        super().__init__(master, MnistTrainController(),
                         chart_configs=[
                             {"title": "Loss", "metrics": ["batch_loss", "train_loss", "test_loss"]},
                             {"title": "Accuracy", "metrics": ["train_accuracy", "test_accuracy"]},
                         ],
                         on_artifact=on_artifact)

    @classmethod
    def fields(cls) -> Tuple[Field, ...]:
        """MNIST 训练页字段表（UI 行与 collect_args 的唯一真源）。

        tier：basic = 每次训练都要确认的；advanced = 偶尔调（折叠）；
              expert = 手动精度四槽 / 实验性选项（默认收起）。
        group 语义（见 `_field_active`）：mlp/tf/cnn = 按网络结构显示；
              place = 仅 Transformer/CNN；sched = 仅非 fixed 调度；
              prec_slots = 仅"手动四槽"打开时。
        """
        return (
            # ── 基本 ──
            _seg("arch", "网络结构", ARCH_OPTIONS, "mlp",
                 hint="mlp = 全连接；transformer = 图像切 patch 做自注意力；"
                      "cnn = 卷积 + 池化。"),
            _dir("dataset", "数据目录", str(DATASETS_DIR / "mnist_data"),
                 hint="MNIST CSV 数据所在目录（训练/测试由 CLI 按文件名识别）。"),
            _save("save_path", "模型保存到", "pretrained/mnist_model.nnmodel", arg="save",
                  filetypes=[("模型文件", "*.nnmodel *.bin")],
                  hint="训练结束写出的推理模型（.nnmodel）；推理页默认用它。"),
            _i("epochs", "训练轮数", "10", hint="整个数据集过几遍。"),
            _i("batch_size", "批大小", "64", hint="每个 optimizer step 用多少样本。"),
            _o("optimizer", "优化器", optimizer_options("mnist_train"), "adam",
               hint="名单由 CLI 的 kOptimizerTable 生成，GUI 不另存一份。"),
            _fl("lr", "学习率", "0.001",
                hint="fixed 调度下就是恒定学习率；cosine 下是峰值。"),
            _o("precision_preset", "精度预设", PRECISION_PRESETS, PRECISION_PRESETS[0],
               ui_only=True,
               hint="整份精度配置的快捷方式；需要逐槽微调请在「专家 / 诊断」里打开手动四槽。"),

            # ── 高级 ──
            _file("resume_path", "从断点继续 (.nnckpt)", arg="resume",
                  filetypes=[("训练断点", "*.nnckpt *.bin")], tier=TIER_ADVANCED,
                  hint="给出训练断点则恢复优化器/计数器；给出 .nnmodel 则是 warm start。"),
            _fl("weight_decay", "权重衰减", "0.01", tier=TIER_ADVANCED,
                hint="L2 正则化系数。"),
            _sep("── 学习率调度 ──", tier=TIER_ADVANCED),
            _o("lr_schedule", "调度", LR_SCHEDULE_OPTIONS, "fixed", tier=TIER_ADVANCED,
               hint="fixed = 恒定；cosine = 余弦退火到 min_lr。"),
            _fl("min_lr", "最小学习率", "1e-6", group="sched", tier=TIER_ADVANCED,
                hint="cosine 退火的下界。"),
            _i("warmup_epochs", "预热轮数", "0", group="sched", tier=TIER_ADVANCED,
                hint="前若干轮线性升温到 lr。"),
            _e("lr_per_epoch", "每轮 lr（逗号分隔）", tier=TIER_ADVANCED,
               excludes=("lr", "lr_schedule", "min_lr", "warmup_epochs"),
               hint="显式给出每轮学习率时，上面的 lr / 调度 / 预热全部失效（行会变灰）。"),
            _sep("── 数据与批次 ──", tier=TIER_ADVANCED),
            _i("max_samples", "最多使用样本数 (0=全部)", "0", tier=TIER_ADVANCED,
               hint="调试用：只取前 N 个样本。"),
            _b("shuffle_steps", "每轮打乱批次", True, literal=("true", "false"),
               tier=TIER_ADVANCED, hint="关闭后每轮的 batch 顺序固定（可复现）。"),
            _sep("── 归一化 ──", tier=TIER_ADVANCED),
            _o("norm", "归一化层", NORM_OPTIONS, "auto", tier=TIER_ADVANCED,
               hint="auto = 按结构默认（MLP/ViT 用 LayerNorm，CNN 在卷积后用 BatchNorm）。"),
            _o("norm_place", "归一化位置", NORM_PLACE_OPTIONS, "auto", group="place",
               tier=TIER_ADVANCED,
               hint="只对 Transformer/CNN 有意义；auto = 按结构默认位置。"),

            # ── 高级：按结构分支 ──
            _sep("MLP 各层维度", group="mlp", tier=TIER_ADVANCED),
            _e("layer_dims", "各层维度", "784,512,256,128,64,10", group="mlp",
               tier=TIER_ADVANCED, hint="第一层必须 784（28×28），最后一层是类别数 10。"),
            _sep("Transformer 参数", group="tf", tier=TIER_ADVANCED),
            _i("d_model", "d_model", "64", group="tf", tier=TIER_ADVANCED),
            _i("num_heads", "注意力头数", "4", group="tf", tier=TIER_ADVANCED),
            _i("num_layers", "层数", "2", group="tf", tier=TIER_ADVANCED),
            _i("d_ff", "FFN 宽度", "128", group="tf", tier=TIER_ADVANCED),
            _i("patch_size", "patch 边长", "7", group="tf", tier=TIER_ADVANCED,
               hint="28×28 切成 7×7 的 patch → 16 个 token。"),
            _i("eval_samples", "评估样本数", "200", group="tf", tier=TIER_ADVANCED),
            _sep("CNN 参数", group="cnn", tier=TIER_ADVANCED),
            _e("cnn_channels", "卷积通道", "6,16", group="cnn", tier=TIER_ADVANCED),
            _e("cnn_kernels", "卷积核大小", "5,5", group="cnn", tier=TIER_ADVANCED),
            _i("cnn_pool", "池化边长", "2", group="cnn", tier=TIER_ADVANCED),
            _e("cnn_fc", "全连接层", "120,10", group="cnn", tier=TIER_ADVANCED),

            # ── 专家 ──
            _b("precision_manual", "手动指定精度四槽", False, ui_only=True,
               tier=TIER_EXPERT,
               hint="打开后由下面的四个槽位决定精度，预设下拉自动切到「自定义」。"),
            _o("precision_param", "参数精度 (param)", PRECISION_PARAM_OPTIONS, "f32",
               group="prec_slots", tier=TIER_EXPERT),
            _o("precision_compute", "计算精度 (compute)", PRECISION_OPTIONS, "f32",
               group="prec_slots", tier=TIER_EXPERT),
            _o("precision_stable", "稳定精度 (stable)", PRECISION_OPTIONS, "f32",
               group="prec_slots", tier=TIER_EXPERT),
            _o("precision_optimizer", "优化器精度 (optimizer)", PRECISION_OPTIONS, "f32",
               group="prec_slots", tier=TIER_EXPERT),
            # 无 UI：由 collect_args / DeviceContext 后处理发出（门禁用它们把参数面收全）
            _v("gpu", "设备上栏为 GPU 时才发"),
            _v("f16", "精度预设 = f16"),
            _v("t1_58", "精度预设 = t1_58"),
        )

    def _build_params(self):
        self._build_fields(self.params_frame)
        self._fields_w["arch"].trace_add("write", lambda *a: self._apply_groups())
        self._fields_w["lr_schedule"].trace_add("write", lambda *a: self._apply_groups())
        self._fields_w["precision_preset"].trace_add("write", self._on_precision_preset_change)
        self._fields_w["precision_manual"].trace_add("write", self._on_precision_manual_change)
        self._apply_groups()
        self._on_precision_preset_change()

    def _after_build(self):
        self._add_experimental_panel(self._sections[TIER_EXPERT].footer)
        self._add_export_button()

    def _field_active(self, f: Field) -> bool:
        if f.group == "mlp":
            return self._fields_w["arch"].get() == "mlp"
        if f.group == "tf":
            return self._fields_w["arch"].get() == "transformer"
        if f.group == "cnn":
            return self._fields_w["arch"].get() == "cnn"
        if f.group == "place":
            return self._fields_w["arch"].get() in ("transformer", "cnn")
        if f.group == "sched":
            return self._fields_w["lr_schedule"].get() != "fixed"
        if f.group == "prec_slots":
            return bool(self._fields_w["precision_manual"].get())
        return True

    def _on_precision_manual_change(self, *args):
        manual = bool(self._fields_w["precision_manual"].get())
        if manual:
            self._set_field("precision_preset", PRESET_CUSTOM)
        elif self._fields_w["precision_preset"].get() == PRESET_CUSTOM:
            self._set_field("precision_preset", PRECISION_PRESETS[0])
            self._on_precision_preset_change()
        self._apply_groups()

    def _on_precision_preset_change(self, *args):
        """预设 → 四个槽位（与 CLI 的 --f16 / --t1_58 逐字段对齐）。

        f16    → {param:F16, compute:F16, stable:F32, optimizer:F32}
        t1_58  → 同 f16 但 param=T1_58（"其他默认 f16"）
        自定义 → 不动槽位（由用户手动给）
        """
        preset = self._fields_w["precision_preset"].get()
        if preset == PRESET_CUSTOM:
            return
        if "t1_58" in preset:
            param, compute = "t1_58", "f16"
        elif "f16" in preset:
            param, compute = "f16", "f16"
        else:
            param, compute = "f32", "f32"
        self._set_field("precision_param", param)
        self._set_field("precision_compute", compute)
        self._set_field("precision_stable", "f32")
        self._set_field("precision_optimizer", "f32")

    def collect_args(self):
        """表驱动收集 + 两处显式后处理（表表达不了的条件语义）：

        · `precision_preset` → `--f16` / `--t1_58` 别名（**丢掉**四个槽位），
          手动四槽模式下反过来：发四个槽位、不发别名；
        · 设备（顶栏唯一真源）→ `--gpu`。
        """
        args = collect_fields(self.fields(), self._value_of, self._field_active)
        preset = args.pop("precision_preset", PRECISION_PRESETS[0])
        manual = bool(self._fields_w["precision_manual"].get())
        args.pop("precision_manual", None)
        if manual:
            args.pop("f16", None)
            args.pop("t1_58", None)
        else:
            for slot in PRECISION_SLOTS:
                args.pop(slot, None)
            if "t1_58" in preset:
                args["t1_58"] = True
            elif "f16" in preset:
                args["f16"] = True
        if DeviceContext.is_gpu():
            args["gpu"] = True
        return args

    def build_pack_config(self):
        """把当前 MNIST 训练 UI 参数打包为训练包配置"""
        args = self.collect_args()
        data = {}
        if args.get("dataset"):
            data["train"] = args.pop("dataset")
        dev = "gpu" if args.pop("gpu", False) else "cpu"
        name = Path(str(args.get("save", "mnist_model.nnmodel"))).stem or "mnist_run"
        return {"format_version": 1, "name": name, "task": "mnist",
                "device": dev, "data": data, "hyperparameters": args}


# ================================================================
#  分词器：训练词表
# ================================================================
class TokenizerTrainTab(PageBase):
    TITLE = "分词器 · 训练词表"
    SUBTITLE = "从纯文本训练 BPE / CharBPE 词表，产出 .nnvocab 供文本模型使用。"

    def __init__(self, master, on_artifact=None):
        super().__init__(master, TokenizerTrainController(), on_artifact=on_artifact)

    @classmethod
    def fields(cls) -> Tuple[Field, ...]:
        return (
            _file("text_file", "训练文本", filetypes=[("文本文件", "*.txt")],
                  hint="纯文本语料；BPE 在这里统计共现。"),
            _o("tokenizer_type", "分词器类型", TOKENIZER_OPTIONS, "bpe", arg="tokenizer",
               hint="bpe = 字节对编码；charbpe = 先按字符再按字节回退（中文友好）。"),
            _save("output_path", "词表保存到", "bpe_vocab.nnvocab", arg="output",
                  filetypes=[("词表文件", "*.nnvocab")],
                  hint="产物（.nnvocab）；文本训练/推理时指定它。"),
            _i("vocab_size", "目标词表大小", "5000", hint="合并到的词表上限。"),
            _i("min_freq", "最小词频", "2", tier=TIER_ADVANCED,
               hint="低于该频次的合并不再执行。"),
            _i("threads", "预分词线程数 (0=自动)", "0", tier=TIER_ADVANCED,
               hint="只影响预分词阶段，结果与线程数无关（保序并行）。"),
        )


# ================================================================
#  分词器：编码 / 解码 / 统计（同一份取值，三种操作）
# ================================================================
class TokenizerInferTab(PageBase):
    """分词器工具页：**一个页面一种操作**（mode 决定显示哪组输入）。

    以前这四种操作共用一个表单（编码文本 / 解码 ID / 编码文件 / 统计文件），
    填了哪个就跑哪个 —— 用户永远不确定自己会得到什么。现在左侧导航直接分成
    「编码 / 解码 / 统计」三项，每项只显示自己的输入。
    """

    MODES = {
        "encode": ("分词器 · 编码", "把文本切成 token id；也可以统计整文件每一行的 token 数。"),
        "decode": ("分词器 · 解码", "把 token id 还原成文本，检查词表是否可逆。"),
        "stats": ("分词器 · 统计", "统计文件每行的 token 数，用于挑选 seq_len。"),
    }

    def __init__(self, master, mode: str = "encode", on_artifact=None):
        self.mode = mode if mode in self.MODES else "encode"
        self.TITLE, self.SUBTITLE = self.MODES[self.mode]
        super().__init__(master, TokenizerInferController(), on_artifact=on_artifact)

    @classmethod
    def fields(cls) -> Tuple[Field, ...]:
        """**完整参数面**（三种操作都在这里声明；显示由 mode 过滤）。

        门禁 `bench/gui_cli_audit.py` [5] 节要求"表里每一行都发得出去"，
        因此即使某个 mode 用不到，字段也必须留在表里 —— 隐藏只影响 UI。
        """
        return (
            _file("vocab_path", "词表", arg="vocab",
                  filetypes=[("词表文件", "*.nnvocab")],
                  hint="要使用的 .nnvocab（编码/解码都靠它）。"),
            _e("encode_text", "要编码的文本", "", arg="encode", mode="encode",
               hint="直接输入一段文本，输出它的 token id 序列。"),
            _file("encode_file", "要编码的文件", filetypes=[("文本文件", "*.txt")],
                  mode="encode", hint="对整文件逐行编码；与上面的文本框二选一即可。"),
            _i("threads", "线程数 (0=自动)", "0", tier=TIER_ADVANCED,
               hint="编码/统计的并行度；任意线程数结果逐字节一致。"),
            _b("show_bytes_var", "同时显示字节表示", arg="show_bytes", mode="encode",
               tier=TIER_ADVANCED, hint="调试用：打印每段的原始字节。"),
            _e("decode_ids", "要解码的 ID 列表", "", arg="decode", mode="decode",
               hint="逗号分隔的整数 id，例如 128,4052,7。"),
            _file("stats_file", "统计哪个文件", arg="text_file", mode="stats",
                  filetypes=[("文本文件", "*.txt")],
                  hint="逐行统计 token 数，用来决定 seq_len 取多大。"),
            _i("top", "排行榜行数", "10", mode="stats",
               hint="列出最长的若干行。"),
        )

    def _field_active(self, f: Field) -> bool:
        return f.mode in ("", self.mode)


# ================================================================
#  推理：图像识别（含手写画板）
# ================================================================
class MnistInferTab(PageBase):
    TITLE = "推理 · 图像识别"
    SUBTITLE = "用训练好的 MNIST 模型识别手写数字：画板绘制 / 单张 CSV / 整个目录。"

    _PAINT_MS = 16          # 画布刷新节流（每个 motion 事件最多每帧刷一次）
    _CANVAS_SIZE = 240

    def __init__(self, master, on_artifact=None):
        super().__init__(master, MnistInferController(), on_artifact=on_artifact)

    @classmethod
    def fields(cls) -> Tuple[Field, ...]:
        """MNIST 推理页字段表。

        `input_method` 的三态（单个文件 / 目录 / 画板绘制）各自带自定义控件
        （见 `_build_input_blocks`），其取值与 `input` 的映射在 `collect_args`
        里显式写 —— 这类"按选项切换整块 UI"的语义表表达不了。
        """
        return (
            _file("model_path", "模型", arg="model",
                  filetypes=[("模型文件", "*.nnmodel *.bin *.onnx")],
                  hint="训练页产出的 .nnmodel；也可以选旧版 .bin。"),
            _seg("input_method", "输入方式", ["单个文件", "目录", "画板绘制"], "单个文件",
                 ui_only=True,
                 hint="画板会现场导出 784 值 CSV 交给 CLI，因此与文件输入完全等价。"),
            _i("topk", "显示前 K 个预测", "3",
               hint="按概率从高到低列出 K 个候选数字。"),
            _b("show_pixels", "打印 784 个像素（调试）", emit="always", tier=TIER_ADVANCED,
               hint="把模型看到的输入原样打出来，用于确认预处理方向（黑底白字）。"),
            _v("gpu", "设备上栏为 GPU 时才发"),
            _v("input", "由输入方式（文件/目录/画板 CSV）决定"),
        )

    # ── 参数区：字段 + 三块自定义输入控件 ────────────────────────
    def _build_params(self):
        self._build_fields(self.params_frame)
        # 兼容旧属性名（bench/gui_draw_runtime_audit.py 用 tab.input_method.set(...)）
        self.input_method = self._fields_w["input_method"]
        self._build_input_blocks()
        self.input_method.trace_add("write", self._on_input_method_change)
        self._on_input_method_change()

    def _build_input_blocks(self):
        p = self.extras_host
        size = self._CANVAS_SIZE

        # ── 单个文件输入行 ──
        self._single_file_label = _row_label(p, "CSV 图片文件", 0)
        _single_frame = ctk.CTkFrame(p, fg_color="transparent")
        _single_frame.grid(row=0, column=1, columnspan=2, sticky="ew",
                           padx=(0, 2), pady=3)
        self.single_file_path = ctk.CTkEntry(_single_frame)
        self.single_file_path.pack(side="left", fill="x", expand=True, padx=(0, 4))

        def _browse_single():
            path = filedialog.askopenfilename(
                filetypes=[("CSV 图片", "*.csv"), ("所有文件", "*.*")])
            if path:
                self.single_file_path.delete(0, "end")
                self.single_file_path.insert(0, path)

        ctk.CTkButton(_single_frame, text="…", width=34, fg_color=C_PANEL_2,
                      hover_color=C_LINE,
                      command=_browse_single).pack(side="left")
        self._single_file_row = _single_frame

        # ── 目录输入行 ──
        self._dir_label = _row_label(p, "图片目录", 1)
        _dir_frame = ctk.CTkFrame(p, fg_color="transparent")
        _dir_frame.grid(row=1, column=1, columnspan=2, sticky="ew",
                        padx=(0, 2), pady=3)
        self.dir_path = ctk.CTkEntry(_dir_frame)
        self.dir_path.pack(side="left", fill="x", expand=True, padx=(0, 4))

        def _browse_dir():
            path = filedialog.askdirectory()
            if path:
                self.dir_path.delete(0, "end")
                self.dir_path.insert(0, path)

        ctk.CTkButton(_dir_frame, text="…", width=34, fg_color=C_PANEL_2,
                      hover_color=C_LINE,
                      command=_browse_dir).pack(side="left")
        self._dir_row = _dir_frame

        # ── 画板 ──
        self.canvas_label = _make_label(p, "画板（按住鼠标写 28×28）", 2, font_size=11)
        self.canvas_frame = ctk.CTkFrame(p)
        self.canvas_frame.grid(row=3, column=0, columnspan=3, pady=4)
        self.canvas_frame.grid_propagate(False)
        self.canvas_frame.configure(width=size, height=size)
        self.canvas = ctk.CTkCanvas(self.canvas_frame, bg="#1a1a2e",
                                    highlightthickness=0, cursor="crosshair",
                                    width=size, height=size)
        self.canvas.pack(padx=2, pady=2)
        self._last_x = None
        self._last_y = None
        self._brush_size = 12

        self._canvas_btn_frame = ctk.CTkFrame(p, fg_color="transparent")
        self._canvas_btn_frame.grid(row=4, column=0, columnspan=3, sticky="w",
                                    padx=4, pady=2)
        ctk.CTkButton(self._canvas_btn_frame, text="清空", width=64, fg_color=C_PANEL_2,
                      hover_color=C_LINE,
                      command=self._clear_canvas).pack(side="left", padx=(0, 6))
        ctk.CTkButton(self._canvas_btn_frame, text="笔刷 −", width=64, fg_color=C_PANEL_2,
                      hover_color=C_LINE,
                      command=self._brush_smaller).pack(side="left", padx=(0, 6))
        ctk.CTkButton(self._canvas_btn_frame, text="笔刷 +", width=64, fg_color=C_PANEL_2,
                      hover_color=C_LINE,
                      command=self._brush_bigger).pack(side="left", padx=(0, 6))
        self._brush_label = ctk.CTkLabel(self._canvas_btn_frame,
                                        text=f"{self._brush_size}px", text_color=C_DIM,
                                        font=ctk.CTkFont(size=11))
        self._brush_label.pack(side="left", padx=4)

        # ── 预览（模型实际看到的 28×28）──
        self._preview_label = _make_label(p, "模型看到的输入", 5, font_size=11)
        self._preview_frame = ctk.CTkFrame(p)
        self._preview_frame.grid(row=6, column=0, columnspan=3, pady=4)
        self._preview_frame.grid_propagate(False)
        self._preview_frame.configure(width=size, height=size)
        self._preview_canvas = ctk.CTkCanvas(self._preview_frame, bg="#1a1a2e",
                                             highlightthickness=0,
                                             width=size, height=size)
        self._preview_canvas.pack(padx=2, pady=2)
        self._preview_img_ref = None   # 防止 GC
        self._preview_placeholder = self._preview_canvas.create_text(
            size // 2, size // 2, text="绘制或选择文件后在此显示",
            fill="#666", font=ctk.CTkFont(size=11))

        # 高分辨率像素缓冲（与画布同尺寸），绘制时使用
        from PIL import Image as _PILImage
        self._pil = _PILImage
        self._pixel_buf_hires = _PILImage.new("L", (size, size), 0)
        self._pixel_buf = _PILImage.new("L", (28, 28), 0)  # 28x28 用于推理
        # 笔迹状态（绘制节流）：每笔一个画布项 + 空帧跳过 + 光栅化延迟
        self._track = StrokeTrack()
        self._live_item = None   # 当前笔迹的画布项（每帧 coords 刷新，不新建）
        self._last_paint = 0.0   # 上次画布刷新时刻（按帧节流；数据不受节流）
        self._canvas_w = 1
        self._canvas_h = 1

        # 绑定鼠标事件
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.bind("<Button-1>", self._on_draw_start)
        self.canvas.bind("<B1-Motion>", self._on_draw_move)
        self.canvas.bind("<ButtonRelease-1>", self._on_draw_end)

    def _on_canvas_configure(self, event):
        """画布尺寸变化时重绘网格并更新缩放比例"""
        self._canvas_w = max(event.width, 1)
        self._canvas_h = max(event.height, 1)
        self._draw_grid()

    def _on_input_method_change(self, *args):
        """切换输入方式时显示/隐藏对应控件：单个文件 / 目录 / 画板"""
        method = self._fields_w["input_method"].get()
        is_canvas = method == "画板绘制"
        is_single = method == "单个文件"
        is_dir = method == "目录"
        # 单个文件
        self._single_file_label.grid() if is_single else self._single_file_label.grid_remove()
        self._single_file_row.grid() if is_single else self._single_file_row.grid_remove()
        # 目录
        self._dir_label.grid() if is_dir else self._dir_label.grid_remove()
        self._dir_row.grid() if is_dir else self._dir_row.grid_remove()
        # 画板
        self.canvas_label.grid() if is_canvas else self.canvas_label.grid_remove()
        self.canvas_frame.grid() if is_canvas else self.canvas_frame.grid_remove()
        self._canvas_btn_frame.grid() if is_canvas else self._canvas_btn_frame.grid_remove()

    def _draw_grid(self):
        """在画布上绘制 28x28 网格，并重放已保存的笔迹（按当前尺寸缩放）"""
        self.canvas.delete("all")
        self._live_item = None   # delete("all") 后旧项引用失效；当前笔迹由下面的重放画回
        w = self._canvas_w
        h = self._canvas_h
        cell_w = w / 28
        cell_h = h / 28
        for i in range(29):
            x = int(i * cell_w)
            self.canvas.create_line(x, 0, x, h, fill="#333355", width=1)
        for j in range(29):
            y = int(j * cell_h)
            self.canvas.create_line(0, y, w, y, fill="#333355", width=1)
        # 重放笔迹（按当前画布尺寸缩放，保持视觉比例）
        for s in self._track.strokes():
            sw = s.get("w") or 1
            sh = s.get("h") or 1
            sx = self._canvas_w / sw
            sy = self._canvas_h / sh
            pts = s.get("pts") or []
            flat = [c for p in pts for c in p]
            if len(pts) < 2:   # 单击：同坐标两点 = 一个点
                flat = flat + flat[:2]
            width = max(1, int(s.get("width", self._brush_size) * sx))
            self.canvas.create_line(*[v * (sx if i % 2 == 0 else sy)
                                      for i, v in enumerate(flat)],
                                     fill="white", width=width,
                                     capstyle="round", smooth=True)

    def _canvas_to_pixel(self, cx, cy):
        """将画布坐标映射到 28x28 像素缓冲坐标"""
        px = int(cx / self._canvas_w * 28)
        py = int(cy / self._canvas_h * 28)
        return max(0, min(27, px)), max(0, min(27, py))

    def _on_draw_start(self, event):
        """开始一笔：**只记录起点**，画布项在 _paint_live 里首次创建"""
        self._last_x = event.x
        self._last_y = event.y
        self._track.begin(event.x, event.y, self._brush_size,
                          self._canvas_w, self._canvas_h)
        self._live_item = None
        self._paint_live()     # 单击也要立刻可见（同坐标两点 + 圆头）

    def _on_draw_move(self, event):
        """追加一个点：空帧（坐标未变）直接跳过；画布刷新**按帧节流**

        数据侧永不节流（`extend` 每个事件都记），只节流视觉刷新：快速拖动时
        Tk 每帧可能吐出上百个 motion 事件，逐个 `create_line`/`coords` 是
        拖动卡顿的主因。刷新上限 = 每 `_PAINT_MS` 一次（结束一笔时强制补一次）。
        """
        if not self._track.extend(event.x, event.y):
            return              # 空帧：无新笔迹，不刷新
        self._last_x = event.x
        self._last_y = event.y
        now = time.monotonic()
        if now - self._last_paint >= self._PAINT_MS / 1000.0:
            self._last_paint = now
            self._paint_live()

    def _paint_live(self):
        """把当前笔迹刷到画布：复用 **同一个** 画布项（不为每个 motion 事件新建 item，
        拖动期画布项数 = 笔数）"""
        pts = self._track.live_points()
        if not pts:
            return
        flat = [c for p in pts for c in p]
        if len(pts) == 1:
            flat = flat + flat[:2]
        if self._live_item is None:
            self._live_item = self.canvas.create_line(
                *flat, fill="white", width=self._brush_size,
                capstyle="round", smooth=True)
        else:
            self.canvas.coords(self._live_item, *flat)

    def _on_draw_end(self, event):
        self._paint_live()     # 补一次视觉刷新（节流期间最后一段也要看得见）
        self._track.end()      # 进入待光栅化队列（拖动期零 PIL 调用）
        self._live_item = None
        self._last_x = None
        self._last_y = None
        self._update_preview_from_buffer()

    def _clear_canvas(self):
        self._track.clear()
        self._live_item = None
        self.canvas.delete("all")
        self._draw_grid()
        self._pixel_buf_hires = self._pil.new("L", (self._CANVAS_SIZE, self._CANVAS_SIZE), 0)
        self._pixel_buf = self._pil.new("L", (28, 28), 0)
        self._update_preview_from_buffer()

    def _brush_smaller(self):
        self._brush_size = max(4, self._brush_size - 2)
        self._brush_label.configure(text=f"{self._brush_size}px")

    def _brush_bigger(self):
        self._brush_size = min(40, self._brush_size + 2)
        self._brush_label.configure(text=f"{self._brush_size}px")

    # ── 预览绘制 ─────────────────────────────────────────────
    def _update_preview_from_buffer(self):
        """从画板像素缓冲刷新预览（黑底白字，与 MNIST 一致）"""
        self._downsample_buffer()
        pixels = [self._pixel_buf.getpixel((x, y)) / 255.0
                  for y in range(28) for x in range(28)]
        self._render_preview(pixels)

    def _update_preview_from_csv(self, path: str):
        """从 CSV 文件读取 784 个像素值并刷新预览"""
        try:
            with open(path, "r", encoding="utf-8") as f:
                line = f.readline()
            values = [float(v) for v in line.strip().split(",") if v.strip()]
        except (OSError, ValueError) as exc:
            # 预览是旁路视图：读不到/解析不了就不刷新，但要让用户看见原因
            self.output.append(f"[预览] 读取 CSV 失败（{path}）：{exc}")
            return
        if len(values) < 784:
            self.output.append(
                f"[预览] CSV 像素数不足（{len(values)} < 784），预览未更新：{path}")
            return
        self._render_preview(values[:784])

    def _render_preview(self, pixels: List[float]):
        """将 784 个 0~1 像素放大绘制到预览 canvas"""
        c = self._preview_canvas
        c.delete("all")
        if self._preview_placeholder:
            try:
                c.delete(self._preview_placeholder)
            except Exception:
                pass
            self._preview_placeholder = None
        size = self._CANVAS_SIZE
        cell = size / 28
        for i in range(28):
            for j in range(28):
                v = pixels[i * 28 + j]
                if v <= 0.01:
                    continue  # 背景（黑）不画
                shade = max(0, min(255, int(v * 255)))
                color = f"#{shade:02x}{shade:02x}{shade:02x}"
                x0, y0 = j * cell, i * cell
                x1, y1 = x0 + cell + 1, y0 + cell + 1
                c.create_rectangle(x0, y0, x1, y1, fill=color, outline=color)

    def _downsample_buffer(self):
        """从高分辨率缓冲降采样到 28×28，使用双线性插值产生灰度抗锯齿效果"""
        # 先把待光栅化的笔迹一次性画进高分辨率缓冲（拖动期零 PIL 调用；
        # 本函数是"读缓冲"的唯一入口，因此也是唯一的刷新点）
        self._rasterize_pending()
        self._pixel_buf = self._pixel_buf_hires.resize((28, 28), self._pil.BILINEAR)

    def _rasterize_pending(self):
        """把待光栅化笔迹按折线批量画进高分辨率缓冲（每批一次 draw.line）"""
        pending = self._track.drain()
        if not pending:
            return
        from PIL import ImageDraw as _Draw
        draw = _Draw.Draw(self._pixel_buf_hires)
        for pts in pending:
            flat = [c for p in pts for c in p]
            draw.line(flat, fill=255, width=self._brush_size, joint="curve")

    def _save_canvas_as_csv(self) -> str:
        """将画板内容保存为 CSV 文件（784 个 0~1 像素值），返回文件路径

        画板为黑底白字（背景=0, 笔迹=255），MNIST 训练数据同为黑底白字，无需反转。
        """
        self._downsample_buffer()
        pixels = []
        for y in range(28):
            for x in range(28):
                v = self._pixel_buf.getpixel((x, y))
                pixels.append(str(round(v / 255.0, 4)))
        csv_line = ",".join(pixels)
        tmp = tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False, newline="")
        tmp.write(csv_line + "\n")
        tmp.close()
        return tmp.name

    def collect_args(self):
        args = collect_fields(self.fields(), self._value_of, self._field_active)
        args.pop("input_method", None)   # UI 状态，不进命令
        # 输入方式的三态各自带自定义控件（画板会现场导出 CSV）——表表达不了，显式写
        method = self._fields_w["input_method"].get()
        if method == "画板绘制":
            args["input"] = self._save_canvas_as_csv()
            self._update_preview_from_buffer()
        elif method == "单个文件":
            if self.single_file_path.get():
                args["input"] = self.single_file_path.get()
                self._update_preview_from_csv(self.single_file_path.get())
        elif method == "目录":
            if self.dir_path.get():
                args["input"] = self.dir_path.get()
        if DeviceContext.is_gpu():
            args["gpu"] = True
        return args


# ================================================================
#  训练：文本（文本解码器）
# ================================================================
class GptTrainTab(PageBase):
    TITLE = "训练 · 文本模型"
    SUBTITLE = ("形状（层数 / d_model / 头数 / d_ff / seq_len）以本页为唯一真源；"
                "「模型 · 架构编辑器」只负责逐层排布（Full / RLA / CLA）并实时预估。")
    ARTIFACT_KIND = "text"

    def __init__(self, master, on_artifact=None):
        super().__init__(master, GptTrainController(),
                         chart_configs=[
                             {"title": "Loss", "metrics": ["batch_loss", "train_loss", "test_loss"]},
                             {"title": "Perplexity", "metrics": ["perplexity"]},
                         ],
                         on_artifact=on_artifact)

    @classmethod
    def fields(cls) -> Tuple[Field, ...]:
        """文本训练页字段表（参数语义的唯一真源）。

        group 语义（见 `_field_active`）：
          sched       = 非 fixed 调度（min_lr / max_norm）
          cosine      = 仅 cosine（warmup_epochs）
          step_cosine = 仅 step_cosine（warmup_steps）
          prec_slots  = 手动精度四槽
        excludes（独占关系）：`arch_layout` 一旦填了逐层排布，`cla_group` 就失效；
          `lr_per_epoch` 一旦填了每轮 lr，`lr` / 调度 / 预热全部失效。
        三个"总是发送"的整数（flush_interval / checkpoint_every / log_interval /
        save_interval）与两个复选框（activation_offload / grad_log）用 emit="always"；
        其余整数走 skip_zero（0 = 未设置）。
        """
        return (
            # ── 基本 ──
            _file("text_file", "数据集 (.nndataset)",
                  filetypes=[("数据集文件", "*.nndataset")],
                  hint="词表与 loss 掩码都随数据集走（docs/internal/19）；"
                       "没有就先在「分词器」页造词表。"),
            _save("save_path", "模型保存到", "gpt_model.nnmodel", arg="save",
                  filetypes=[("模型文件", "*.nnmodel")],
                  hint="训练结束写出的推理模型；训练中按 save_interval 写 .nnckpt 断点。"),
            _i("epochs", "训练轮数", "10", skip_zero=True,
               hint="整个数据集过几遍；0 = 不限（配合最大步数）。"),
            _i("batch_size", "理论 global batch", "32", skip_zero=True,
               hint="一次 optimizer update 覆盖的样本数；实际按 accum_steps 拆成多个 micro-batch。"),
            _i("accum_steps", "梯度累积次数", "1", skip_zero=True,
               hint="每步拆成几次前反向；显存不够时调大、batch_size 保持不变。"),
            _i("seq_len", "序列长度", "256", skip_zero=True,
               hint="每个样本的 token 数；KV cache 与显存随它线性增长。"),
            _fl("lr", "学习率", "0.001",
                hint="fixed 调度下恒定；cosine 下是峰值。"),
            _o("optimizer", "优化器", optimizer_options("text_train"), "adam",
               hint="adamwquant / adamwint8 可显著降低优化器状态占用。"),
            _o("precision_preset", "精度预设", PRECISION_PRESETS, PRECISION_PRESETS[0],
               ui_only=True,
               hint="整份精度配置的快捷方式；逐槽微调在「专家 / 诊断」里打开手动四槽。"),

            # ── 高级：续训 ──
            _file("resume_path", "从断点继续 (.nnckpt / .nnmodel)", arg="resume",
                  filetypes=[("训练断点", "*.nnckpt *.nnmodel *.bin *.nnpkg")],
                  tier=TIER_ADVANCED,
                  hint=".nnckpt = 断点续训（形状/配方/计数器由断点决定）；"
                       ".nnmodel = warm start（本页配方全权）。"),
            _i("resume_epoch", "续训起始 epoch", "0", skip_zero=True, tier=TIER_ADVANCED,
               hint="仅对旧式 .bin 断点有意义；.nnckpt 由状态段自带。"),
            _i("resume_step", "续训起始 step", "0", skip_zero=True, tier=TIER_ADVANCED,
               hint="同上。"),
            # ── 高级：优化 ──
            _sep("优化", tier=TIER_ADVANCED),
            _fl("weight_decay", "权重衰减", "0.01", tier=TIER_ADVANCED),
            _fl("beta1", "Adam β1", "", tier=TIER_ADVANCED,
                hint="留空 = 用库默认 0.9。"),
            _fl("beta2", "Adam β2", "", tier=TIER_ADVANCED,
                hint="留空 = 用库默认 0.999。"),
            _sep("学习率调度", tier=TIER_ADVANCED),
            _o("lr_schedule", "调度", GPT_LR_SCHEDULE_OPTIONS, "fixed", tier=TIER_ADVANCED,
               hint="fixed 恒定；cosine 余弦退火；step_cosine 分段余弦（需给预热步数）。"),
            _fl("min_lr", "最小学习率", "1e-6", group="sched", tier=TIER_ADVANCED),
            _i("warmup_epochs", "预热轮数", "0", group="cosine", skip_zero=True,
               tier=TIER_ADVANCED),
            _i("warmup_steps", "预热步数", "0", group="step_cosine", skip_zero=True,
               tier=TIER_ADVANCED),
            _fl("max_norm", "梯度裁剪 (0=不裁剪)", "0", group="sched", tier=TIER_ADVANCED,
                hint="按全局梯度范数裁剪；1.0 是常见起点。"),
            _e("lr_per_epoch", "每轮 lr（逗号分隔）", tier=TIER_ADVANCED,
               excludes=("lr", "lr_schedule", "min_lr", "warmup_epochs", "warmup_steps"),
               hint="显式给出每轮学习率时，lr / 调度 / 预热全部失效（那些行会变灰）。"),
            _sep("限步与数据", tier=TIER_ADVANCED),
            _i("max_steps", "最大训练步数 (0=不限)", "0", skip_zero=True,
               tier=TIER_ADVANCED, hint="调试用：跑固定步数就停。"),
            _i("stride", "滑动窗口步长 (0=seq_len)", "0", skip_zero=True,
               tier=TIER_ADVANCED,
               hint="小于 seq_len 会产生重叠窗口，样本数变多。"),
            _o("data_mode", "语料取数后端", DATA_MODE_OPTIONS, "mapped",
               tier=TIER_ADVANCED,
               hint="mapped = 只读映射直读（打开 O(1)、不整段物化、常驻交给页缓存）；"
                    "materialize = 整段读进堆（映射不可用的环境：网络盘 / 加密或压缩卷）。"),
            _i("prefetch_lookahead", "预取步数 (0=关)", "4", tier=TIER_ADVANCED,
               hint="后台提前装配未来 N 步的 micro-batch；0 = 每步同步装配（排障 / 逐位对照）。"),
            # ── 高级：结构与架构 ──
            _sep("模型结构（唯一真源：本页）", tier=TIER_ADVANCED),
            _i("d_model", "d_model", "128", skip_zero=True, tier=TIER_ADVANCED,
               hint="隐层宽度；架构编辑器与实时预估都跟随这里的值。"),
            _i("num_heads", "注意力头数", "4", skip_zero=True, tier=TIER_ADVANCED),
            _i("num_layers", "层数", "4", skip_zero=True, tier=TIER_ADVANCED),
            _i("d_ff", "FFN 宽度", "512", skip_zero=True, tier=TIER_ADVANCED),
            _o("positional_encoding", "位置编码", POSITIONAL_ENCODING_OPTIONS, "learned",
               tier=TIER_ADVANCED),
            _o("activation", "FFN 激活", ACTIVATION_OPTIONS, "gelu", tier=TIER_ADVANCED),
            _o("norm_type", "归一化层", GPT_NORM_OPTIONS, "layernorm", arg="norm",
               tier=TIER_ADVANCED),
            _e("arch_layout", "逐层排布（由架构编辑器写回）", tier=TIER_ADVANCED,
               excludes=("cla_group",),
               hint="形如 rla,own:4,share；每层可加 @window 或 @window:prefix:stride 指定滑窗"
                    "（RLA 需 rope）。非空时取代下面的 CLA 分组；"
                    "用「模型 · 架构编辑器」拖拽生成。"),
            _i("cla_group", "CLA 分组 (1=关)", "1", emit="always", tier=TIER_ADVANCED,
               hint="每 N 块共用一组 K/V；与逐层排布是同一件事的两种表达 —— "
                    "填了逐层排布后本项失效。"),
            # ── 高级：显存与日志 ──
            _sep("显存保护", tier=TIER_ADVANCED),
            _i("flush_interval", "flush 间隔", "1", emit="always", tier=TIER_ADVANCED,
               hint="每几个 step 排空一次 GPU 命令录制窗口。"),
            _i("checkpoint_every", "梯度检查点间隔 (0=关)", "0", emit="always",
               tier=TIER_ADVANCED,
               hint="每 N 层重算激活以省显存，代价是变慢；与 CLA 互斥。"),
            _b("activation_offload_var", "activation offload", arg="activation_offload",
               emit="always", tier=TIER_ADVANCED,
               hint="把激活搬到 host 内存，省显存、增加 PCIe 往返。"),
            _sep("日志与保存", tier=TIER_ADVANCED),
            _i("log_interval", "日志间隔 (steps)", "50", emit="always",
               tier=TIER_ADVANCED),
            _i("save_interval", "保存间隔 (steps)", "100", emit="always",
               tier=TIER_ADVANCED, hint="每 N 步写一个 .nnckpt 断点。"),
            _b("grad_log_var", "梯度日志", arg="grad_log", emit="always",
               tier=TIER_ADVANCED, hint="逐步打印梯度范数（排 NaN 用）。"),

            # ── 专家 ──
            _b("precision_manual", "手动指定精度四槽", False, ui_only=True,
               tier=TIER_EXPERT,
               hint="打开后由下面四槽决定精度，预设下拉自动切到「自定义」。"),
            _o("precision_param", "参数精度 (param)", PRECISION_PARAM_OPTIONS, "f32",
               group="prec_slots", tier=TIER_EXPERT),
            _o("precision_compute", "计算精度 (compute)", PRECISION_OPTIONS, "f32",
               group="prec_slots", tier=TIER_EXPERT),
            _o("precision_stable", "稳定精度 (stable)", PRECISION_OPTIONS, "f32",
               group="prec_slots", tier=TIER_EXPERT),
            _o("precision_optimizer", "优化器精度 (optimizer)", PRECISION_OPTIONS, "f32",
               group="prec_slots", tier=TIER_EXPERT),
            # 无 UI：由 collect_args / DeviceContext 后处理发出（门禁用它们把参数面收全）
            _v("gpu", "设备上栏为 GPU 时才发"),
            _v("f16", "精度预设 = f16"),
            _v("t1_58", "精度预设 = t1_58"),
        )

    def _build_params(self):
        self._build_fields(self.params_frame)
        self._resume_lock = None
        self._fields_w["lr_schedule"].trace_add("write", lambda *a: self._apply_groups())
        self._fields_w["precision_preset"].trace_add("write", self._on_precision_preset_change)
        self._fields_w["precision_manual"].trace_add("write", self._on_precision_manual_change)
        self._apply_groups()
        self._on_precision_preset_change()

    def _after_build(self):
        self._add_experimental_panel(self._sections[TIER_EXPERT].footer)
        self._add_export_button()

    # ── 显隐 ─────────────────────────────────────────────────────
    def _field_active(self, f: Field) -> bool:
        sched = self._fields_w["lr_schedule"].get()
        if f.group == "sched":
            return sched != "fixed"
        if f.group == "cosine":
            return sched == "cosine"
        if f.group == "step_cosine":
            return sched == "step_cosine"
        if f.group == "prec_slots":
            return bool(self._fields_w["precision_manual"].get())
        return True

    # ── 独占锁：显式 excludes + 断点续训 ─────────────────────────
    def _collect_locks(self) -> Dict[str, str]:
        locks = dict(self.explicit_locks())
        if self._ckpt_resume_active():
            for f in self.fields():
                if f.kind in ("label", "virtual"):
                    continue
                if f.key in CKPT_RESUME_FORBIDDEN_KEYS:
                    locks.setdefault(f.name, "断点续训（.nnckpt）")
        return locks

    def _on_state_change(self):
        """恢复路径指向 .nnckpt 时：整块配方**真的**置灰 + 横幅说明。

        旧实现是"控件照旧可编辑、收集时静默丢弃"—— 界面在说谎。现在改配方只能
        从 .nnmodel 开新一轮（warm start），语义与 CLI 的 kForbiddenResumeFlags 一致。
        """
        active = self._ckpt_resume_active()
        if active == self._resume_lock:
            return
        self._resume_lock = active
        if active:
            self.set_banner(
                "断点续训模式：形状 / 配方 / 计数器由断点状态段决定 —— "
                "已置灰的项不会被发送。要改配方请从 .nnmodel 开新一轮（warm start）。")
        else:
            self.set_banner("")
        self._sync_locks()

    # ── 精度 ─────────────────────────────────────────────────────
    def _on_precision_manual_change(self, *args):
        manual = bool(self._fields_w["precision_manual"].get())
        if manual:
            self._set_field("precision_preset", PRESET_CUSTOM)
        elif self._fields_w["precision_preset"].get() == PRESET_CUSTOM:
            self._set_field("precision_preset", PRECISION_PRESETS[0])
            self._on_precision_preset_change()
        self._apply_groups()

    def _on_precision_preset_change(self, *args):
        """预设 → 四个槽位（与 CLI 的 --f16 / --t1_58 逐字段对齐）。

        text_train 的 `--f16` = profile_f16() = {param:F16, compute:F16, stable:F32,
        optimizer:F32}（**不是** mnist_train 的 master-weights 配方）；`--t1_58` 就是
        --f16 再把 param 换成三值。语义见 precision.hpp。
        """
        preset = self._fields_w["precision_preset"].get()
        if preset == PRESET_CUSTOM:
            return
        if "t1_58" in preset:
            param, compute = "t1_58", "f16"
        elif "f16" in preset:
            param, compute = "f16", "f16"
        else:
            param, compute = "f32", "f32"
        self._set_field("precision_param", param)
        self._set_field("precision_compute", compute)
        self._set_field("precision_stable", "f32")
        self._set_field("precision_optimizer", "f32")

    def collect_args(self):
        """表驱动收集 + 四处后处理：精度预设/四槽、设备、断点续训禁列。"""
        args = collect_fields(self.fields(), self._value_of, self._field_active)
        preset = args.pop("precision_preset", PRECISION_PRESETS[0])
        manual = bool(self._fields_w["precision_manual"].get())
        args.pop("precision_manual", None)
        if manual:
            args.pop("f16", None)
            args.pop("t1_58", None)
        else:
            for slot in PRECISION_SLOTS:
                args.pop(slot, None)
            if "t1_58" in preset:
                args["t1_58"] = True
            elif "f16" in preset:
                args["f16"] = True
        if DeviceContext.is_gpu():
            args["gpu"] = True
        # 断点续训（.nnckpt）：形状/配方/计数器由状态段决定 ⇒ 一律不发这些参数
        # （CLI 侧对显式输入直接报错，见 CKPT_RESUME_FORBIDDEN_KEYS 的注释）。
        if self._ckpt_resume_active():
            for key in CKPT_RESUME_FORBIDDEN_KEYS:
                args.pop(key, None)
        return args

    def _ckpt_resume_active(self) -> bool:
        """恢复路径指向 `.nnckpt`（Checkpoint 角色）⇒ 进入断点续训模式。"""
        path = self._value_of(next(f for f in self.fields() if f.key == "resume"))
        if not path:
            return False
        return model_file_role(str(path)) == "checkpoint"

    # ── 架构编辑器写回 ───────────────────────────────────────────
    def apply_arch(self, payload: Dict[str, str]) -> None:
        """「架构编辑器」写回：**只**接收逐层排布（形状唯一真源在本页）。

        旧实现会把 num_layers / d_model / position encoding 等一并写回，
        与用户在本页的修改互相覆盖 —— 现在是单向且不重叠的：
        形状只听本页，逐层排布只听编辑器。
        """
        for key, value in payload.items():
            w = self._fields_w.get(key)
            if w is None:
                continue      # 编辑器不该写形状；多余键直接忽略
            if hasattr(w, "widget") and hasattr(w.widget, "set"):
                w.widget.set(value)
            else:
                w.delete(0, "end")
                w.insert(0, value)
        self._apply_groups()
        self.refresh_preview()

    def shape_snapshot(self) -> Dict[str, Any]:
        """给架构编辑器读的形状（**只读**：编辑器不持有另一份副本）"""
        def num(name, fallback):
            try:
                return int(str(self._value_of(self._field(name))).strip() or fallback)
            except (ValueError, TypeError, KeyError):
                return fallback

        try:
            preset = str(self._value_of(self._field("precision_preset")))
        except KeyError:
            preset = PRECISION_PRESETS[0]
        try:
            layout_src = str(self._value_of(self._field("arch_layout"))).strip()
        except (KeyError, TypeError):
            layout_src = ""
        keys = ("batch_size", "accum_steps", "optimizer", "activation", "norm_type",
                "positional_encoding", "precision_manual", "precision_param", "precision_compute",
                "precision_optimizer", "precision_stable", "checkpoint_every", "text_file", "cla_group")
        values = {key: self._value_of(self._field(key)) for key in keys}
        values.update(num_layers=num("num_layers", 4), d_model=num("d_model", 128),
                      num_heads=num("num_heads", 4), d_ff=num("d_ff", 512),
                      seq_len=num("seq_len", 256), precision_preset=preset,
                      activation_offload=self._value_of(self._field("activation_offload_var")),
                      arch_layout=layout_src)
        return values

    def build_pack_config(self):
        """把当前 GPT 训练 UI 参数打包为训练包配置"""
        args = self.collect_args()
        data = {}
        if args.get("text_file"):
            data["train"] = args.pop("text_file")
        dev = "gpu" if args.pop("gpu", False) else "cpu"
        name = Path(str(args.get("save", "gpt_model.nnmodel"))).stem or "gpt_run"
        return {"format_version": 1, "name": name, "task": "gpt",
                "device": dev, "data": data, "hyperparameters": args}


# ================================================================
#  推理：文本生成（含多轮对话）
# ================================================================
class GptInferTab(PageBase):
    TITLE = "推理 · 文本生成"
    SUBTITLE = "单次续写用「运行」；连续对话用下面的「发送」——每轮都会带上全部历史。"

    def __init__(self, master, on_artifact=None):
        super().__init__(master, GptInferController(), on_artifact=on_artifact)

    @classmethod
    def fields(cls) -> Tuple[Field, ...]:
        """GPT 推理页字段表。prompt 用多行文本框（kind="text"；
        `_value_of` 会 strip，空则不发 —— 与旧 `get("1.0","end").strip()` 同）。
        采样项留空/为 0 时不发（CLI 侧默认即"关闭"）。
        `system_prompt`（→ `--system`）与「发送」构成多轮对话闭环：
        每轮把整段历史交给 CLI（见 `ChatSession`）。
        """
        return (
            _file("model_path", "模型", arg="model",
                  filetypes=[("模型文件", "*.nnmodel *.bin *.pt *.nnpkg")],
                  hint="训练页产出的 .nnmodel。"),
            _file("vocab_path", "词表（模型未内嵌时）", arg="vocab",
                  filetypes=[("词表文件", "*.nnvocab")],
                  hint="新版 .nnmodel 自带词表；老文件才需要单独指定。"),
            Field("prompt_box", "提示文本", "text", "Once upon a time", arg="prompt",
                  width=340, hint="写给模型的续写起点；多轮对话模式下改由下方「发送」接管。"),
            _i("max_tokens", "最多生成 token 数", "200",
               hint="到达上限即停（不会自动截断成句子）。"),
            _fl("temperature", "温度（0 = 贪心）", "1.0",
               hint="越低越确定；0 等价于每一步取最大概率。"),
            _sep("采样截断", tier=TIER_ADVANCED),
            _i("top_k", "top-k (0=关闭)", "0", tier=TIER_ADVANCED,
               hint="只保留概率最高的 K 个候选。"),
            _fl("top_p", "top-p (1.0=关闭)", "1.0", tier=TIER_ADVANCED,
               hint="核采样：保留累计概率达到 p 的最小集合。"),
            _fl("repeat_penalty", "重复惩罚 (1.0=关闭)", "1.0", tier=TIER_ADVANCED,
               hint="大于 1 压低已出现过的 token，缓解复读。"),
            _i("repeat_window", "重复惩罚窗口 (0=全部)", "0", tier=TIER_ADVANCED,
               hint="只看最近 N 个 token；0 = 整段上下文都算。"),
            _i("seed", "随机种子（留空=随机）", tier=TIER_ADVANCED,
               hint="同 seed + 同 prompt ⇒ 同输出，便于复现问题。"),
            _b("show_tokens_var", "显示 token 切分", arg="show_tokens", emit="always",
               tier=TIER_ADVANCED,
               hint="打印词表里的 token 片段，用于确认分词质量。"),
            Field("system_prompt", "系统提示（多轮对话）", "text",
                  DEFAULT_SYSTEM_PROMPT, arg="system", width=340, tier=TIER_ADVANCED,
                  hint="整段对话的角色设定；每轮都会随历史一起发给 CLI。"),
            _v("gpu", "设备上栏为 GPU 时才发"),
        )

    def _build_params(self):
        self._build_fields(self.params_frame)
        self._build_chat_panel()

    # ── 多轮对话面板：对话记录 + 发送 / 清空 ─────────────────────
    # 每轮把**整段历史**交给 CLI（ChatSession.ask → 重复的 --turn），
    # 回复经 --reply-out 落文件取回 —— 上下文不依赖子进程状态。
    def _build_chat_panel(self):
        host = self.extras_host
        self.chat = ChatSession()
        self._pending_user: Optional[str] = None
        _make_label(host, "多轮对话", 0, font_size=11)
        self.chat_box = ctk.CTkTextbox(host, width=340, height=140, wrap="word",
                                       font=ctk.CTkFont(family="Consolas", size=11),
                                       fg_color=C_BG, state="disabled")
        self.chat_box.grid(row=1, column=0, columnspan=3, sticky="we", pady=(2, 4))
        btns = ctk.CTkFrame(host, fg_color="transparent")
        btns.grid(row=2, column=0, columnspan=3, sticky="w", pady=(0, 4))
        ctk.CTkButton(btns, text="发送这一轮", width=120, height=28,
                      fg_color="#6d28d9", hover_color="#5b21b6",
                      command=self._on_send).pack(side="left")
        ctk.CTkButton(btns, text="清空对话", width=90, height=28,
                      fg_color=C_PANEL_2, hover_color=C_LINE,
                      command=self._on_clear_chat).pack(side="left", padx=(8, 0))
        self.chat_lbl = ctk.CTkLabel(btns, text="", text_color=C_DIM,
                                     font=ctk.CTkFont(size=11))
        self.chat_lbl.pack(side="left", padx=(10, 0))
        self._render_chat()

    def collect_args(self):
        """表驱动收集 + 一处后处理（设备 → --gpu）"""
        args = collect_fields(self.fields(), self._value_of, self._field_active)
        if DeviceContext.is_gpu():
            args["gpu"] = True
        return args

    # ── 多轮对话（无状态协议）────────────────────────────────────
    def _render_chat(self):
        self.chat_box.configure(state="normal")
        self.chat_box.delete("1.0", "end")
        text = self.chat.transcript(self._pending_user)
        if text:
            self.chat_box.insert("1.0", text)
            self.chat_box.see("end")
        self.chat_box.configure(state="disabled")
        n = self.chat.turn_count()
        self.chat_lbl.configure(
            text=f"{n} 轮（下一轮带上全部历史）" if n else "尚无对话")

    def _on_clear_chat(self):
        """开始新对话：历史清空（下一轮不再带之前的上下文）"""
        sys_prompt = self._value_of(self._field("system_prompt")) or DEFAULT_SYSTEM_PROMPT
        self.chat = ChatSession(sys_prompt)
        self._pending_user = None
        self._render_chat()
        self.output.append("[对话] 已清空历史（下一轮从零起算）")

    def _on_send(self):
        """发送一轮：整段历史 + 本轮输入 → CLI；回复经 --reply-out 取回落账"""
        if self._running:
            return
        text = self._value_of(self._field("prompt_box")).strip()
        if not text:
            return
        args = self.collect_args()
        args.pop("prompt", None)     # 多轮模式：末条 --turn user:… 即本轮输入
        fd, reply_path = tempfile.mkstemp(prefix="nn_chat_", suffix=".txt")
        os.close(fd)
        args["turns"] = self.chat.ask(text)
        args["reply_out"] = reply_path
        self._pending_user = text
        self._render_chat()
        self._run_args(args, on_done=lambda code: self._on_turn_done(code, text, reply_path))

    def _on_turn_done(self, code: int, user_text: str, reply_path: str):
        """worker 线程：进程退出后取回复文件 → 回主线程落账（失败则历史不变）"""
        reply = ""
        try:
            with open(reply_path, "r", encoding="utf-8", errors="replace") as f:
                reply = f.read()
        except OSError as exc:
            self.after(0, self.output.append, f"[对话] 读取回复文件失败: {exc}")
        finally:
            try:
                os.remove(reply_path)
            except OSError:
                pass

        def finish():
            self._pending_user = None
            if code == 0:
                self.chat.commit(user_text, reply.rstrip("\n"))
                self.output.append(f"[对话] 第 {self.chat.turn_count()} 轮完成"
                                   f"（历史 {len(self.chat.turns)} 条，下一轮全部带上）")
            else:
                self.output.append(f"[对话] 本轮失败（退出码 {code}）：历史未变，可重发")
            self._render_chat()

        self.after(0, finish)


# ================================================================
#  手写笔迹状态（纯逻辑，无 Tk/PIL 依赖 ⇒ 可单测）
# ================================================================
class StrokeTrack:
    """画板笔迹状态（纯逻辑，无 Tk/PIL 依赖 ⇒ 可单测）。

    「绘制节流」三半边的数据侧：

    · **每笔只建一个画布项**：当前笔迹的点集原地增长，调用方用
      `canvas.coords(item, ...)` 刷新同一个项，不再为每个 motion 事件
      `create_line`（旧实现：一笔拖动 = N 个画布项，重放/重绘都随项数增长）。
    · **空帧跳过**：坐标未变的重复 motion 事件直接返回 False（dirty 标志），
      调用方据此不刷新画布。
    · **光栅化延迟**：笔迹段在拖动期只累积（`drain()` 之前不动 PIL），
      边界（刷新预览 / 保存 CSV / 结束一笔）一次性按折线画进高分辨率缓冲
      ⇒ 拖动期零 PIL 调用，折线段数从"每段一次调用"降为"每批一次调用"。
    """

    def __init__(self):
        self._strokes = []      # 已提交笔迹（dict；_draw_grid 据此重放）
        self._live = None       # 当前笔迹（dict，pts 为点列表）
        self._pending = []      # 待光栅化的折线（点列表的列表）

    # ── 一笔的生命周期 ────────────────────────────────────────────
    def begin(self, x, y, brush, canvas_w, canvas_h):
        """开始一笔：记录起点与当时的画布尺寸（重放时按尺寸缩放）"""
        self._live = {"type": "poly", "pts": [(x, y)], "width": int(brush),
                      "w": canvas_w, "h": canvas_h}
        self._strokes.append(self._live)

    def extend(self, x, y):
        """追加一个点；返回 True = 有新笔迹（需刷新画布），False = 空帧"""
        if self._live is None:
            return False
        pts = self._live["pts"]
        if pts and pts[-1] == (x, y):
            return False        # 空帧：坐标与上一帧相同
        pts.append((x, y))
        return True

    def end(self):
        """结束一笔（进入待光栅化队列）；返回是否有待画内容"""
        live = self._live
        self._live = None
        if live is None:
            return False
        pts = live["pts"]
        # 单击（只有 1 个点）：用"同坐标两点 + 圆头"表示一个点
        self._pending.append(pts if len(pts) >= 2 else [pts[0], pts[0]])
        return True

    def drain(self):
        """取走待光栅化的折线（取走后队列清空；调用方负责真正画出来）"""
        out = self._pending
        self._pending = []
        return out

    def clear(self):
        self._strokes.clear()
        self._live = None
        self._pending.clear()

    # ── 只读视图 ──────────────────────────────────────────────────
    def strokes(self):
        """已提交笔迹（含当前未结束的一笔）"""
        return self._strokes

    def live_points(self):
        """当前笔迹的点列表（未开始一笔时为空）"""
        return self._live["pts"] if self._live is not None else []


# ================================================================
#  模型架构编辑器：逐层排布（形状只读继承 GPT 训练页）
# ================================================================
ARCH_LAYER_COLORS = {"rla": "#70468d", "own": "#1f4e79", "share": "#2d6a4f"}


class ArchEditorTab(ctk.CTkFrame):
    """可视化**逐层排布**编辑器。

    职责边界（重置版的核心改动）：**本页不拥有任何形状参数**。
      · 层数 / d_model / 头数 / d_ff / seq_len / 位置编码 / 激活 / 精度
        —— 一律**只读**继承自「训练 · 文本模型」（唯一真源），本页不再维护副本，
        也就不存在"两个页面都有 seq_len，到底听谁的"。
      · 本页**唯一拥有**的是逐层排布（own:N / share / rla），写回只写 `--arch-layout`。
      · 预估用继承来的真实形状计算，所以预估随训练配方自动更新。

    交互：
      · **左键按住拖动层块 = 重排层顺序**（只做拖动，不触发任何切换）。
      · **右键层块 = 打开该层的设置弹窗**：Full / RLA、KV 复用（own ↔ CLA）/ GQA KV 头数 / 上下文窗口。
      · 悬停层块显示说明，右侧分别估算训练张量和解码缓存。
    """

    BLOCK_H = 34
    BLOCK_GAP = 4
    LEFT = 14
    BLOCK_W = 470

    def __init__(self, master, shape_source=None, on_apply=None, on_goto=None):
        super().__init__(master, fg_color="transparent")
        self.shape_source = shape_source
        self.on_apply = on_apply
        self.on_goto = on_goto
        self.shape: Dict[str, Any] = {}
        self.layers = [self._mk() for _ in range(4)]
        self._last_sync = None      # 训练页 arch_layout 上次同步值（外部变更检测）
        self._drag_from = None
        self._drag_y = 0
        self._hover_idx = None
        self._tip = None
        self._layer_menu = None

        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=0)
        self.grid_rowconfigure(2, weight=1)

        # ── 顶部：只读形状（唯一真源在训练页）──
        top = ctk.CTkFrame(self, fg_color=C_PANEL, corner_radius=8)
        top.grid(row=0, column=0, columnspan=2, sticky="ew", padx=(10, 10), pady=(10, 4))
        ctk.CTkLabel(top, text="结构（取自「训练 · 文本模型」）", text_color=C_DIM,
                     font=ctk.CTkFont(size=11)).pack(anchor="w", padx=12, pady=(8, 0))
        self.shape_lbl = ctk.CTkLabel(top, text="—", anchor="w", text_color=C_TEXT,
                                      font=ctk.CTkFont(family="Consolas", size=12))
        self.shape_lbl.pack(anchor="w", padx=12)
        ctk.CTkButton(top, text="去修改形状", width=100, height=24, fg_color=C_PANEL_2,
                      hover_color=C_LINE, font=ctk.CTkFont(size=11),
                      command=self._goto_train).pack(anchor="w", padx=12, pady=(4, 10))

        # ── 中部：层块画布 ──
        self.canvas = tk.Canvas(self, bg="#141414", highlightthickness=0, width=520)
        self.canvas.grid(row=2, column=0, sticky="nsew", padx=(10, 4), pady=4)
        self.canvas.bind("<Button-1>", self._on_click)
        self.canvas.bind("<Button-3>", self._on_right_click)
        self.canvas.bind("<ButtonPress-1>", self._on_press, add="+")
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release, add="+")
        self.canvas.bind("<Motion>", self._on_motion)
        self.canvas.bind("<Leave>", lambda e: self._hide_tip())

        # ── 右侧：实时预估 ──
        side = ctk.CTkFrame(self, fg_color=C_PANEL, corner_radius=8, width=300)
        side.grid(row=2, column=1, sticky="nsew", padx=(4, 10), pady=4)
        ctk.CTkLabel(side, text="实时预估", font=ctk.CTkFont(size=15, weight="bold"),
                     text_color=C_TEXT).pack(anchor="w", padx=12, pady=(10, 4))
        self.stat_lbl = ctk.CTkLabel(side, text="—", justify="left", anchor="w",
                                     font=ctk.CTkFont(family="Consolas", size=12),
                                     text_color=C_TEXT)
        self.stat_lbl.pack(fill="x", padx=12)
        ctk.CTkLabel(side, text="左键拖动 = 重排层序\n右键层块 = 层设置（KV 复用 / GQA / 上下文）\n"
                               "悬停 = 说明\n\n形状不在这里改：本页只负责逐层排布。",
                     text_color=C_DIM, justify="left",
                     font=ctk.CTkFont(size=11)).pack(side="bottom", anchor="w",
                                                     padx=12, pady=10)

        # ── 底部按钮 ──
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(0, 10))
        ctk.CTkButton(bar, text="写回逐层排布 →", width=150, height=32,
                      fg_color=C_ACCENT, hover_color=C_ACCENT_D,
                      command=self._apply).pack(side="left", padx=10)
        ctk.CTkButton(bar, text="示例：CLA 2:1", command=self._preset_cla21,
                      fg_color="#2d6a4f", hover_color="#24543e",
                      height=32).pack(side="left", padx=6)
        ctk.CTkButton(bar, text="全部 RLA", command=self._preset_all_rla,
                      width=98, height=32).pack(side="left", padx=6)
        ctk.CTkButton(bar, text="全部 own", command=self._preset_all_own,
                      fg_color=C_PANEL_2, hover_color=C_LINE,
                      height=32).pack(side="left", padx=6)
        self.hint = ctk.CTkLabel(bar, text="", text_color=C_DIM,
                                 font=ctk.CTkFont(size=11))
        self.hint.pack(side="left", padx=10)

        self.refresh_shape()

    # ── 形状（只读继承）──────────────────────────────────────────
    def _goto_train(self):
        if self.on_goto is not None:
            self.on_goto("gpt_train")

    def refresh_shape(self):
        """从训练页重新读取形状（本页不持有副本 ⇒ 永远与训练配方一致）"""
        shape = self.shape_source() if self.shape_source is not None else {}
        self.shape = shape or {}
        n = max(1, min(int(self.shape.get("num_layers", len(self.layers)) or 1), 64))
        src = str(self.shape.get("arch_layout") or "")
        if src != self._last_sync:
            # 训练页排布外部变更（首次进入 / 手填 / 本编辑器写回）⇒ 重新解析，
            # 手填的 @ 上下文不会被默认排布静默覆盖
            self._last_sync = src
            self.layers = self._parse_layout(src, n)
        else:
            while len(self.layers) < n:
                self.layers.append(self._mk())
            del self.layers[n:]
        self._sanitize()
        self._update_shape_label()
        self._redraw()
        self._update_stats()

    def _update_shape_label(self):
        s = self.shape
        if not s:
            self.shape_lbl.configure(text="（未连接训练页：先在「训练 · 文本模型」里设定形状）")
            return
        self.shape_lbl.configure(
            text=f"{s.get('num_layers', '?')} 层 · d_model {s.get('d_model', '?')} · "
                 f"{s.get('num_heads', '?')} 头 · d_ff {s.get('d_ff', '?')} · "
                 f"seq {s.get('seq_len', '?')} · {s.get('positional_encoding', '?')} · "
                 f"{s.get('activation', '?')}")

    def _num(self, key, fallback):
        try:
            v = int(self.shape.get(key, fallback))
            return v if v > 0 else fallback
        except (ValueError, TypeError):
            return fallback

    @staticmethod
    def _mk(base=None, ctx=None):
        e = {"share": False, "kv": 0, "win": 0, "pre": 0, "str": 0}
        e.update(base or {})
        if ctx:
            e.update(ctx)
        return e

    @staticmethod
    def _parse_ctx(text):
        parts = text.split(":")
        if len(parts) not in (1, 3):
            return None
        nums = []
        for p in parts:
            if not p.isdigit():
                return None
            nums.append(int(p))
        if len(parts) == 1:
            return {"win": nums[0], "pre": 0, "str": 0}
        if nums[0] == 0:
            return None                      # C++ 口径：window 必须为正
        return {"win": nums[0], "pre": nums[1], "str": nums[2], "custom": True}

    def _parse_layout(self, text, n):
        layers = []
        for part in str(text or "").split(","):
            t = part.strip().lower()
            if not t:
                continue
            at = t.find("@")
            tok = t if at < 0 else t[:at]
            ctx = None if at < 0 else self._parse_ctx(t[at + 1:])
            if tok == "rla":
                layers.append(self._mk({"rla": True}, ctx))
            elif tok == "share":
                layers.append(self._mk({"share": True}, ctx))
            elif tok == "own" or (tok.startswith("own:") and tok[4:].isdigit()):
                kv = int(tok[4:]) if tok.startswith("own:") and len(tok) > 4 else 0
                layers.append(self._mk({"kv": kv}, ctx))
            # 未知条目忽略（与网页端口径一致）
        while len(layers) < n:
            layers.append(self._mk())
        del layers[n:]
        if layers:
            layers[0]["share"] = False
        return layers

    def _sanitize(self):
        heads = self._num("num_heads", 4)
        for entry in self.layers:
            if entry["kv"] and (heads % entry["kv"] != 0 or entry["kv"] > heads):
                entry["kv"] = 0
        for i, entry in enumerate(self.layers):
            if entry.get("rla"):
                entry["kv"] = 0
            if not entry.get("win"):
                entry["pre"] = 0
                entry["str"] = 0
            if not i or entry.get("rla") or self.layers[i - 1].get("rla"):
                entry["share"] = False

    # ── 绘制 ─────────────────────────────────────────────────────
    def _leader_of(self, idx):
        for j in range(idx - 1, -1, -1):
            if not self.layers[j]["share"]:
                return j
        return None

    def _redraw(self):
        c = self.canvas
        c.delete("all")
        heads = self._num("num_heads", 4)
        for i, entry in enumerate(self.layers):
            y0 = 8 + i * (self.BLOCK_H + self.BLOCK_GAP)
            y1 = y0 + self.BLOCK_H
            kind = "rla" if entry.get("rla") else "share" if entry["share"] else "own"
            c.create_rectangle(self.LEFT, y0, self.LEFT + self.BLOCK_W, y1,
                               fill=ARCH_LAYER_COLORS[kind], outline="#666")
            if entry.get("rla"):
                desc = f"L{i}   RLA · 线性注意力"
            elif entry["share"]:
                leader = self._leader_of(i)
                desc = f"L{i}   share → L{leader} 的 K/V（CLA，无独立 KV cache）"
            else:
                kv = entry["kv"] or heads
                tag = "MHA" if kv == heads else f"GQA {kv}/{heads}"
                desc = f"L{i}   own · {tag}（自持 K/V + cache）"
            win = entry.get("win") or 0
            if win:
                desc += f" · 窗 {win}"
                if entry.get("custom") or entry.get("pre") or entry.get("str"):
                    desc += f":{entry.get('pre') or 0}:{entry.get('str') or 0}"
            c.create_text(self.LEFT + 12, (y0 + y1) / 2, text=desc, anchor="w",
                          fill="white", font=("Consolas", 12))
        if self._drag_from is not None:
            slot = self._slot_at(self._drag_y)
            ly = 8 + slot * (self.BLOCK_H + self.BLOCK_GAP) - self.BLOCK_GAP / 2
            c.create_line(self.LEFT, ly, self.LEFT + self.BLOCK_W, ly,
                          fill="#ffd166", width=3)

    def _slot_at(self, y):
        n = len(self.layers)
        step = self.BLOCK_H + self.BLOCK_GAP
        return max(0, min(n, int(round((y - 8) / step))))

    def _idx_at(self, y):
        step = self.BLOCK_H + self.BLOCK_GAP
        for i in range(len(self.layers)):
            y0 = 8 + i * step
            if y0 <= y <= y0 + self.BLOCK_H:
                return i
        return None

    # ── 交互 ─────────────────────────────────────────────────────
    def _on_press(self, event):
        # 左键只用于拖动重排：记录源块与起点（单击不动 = 不改变任何设置）
        self._drag_from = self._idx_at(event.y)
        self._drag_y = event.y
        self.hint.configure(text="")

    def _on_drag(self, event):
        self._drag_y = event.y
        self._redraw()

    def _on_release(self, event):
        src = self._drag_from
        self._drag_from = None
        if src is None:
            return
        dst = self._slot_at(event.y)
        if dst > src:
            dst -= 1
        if dst != src:
            self.layers.insert(dst, self.layers.pop(src))
            self._sanitize()
        self._redraw()
        self._update_stats()

    def _on_click(self, event):
        # 左键不再切换 own/share（避免与拖动抢手势）——切换在右键设置弹窗里
        pass

    def _on_right_click(self, event):
        """右键 = 打开该层的设置弹窗（KV 复用 / GQA 头数）。

        与左键拖动解耦：左键只负责重排，本弹窗是唯一修改层设置的入口。
        """
        idx = self._idx_at(event.y)
        if idx is None:
            return
        self._hide_tip()
        self.hint.configure(text="")
        entry = self.layers[idx]
        heads = self._num("num_heads", 4)
        leader = self._leader_of(idx)

        menu = tk.Menu(self, tearoff=0, bg="#1e1e1e", fg="#dddddd",
                       activebackground="#2f5f99", activeforeground="#ffffff",
                       disabledforeground="#888888", bd=1)
        menu.add_command(label=f"  L{idx} 层设置  ", state="disabled")
        menu.add_separator()

        mech = tk.IntVar(value=2 if entry.get("rla") else 1)

        def _set_attention():
            entry["rla"] = mech.get() == 2
            self._sanitize()
            self._redraw()
            self._update_stats()

        menu.add_radiobutton(label="Full Attention（因果）", variable=mech, value=1,
                             command=_set_attention)
        menu.add_radiobutton(label="RLA（线性注意力，需 RoPE）", variable=mech, value=2,
                             command=_set_attention)
        menu.add_separator()

        # ── KV 复用 ──
        kv = tk.IntVar(value=1 if entry["share"] else 0)

        def _set_kv(v=kv, e=entry):
            e["share"] = bool(v.get())
            self._redraw()
            self._update_stats()

        share_state = "disabled" if (idx == 0 or entry.get("rla")
                                      or self.layers[idx - 1].get("rla")) else "normal"
        menu.add_command(label="KV 复用", state="disabled")
        menu.add_radiobutton(label=f"  复用最近 own 层（CLA）"
                             + (f" → L{leader}" if entry["share"] and leader is not None else ""),
                             variable=kv, value=1, command=_set_kv, state=share_state)
        menu.add_radiobutton(label="  自持 K/V（own）", variable=kv, value=0, command=_set_kv,
                             state="disabled" if entry.get("rla") else "normal")
        menu.add_separator()

        # ── 多头优化（GQA KV 头数；share 层继承组长，禁用）──
        menu.add_command(label="多头优化（GQA）", state="disabled")
        gqa = tk.IntVar(value=entry["kv"])

        def _set_gqa(v=gqa, e=entry):
            e["kv"] = int(v.get())
            self._redraw()
            self._update_stats()

        gqa_state = "disabled" if entry["share"] or entry.get("rla") else "normal"
        menu.add_radiobutton(label=f"  全部 {heads} 头（MHA）", variable=gqa, value=0,
                             command=_set_gqa, state=gqa_state)
        cand = sorted({v for k in range(1, 16)
                       if (v := heads // (2 ** k)) >= 1 and heads % v == 0}, reverse=True)
        for v in cand:
            menu.add_radiobutton(label=f"  {v} 个 KV 头（GQA {v}:{heads}）", variable=gqa,
                                 value=v, command=_set_gqa, state=gqa_state)
        menu.add_separator()
        menu.add_command(label="  上下文范围…",
                         command=lambda e=entry: self._open_ctx(e))
        if entry["share"]:
            menu.add_command(label="  （share 层头数继承组长）", state="disabled")

        self._layer_menu = menu  # 保持引用：menu 在关闭前必须存活
        menu.tk_popup(event.x_root, event.y_root)
        menu.bind("<Unmap>", lambda e: setattr(self, "_layer_menu", None))

    def _open_ctx(self, entry):
        """上下文策略弹窗：窗口 / 前缀 / 步长 → 写入该层的 @ 后缀"""
        dlg = tk.Toplevel(self)
        dlg.title("逐层上下文")
        dlg.configure(bg="#1e1e1e")
        modes = ["全上下文", "滑动窗口", "自定义"]
        active = 0 if not entry.get("win") else 2 if entry.get("custom") or entry.get("pre") or entry.get("str") else 1
        mode = tk.StringVar(dlg, modes[active])
        fields = []
        default = max(1, self._num("seq_len", 256) // 2)
        for row, (name, key) in enumerate((("窗口长度（含当前）", "win"), ("保留开头", "pre"),
                                           ("锚点间隔（0 关闭）", "str")), 1):
            ctk.CTkLabel(dlg, text=name).grid(row=row, column=0, padx=10, pady=5)
            inp = ctk.CTkEntry(dlg, width=110)
            inp.insert(0, str(entry.get(key) or (default if key == "win" else 0)))
            inp.grid(row=row, column=1, padx=10, pady=5)
            fields.append(inp)

        def update_mode(value):
            count = (0, 1, 3)[modes.index(value)]
            for i, inp in enumerate(fields):
                inp.configure(state="normal" if i < count else "disabled")

        ctk.CTkSegmentedButton(dlg, values=modes, variable=mode, command=update_mode).grid(
            row=0, column=0, columnspan=2, padx=12, pady=10)
        update_mode(mode.get())
        error = ctk.CTkLabel(dlg, text="", text_color="#fa8888")
        error.grid(row=4, column=0, columnspan=2)

        def ok():
            count = (0, 1, 3)[modes.index(mode.get())]
            values = [inp.get().strip() if i < count else "0" for i, inp in enumerate(fields)]
            if any(not v.isdecimal() or len(v) > 15 for v in values) or (count and int(values[0]) < 1):
                error.configure(text="请输入非负整数，窗口长度至少为 1")
                return
            entry.update(zip(("win", "pre", "str"), map(int, values)))
            entry["custom"] = count == 3
            self._redraw()
            self._update_stats()
            dlg.destroy()

        ctk.CTkButton(dlg, text="应用", command=ok).grid(row=5, column=0, columnspan=2, pady=8)
        dlg.bind("<Return>", lambda e: ok())
        dlg.bind("<Escape>", lambda e: dlg.destroy())

    def _on_motion(self, event):
        idx = self._idx_at(event.y)
        if idx == self._hover_idx:
            return
        self._hover_idx = idx
        self._hide_tip()
        if idx is None:
            return
        entry = self.layers[idx]
        heads = self._num("num_heads", 4)
        if entry.get("rla"):
            state = "按上下文设置缓存 K/V" if entry.get("win") else "使用独立递归状态"
            text = f"L{idx}：RLA 线性注意力，{state}。位置编码需选择 rope。"
        elif entry["share"]:
            text = (f"L{idx}：CLA 共享层\nK/V 复用最近 own 层（L{self._leader_of(idx)}）——\n"
                    "省一组 K/V 投影 + 整层 KV cache。\n右键 → 层设置（可切回 own）。")
        else:
            kv = entry["kv"] or heads
            text = (f"L{idx}：自持 K/V 层\nKV 头数 {kv}/{heads}"
                    + ("（MHA）" if kv == heads else "（GQA 分组共享）")
                    + "。\n右键 → 层设置（KV 复用 / GQA 头数）。")
        self._tip = tk.Toplevel(self)
        self._tip.wm_overrideredirect(True)
        self._tip.wm_geometry(f"+{event.x_root + 16}+{event.y_root + 12}")
        ctk.CTkLabel(self._tip, text=text, justify="left", fg_color="#333",
                     corner_radius=6).pack()

    def _hide_tip(self):
        if self._tip is not None:
            self._tip.destroy()
            self._tip = None

    # ── 预估（用继承来的真实形状）────────────────────────────────
    def _update_stats(self):
        values = dict(self.shape, arch_layout=self._layout_text(), num_layers=len(self.layers))
        lines = memory_lines(values)
        if any(e.get("rla") for e in self.layers) and values.get("positional_encoding") != "rope":
            lines.append("RLA 需要在训练页选择 rope")
        self.stat_lbl.configure(text="\n".join(lines))

    # ── 预设与写回 ───────────────────────────────────────────────
    def _preset_cla21(self):
        self.layers = [dict(e, share=i % 2 == 1, rla=False, kv=0) for i, e in enumerate(self.layers)]
        self._sanitize()
        self._redraw()
        self._update_stats()

    def _preset_all_rla(self):
        for layer in self.layers:
            layer.update(rla=True, kv=0, share=False)
        self._redraw()
        self._update_stats()

    def _preset_all_own(self):
        for entry in self.layers:
            entry["share"] = False
            entry["rla"] = False
        self._redraw()
        self._update_stats()

    def _layout_text(self):
        parts = []
        for entry in self.layers:
            if entry.get("rla"):
                s = "rla"
            elif entry["share"]:
                s = "share"
            else:
                s = f"own:{entry['kv']}"
            win = entry.get("win") or 0
            if win:
                s += f"@{win}"
                if entry.get("custom") or entry.get("pre") or entry.get("str"):
                    s += f":{entry.get('pre') or 0}:{entry.get('str') or 0}"
            parts.append(s)
        return ",".join(parts)

    def _apply(self):
        """写回：**只写逐层排布**（形状由训练页自己拥有，不回写、不覆盖）"""
        if self.on_apply is None:
            self.hint.configure(text="没有可写回的训练页")
            return
        layout = self._layout_text()
        self.on_apply({"arch_layout": layout})
        self.hint.configure(text=f"已写回逐层排布：{layout}")

    def on_show(self):
        self.refresh_shape()

    def on_hide(self):
        self._hide_tip()


# ================================================================
#  主窗口：顶栏（设备 / 最近产物）+ 左侧分组导航 + 工作页
# ================================================================
class NeuralNetApp(ctk.CTk):
    """工作台外壳。

    导航从"7 个平级标签页"改成 4 组：
      训练   —— 图像模型 / 文本模型
      推理   —— 图像识别 / 文本生成
      分词器 —— 训练词表 / 编码 / 解码 / 统计
      模型   —— 架构编辑器
    这样"训练完去推理"是同一组内的相邻项，而不是跨越半屏去找另一个 Tab。
    页面**按需构建**：只有第一次访问时才建（连同它的图表线程）。
    """

    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1320x840")
        self.minsize(1000, 640)

        self._pages: Dict[str, Any] = {}
        self._nav_buttons: Dict[str, Any] = {}
        self._current = None
        self._current_key = None
        self._artifact: Optional[Tuple[str, str]] = None

        self._build_topbar()

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True)

        self.nav = ctk.CTkFrame(body, fg_color=C_PANEL, corner_radius=0, width=196)
        self.nav.pack(side="left", fill="y")
        self.nav.pack_propagate(False)
        self.container = ctk.CTkFrame(body, fg_color="transparent")
        self.container.pack(side="left", fill="both", expand=True)

        self._build_nav()
        self.show_page("mnist_train")

        self.bind("<F5>", self._on_shortcut_run)
        self._tick_id = self.after(600, self._tick)

    # ── 顶栏 ─────────────────────────────────────────────────────
    def _build_topbar(self):
        bar = ctk.CTkFrame(self, fg_color=C_PANEL, corner_radius=0, height=52)
        bar.pack(fill="x")
        ctk.CTkLabel(bar, text="neuralnet.cpp", text_color=C_TEXT,
                     font=ctk.CTkFont(size=18, weight="bold")).pack(side="left", padx=(16, 8))
        ctk.CTkLabel(bar, text="C++26 神经网络框架", text_color=C_DIM,
                     font=ctk.CTkFont(size=12)).pack(side="left")

        # 现在跑的到底是什么设备 —— 全应用唯一一处开关
        self.device_var = ctk.StringVar(value=DeviceContext.get())
        self.device_seg = ctk.CTkSegmentedButton(
            bar, values=DEVICE_OPTIONS, variable=self.device_var, width=210, height=26,
            command=self._on_device_change)
        self.device_seg.pack(side="right", padx=(0, 16))
        ctk.CTkLabel(bar, text="设备", text_color=C_DIM,
                     font=ctk.CTkFont(size=12)).pack(side="right", padx=(8, 8))

        # 训练产物接力：跑成功后就地给出"去推理"
        self.artifact_btn = ctk.CTkButton(bar, text="", width=0, height=26,
                                          fg_color="#2d6a4f", hover_color="#24543e",
                                          font=ctk.CTkFont(size=11),
                                          state="disabled", command=self._use_artifact)
        self.artifact_btn.pack(side="right", padx=(0, 10))

    def _on_device_change(self, value: str):
        DeviceContext.set(value)
        if self._current is not None and hasattr(self._current, "refresh_preview"):
            self._current.refresh_preview()

    # ── 导航 ─────────────────────────────────────────────────────
    def _nav_spec(self):
        """(分组, [(key, 标题, 副标题, 构造闭包)])"""
        mk = self._page_factory
        return [
            ("训练", [
                ("mnist_train", "图像模型", "MNIST · mlp/cnn/transformer", mk("mnist_train")),
                ("gpt_train", "文本模型", "文本解码器", mk("gpt_train")),
            ]),
            ("推理", [
                ("mnist_infer", "图像识别", "手写画板 / CSV / 目录", mk("mnist_infer")),
                ("gpt_infer", "文本生成", "续写 + 多轮对话", mk("gpt_infer")),
            ]),
            ("分词器", [
                ("tok_train", "训练词表", "BPE / CharBPE", mk("tok_train")),
                ("tok_encode", "编码", "文本 → token id", mk("tok_encode")),
                ("tok_decode", "解码", "token id → 文本", mk("tok_decode")),
                ("tok_stats", "统计", "每行 token 数", mk("tok_stats")),
            ]),
            ("模型", [
                ("arch", "架构编辑器", "逐层排布 + 实时预估", mk("arch")),
            ]),
        ]

    def _page_factory(self, key: str):
        """返回一个 (parent) -> page 的构造函数（懒加载：首次访问才真正建）"""
        def build(parent):
            if key == "arch":
                gpt = self._ensure_page("gpt_train")
                return ArchEditorTab(
                    parent,
                    shape_source=gpt.shape_snapshot,
                    on_apply=gpt.apply_arch,
                    on_goto=self.show_page)
            if key == "tok_encode":
                return TokenizerInferTab(parent, mode="encode", on_artifact=self._on_artifact)
            if key == "tok_decode":
                return TokenizerInferTab(parent, mode="decode", on_artifact=self._on_artifact)
            if key == "tok_stats":
                return TokenizerInferTab(parent, mode="stats", on_artifact=self._on_artifact)
            classes = {
                "mnist_train": MnistTrainTab,
                "gpt_train": GptTrainTab,
                "mnist_infer": MnistInferTab,
                "gpt_infer": GptInferTab,
                "tok_train": TokenizerTrainTab,
            }
            return classes[key](parent, on_artifact=self._on_artifact)
        return build

    def _build_nav(self):
        for group, items in self._nav_spec():
            ctk.CTkLabel(self.nav, text=group, anchor="w", text_color=C_DIM,
                         font=ctk.CTkFont(size=11, weight="bold")).pack(
                fill="x", padx=18, pady=(16, 4))
            for key, title, sub, _factory in items:
                btn = ctk.CTkButton(
                    self.nav, text=title, anchor="w", height=34, corner_radius=6,
                    fg_color="transparent", hover_color=C_PANEL_2, text_color=C_DIM,
                    font=ctk.CTkFont(size=13),
                    command=lambda k=key: self.show_page(k))
                btn.pack(fill="x", padx=10, pady=1)
                ctk.CTkLabel(self.nav, text=sub, anchor="w", text_color="#5f6672",
                             font=ctk.CTkFont(size=10)).pack(fill="x", padx=22, pady=(0, 4))
                self._nav_buttons[key] = btn

    # ── 页面切换 ─────────────────────────────────────────────────
    def _ensure_page(self, key: str):
        """按需构建页面（arch 页会顺带把 gpt_train 建出来读形状）"""
        page = self._pages.get(key)
        if page is not None:
            return page
        builder = None
        for _group, items in self._nav_spec():
            for k, _t, _s, factory in items:
                if k == key:
                    builder = factory
                    break
        if builder is None:
            raise KeyError(f"未知页面 {key}")
        # 先占位，避免 arch ↔ gpt_train 互相递归构建
        self._pages[key] = None
        page = builder(self.container)
        self._pages[key] = page
        return page

    def show_page(self, key: str):
        if key == self._current_key:
            return
        page = self._ensure_page(key)
        if self._current is not None:
            if hasattr(self._current, "on_hide"):
                self._current.on_hide()
            self._current.pack_forget()
        page.pack(fill="both", expand=True)
        self._current = page
        self._current_key = key
        for k, btn in self._nav_buttons.items():
            active = k == key
            btn.configure(fg_color=C_PANEL_2 if active else "transparent",
                          text_color=C_TEXT if active else C_DIM)
        if hasattr(page, "on_show"):
            page.on_show()

    # ── 定时器：命令预览刷新（全应用只此一个节拍）────────────────
    def _tick(self):
        page = self._current
        if page is not None and hasattr(page, "refresh_preview"):
            page.refresh_preview()
        self._tick_id = self.after(600, self._tick)

    def _on_shortcut_run(self, event=None):
        page = self._current
        if page is not None and hasattr(page, "_on_run"):
            page._on_run()

    # ── 训练产物 → 推理（接力）──────────────────────────────────
    def _on_artifact(self, path: str, kind: str, source: str):
        self._artifact = (path, kind)
        self.artifact_btn.configure(
            text=f"刚训练：{Path(path).name}  →  去推理", state="normal")
        if self._current is not None and hasattr(self._current, "output"):
            self._current.output.append(
                f"[接力] {source} 已产出 {path}（右上角可直接拿去推理）")

    def _use_artifact(self):
        if self._artifact is None:
            return
        path, kind = self._artifact
        key = "mnist_infer" if kind == "mnist" else "gpt_infer"
        page = self._ensure_page(key)
        self.show_page(key)
        page._set_field("model_path", path)
        page.refresh_preview()
        self.artifact_btn.configure(text=f"刚训练：{Path(path).name}", state="disabled")

    def on_closing(self):
        self.destroy()


# ================================================================
#  入口
# ================================================================
if __name__ == "__main__":
    app = NeuralNetApp()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()
