"""neuralnet.cpp Web UI —— 参数 schema（**唯一真源**）

这个模块**不依赖任何 GUI 框架**（无 tkinter / customtkinter / 前端代码）：

  · 每个参数在 `Field` 里声明一次：怎么显示、默认值、发给 CLI 的哪个键、
    属于哪个**决策域**、由谁拥有（页面 / 架构卡片）、一句话注解；
  · `PageSpec` 把一个页面的可执行文件 + 字段表 + 后处理规则绑在一起；
  · 服务端用它做「参数收集 → 命令行」，前端用它做「渲染 + 摘要 + 校验」。

为什么要"决策域"而不是"基本/高级"：

  按"常用程度"分层，等于把同一件事需要的参数横着切碎（改 seq_len 要看 d_model、
  省显存要同时动 batch/accum/精度/checkpoint…），用户只能上下来回翻。
  按"我在完成哪件事"分组、**折叠时显示当前取值摘要**，才能扫一眼看全局。
  频率维度降到二级：域内罕改项用 `advanced=True` 收进「更多」。

字段表的键集合必须与旧 GUI（gui.py）逐项一致 —— 门禁
`bench/gui_web_audit.py` 会把两边对拍，避免重写时悄悄丢参数。
"""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]

DATASETS_DIR = ROOT / "datasets"
PRETRAINED_DIR = ROOT / "pretrained"
BUILD_DIR = ROOT / "build"

# ================================================================
#  偏静态选项
# ================================================================
ARCH_OPTIONS = ("mlp", "transformer", "cnn")
DEVICE_CPU = "CPU"
DEVICE_GPU = "GPU (Vulkan)"
DEVICE_OPTIONS = (DEVICE_CPU, DEVICE_GPU)

LR_SCHEDULE_OPTIONS = ("fixed", "cosine")
GPT_LR_SCHEDULE_OPTIONS = ("fixed", "cosine", "step_cosine")
TOKENIZER_OPTIONS = ("bpe", "charbpe")
POSITIONAL_ENCODING_OPTIONS = ("learned", "sinusoidal", "alibi", "rope")
ACTIVATION_OPTIONS = ("gelu", "swiglu", "relu2")
NORM_OPTIONS = ("auto", "layernorm", "rmsnorm", "batchnorm")
NORM_PLACE_OPTIONS = ("auto", "none", "conv", "head", "both", "final")
GPT_NORM_OPTIONS = ("layernorm", "rmsnorm")
PRECISION_OPTIONS = ("f32", "f16")
PRECISION_PARAM_OPTIONS = ("f32", "f16", "t1_58")
PRESET_CUSTOM = "自定义（手动四槽）"
PRECISION_PRESETS = ("f32 (默认)", "f16 (存储)", "t1_58 (BitLinear + f16 存储)", PRESET_CUSTOM)
# 语料取数后端（docs/internal/39 流式加载）：mapped = 只读映射直读；materialize = 整段常驻
DATA_MODE_OPTIONS = ("mapped", "materialize")

# 精度四槽：只有"手动四槽"模式才逐个发送，否则由预设别名决定
PRECISION_SLOTS = ("precision_param", "precision_compute",
                   "precision_stable", "precision_optimizer")


# ================================================================
#  决策域
# ================================================================
@dataclass(frozen=True)
class Domain:
    """一个决策域 = 一张卡片。

    `summary_keys` 决定折叠时摘要怎么拼（前端按此顺序取值）；
    `blurb` 是这张卡在讲什么（悬停卡片标题显示）。
    """
    id: str
    title: str
    blurb: str
    open: bool = True


DOMAINS_DATA = (
    Domain("io", "数据与产出",
           "从哪读数据、练完存哪、练多久、要不要接着上次练。", open=True),
    Domain("arch", "模型架构",
           "模型多大、多长、用什么位置编码/激活；逐层排布也在这里（拖拽重排）。", open=True),
    Domain("batch", "批次与吞吐",
           "一次 optimizer step 覆盖多少样本、怎么塞进显存。", open=True),
    Domain("optim", "优化与调度",
           "用什么优化器、学习率怎么走、梯度怎么裁。", open=False),
    Domain("vram", "显存与性能",
           "精度、梯度检查点、activation offload —— 显存不够时改这里。", open=False),
    Domain("debug", "日志与诊断",
           "日志/断点节奏、梯度日志、实验性开关。", open=False),
)
DOMAIN_SINGLE = (Domain("all", "参数", "本页的全部参数。", open=True),)


# ================================================================
#  字段
# ================================================================
@dataclass(frozen=True)
class Field:
    """一个参数。

    kind：
      entry/int/float —— 文本框
      option          —— 下拉
      segment         —— 分段按钮（选项少时）
      check           —— 复选（literal 给了就按字面量总是发送）
      file/dir/save   —— 路径框 + 浏览
      text            —— 多行文本
      label           —— 分组小标题（不产生参数）
      virtual         —— 无 UI：仅声明"本页会从代码里发出这个键"（门禁用）

    owner="arch" —— 该字段由「模型架构」卡片渲染（接管模型尺寸）；
    其余字段由所属决策域的普通行渲染。
    """
    name: str
    label: str = ""
    kind: str = "entry"
    default: Any = ""
    options: Tuple[str, ...] = ()
    arg: Optional[str] = None
    emit: str = "changed"                 # changed | always
    literal: Optional[Tuple[Any, Any]] = None
    domain: str = "io"
    owner: str = "page"                   # page | arch
    advanced: bool = False                # 域内罕改项（二级折叠）
    group: str = ""                       # 显隐分组（前端 _fieldActive）
    cast: Optional[str] = None            # "int" | "float"
    skip_zero: bool = False
    ui_only: bool = False
    hint: str = ""
    mode: str = ""                        # 只在该操作模式下出现
    excludes: Tuple[str, ...] = ()        # 一旦有值就禁用这些键（独占关系）

    @property
    def key(self) -> str:
        return self.arg or self.name

    @property
    def cast_fn(self) -> Optional[Callable[[str], Any]]:
        return {"int": int, "float": float}.get(self.cast or "")


# ── 紧凑构造器 ────────────────────────────────────────────────────
def E(name, label, default="", **kw):   return Field(name, label, "entry", default, **kw)
def I(name, label, default="", **kw):   return Field(name, label, "int", default, cast="int", **kw)
def F(name, label, default="", **kw):   return Field(name, label, "float", default, cast="float", **kw)
def O(name, label, options, default=None, **kw):
    return Field(name, label, "option", options[0] if default is None else default,
                 tuple(options), emit="always", **kw)
def SEG(name, label, options, default=None, **kw):
    return Field(name, label, "segment", options[0] if default is None else default,
                 tuple(options), emit="always", **kw)
def B(name, label, default=False, **kw): return Field(name, label, "check", default, **kw)
def FILE(name, label, **kw):             return Field(name, label, "file", "", **kw)
def DIR(name, label, default="", **kw):  return Field(name, label, "dir", default, **kw)
def SAVE(name, label, default="", **kw): return Field(name, label, "save", default, **kw)
def V(key, note=""):                     return Field(key, note, "virtual")


# ================================================================
#  断点续训：禁列（与 CLI 的 kForbiddenResumeFlags 逐项一致）
# ================================================================
CKPT_RESUME_FORBIDDEN_KEYS = frozenset({
    "resume_epoch", "resume_step",
    "epochs", "lr", "batch_size", "accum_steps", "seq_len", "stride",
    "optimizer", "weight_decay", "beta1", "beta2",
    "d_model", "num_heads", "num_layers", "d_ff",
    "f16", "t1_58",
    "precision_param", "precision_compute", "precision_stable", "precision_optimizer",
    "lr_schedule", "warmup_epochs", "warmup_steps", "min_lr", "lr_per_epoch",
    "max_norm", "positional_encoding", "activation", "norm", "cla_group",
    "arch_layout", "model",  # legacy CLI alias remains forbidden on checkpoint resume
})


def model_file_role(path: str) -> Optional[str]:
    """读模型文件头的 role 字节（v7+）：'model' / 'checkpoint' / None。"""
    try:
        with open(path, "rb") as fh:
            head = fh.read(10)
    except OSError:
        return None
    if len(head) < 10 or head[0:4] != b"NNNN":
        return None
    if int.from_bytes(head[4:8], "little") < 7:
        return None
    return {0: "model", 1: "checkpoint"}.get(head[9])


# ================================================================
#  进程级设备（唯一真源）
# ================================================================
class DeviceContext:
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
#  优化器名单：向 CLI 的 --help 取（与 C++ kOptimizerTable 单一真源）
# ================================================================
_OPTIMIZER_FALLBACK = ["sgd", "sgd_momentum", "adam", "adamw", "adamwquant", "adamwint8", "muon"]
_OPTIMIZER_CACHE: Dict[str, List[str]] = {}
_OPTIMIZER_RE = re.compile(r"优化器:([a-z0-9_/]+)")


def _exe_path(exe_name: str) -> Optional[Path]:
    """定位可执行文件：**所有候选里取最新修改的一份**。

    坑：`build/<name>` 与 preset 构建的 `build/<preset>/<name>` 可能同时存在，
    而根目录那份往往是旧的。旧实现"根目录优先"会让能力查询（--help 解析）
    读到过期帮助文本 —— 表现为"CLI 明明有这个选项，界面却说没有"。
    """
    name = exe_name + (".exe" if os.name == "nt" else "")
    cands = [p for p in [BUILD_DIR / name, *BUILD_DIR.glob(f"*/{name}")] if p.is_file()]
    if not cands:
        return None
    return max(cands, key=lambda p: p.stat().st_mtime)


def cli_help_text(exe_name: str) -> str:
    exe = _exe_path(exe_name)
    if exe is None:
        return ""
    try:
        from cli_controllers import child_env_for   # 复用同一套子进程环境
        proc = subprocess.run([str(exe), "--help"], capture_output=True, text=True,
                              errors="replace", timeout=15,
                              env=child_env_for(str(exe)))
    except (OSError, subprocess.SubprocessError, ImportError):
        return ""
    if proc.returncode != 0:
        return ""
    return (proc.stdout or "") + (proc.stderr or "")


def optimizer_options(exe_name: str) -> List[str]:
    if exe_name not in _OPTIMIZER_CACHE:
        text = re.sub(r"\s+", "", cli_help_text(exe_name))
        m = _OPTIMIZER_RE.search(text)
        _OPTIMIZER_CACHE[exe_name] = m.group(1).split("/") if m else list(_OPTIMIZER_FALLBACK)
    return _OPTIMIZER_CACHE[exe_name]


# ================================================================
#  取值 → kwargs（与旧 GUI 的 collect_fields 语义逐条一致）
# ================================================================
def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value).strip()


def collect_values(fields: Sequence[Field], values: Dict[str, Any],
                   active: Optional[Callable[[Field], bool]] = None) -> Dict[str, Any]:
    """按字段表收集 kwargs（纯函数）。

    · option/segment 总是发送；entry/int/float/file/dir/save 空值不发；
    · check 有 literal 就按字面量总是发送，否则仅在与默认不同时发送；
    · label/virtual 不产生参数；`active` 为假的字段不发。
    """
    out: Dict[str, Any] = {}
    for f in fields:
        if f.kind in ("label", "virtual"):
            continue
        if active is not None and not active(f):
            continue
        raw = values.get(f.name, f.default)
        if f.kind == "check":
            if f.literal is not None:
                out[f.key] = f.literal[0] if bool(raw) else f.literal[1]
            elif f.emit == "always" or bool(raw) != bool(f.default):
                out[f.key] = bool(raw)
            continue
        text = _as_text(raw)
        if text == "" and f.emit != "always":
            continue
        cast = f.cast_fn
        if f.skip_zero and cast is not None:
            try:
                if cast(text) == 0:
                    continue
            except (TypeError, ValueError):
                continue
        out[f.key] = cast(text) if cast else text
    return out


# ================================================================
#  页面
# ================================================================
PagePost = Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]


@dataclass
class PageSpec:
    """一个页面 = 一个可执行文件 + 字段表 + 后处理。

    `post(args, values)` 负责"表表达不了"的条件语义（别名选择、设备开关、
    断点续训禁列、输入方式映射）—— 与 CLI 的语义对齐，前端不参与。
    """
    key: str
    title: str
    subtitle: str
    exe: str
    controller: str
    fields: Tuple[Field, ...]
    domains: Tuple[Domain, ...] = DOMAINS_DATA
    mode: str = ""
    post: Optional[PagePost] = None
    nav: str = "训练"
    chart_metrics: Tuple[Tuple[str, Tuple[str, ...]], ...] = ()
    artifact_kind: Optional[str] = None      # 训练页：成功后把 save 路径交给推理页
    artifact_field: str = "save_path"

    def is_active(self, f: Field, values: Dict[str, Any]) -> bool:
        if f.mode and self.mode and f.mode != self.mode:
            return False
        if not f.group:
            return True
        g = f.group
        arch = str(values.get("arch", ""))
        sched = str(values.get("lr_schedule", ""))
        manual = bool(values.get("precision_manual", False))
        if g == "mlp":
            return arch == "mlp"
        if g == "tf":
            return arch == "transformer"
        if g == "cnn":
            return arch == "cnn"
        if g == "place":
            return arch in ("transformer", "cnn")
        if g == "sched":
            return sched != "fixed"
        if g == "cosine":
            return sched == "cosine"
        if g == "step_cosine":
            return sched == "step_cosine"
        if g == "prec_slots":
            return manual
        if g == "input_single":
            return str(values.get("input_method", "单个文件")) == "单个文件"
        if g == "input_dir":
            return str(values.get("input_method", "单个文件")) == "目录"
        return True

    def collect(self, values: Dict[str, Any]) -> Dict[str, Any]:
        args = collect_values(self.fields, values,
                              lambda f: self.is_active(f, values))
        if self.post is not None:
            args = self.post(args, values)
        return args

    def controller_obj(self):
        """按类名从 cli_controllers 取控制器实例（语义真源在那边）"""
        import cli_controllers as cc
        return getattr(cc, self.controller)()

    def command(self, values: Dict[str, Any]) -> List[str]:
        return self.controller_obj()._build_command(**self.collect(values))


# ── 后处理：精度预设 ↔ 手动四槽 ──────────────────────────────────
def _post_precision(args: Dict[str, Any], values: Dict[str, Any]) -> Dict[str, Any]:
    preset = args.pop("precision_preset", PRECISION_PRESETS[0])
    manual = bool(values.get("precision_manual", False))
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


def _post_train_ckpt(args: Dict[str, Any], values: Dict[str, Any]) -> Dict[str, Any]:
    """text_train：精度预设/四槽 + 设备 + 断点续训禁列"""
    args = _post_precision(args, values)
    if args.get("arch_layout"):
        args.pop("cla_group", None)
    path = _as_text(values.get("resume_path"))
    if path and model_file_role(path) == "checkpoint":
        for key in CKPT_RESUME_FORBIDDEN_KEYS:
            args.pop(key, None)
    return args


def _post_mnist_infer(args: Dict[str, Any], values: Dict[str, Any]) -> Dict[str, Any]:
    """图像推理：输入方式三态 → --input"""
    args.pop("input_method", None)
    method = str(values.get("input_method", "单个文件"))
    single = _as_text(values.get("single_file_path"))
    folder = _as_text(values.get("dir_path"))
    if method == "画板绘制":
        args["input"] = _as_text(values.get("canvas_csv"))   # 画板由前端导出临时 CSV
    elif method == "单个文件" and single:
        args["input"] = single
    elif method == "目录" and folder:
        args["input"] = folder
    if DeviceContext.is_gpu():
        args["gpu"] = True
    return args


def _post_chat(args: Dict[str, Any], values: Dict[str, Any]) -> Dict[str, Any]:
    """文本生成：设备开关 + 多轮对话历史。

    `turns` / `reply_out` 不在字段表里：它们是前端随每次请求临时给的（历史逐轮累积、
    回复落盘路径每次新建），语义上属于"后处理"，与旧 GUI 一致。CLI 侧 `--turn` 与
    `--prompt` 互斥，所以给了历史就必须把 `--prompt` 摘掉。
    """
    if DeviceContext.is_gpu():
        args["gpu"] = True
    turns = values.get("turns") or []
    if turns:
        args.pop("prompt", None)
        args["turns"] = [str(t) for t in turns]
        reply_out = _as_text(values.get("reply_out"))
        if reply_out:
            args["reply_out"] = reply_out
    return args


# ================================================================
#  各页字段表（键集合必须与 gui.py 一致，门禁对拍）
# ================================================================
TEXT_TRAIN_FIELDS: Tuple[Field, ...] = (
    # ── ① 数据与产出 ──
    FILE("text_file", "数据集 (.nndataset)", domain="io",
         hint="词表与 loss 掩码都随数据集走；没有就先在「分词器」页造词表。"),
    SAVE("save_path", "模型保存到", "gpt_model.nnmodel", arg="save", domain="io",
         hint="训练结束写出的推理模型；训练中另按保存间隔写 .nnckpt 断点。"),
    FILE("resume_path", "从断点继续 (.nnckpt / .nnmodel)", arg="resume", domain="io",
         hint=".nnckpt = 断点续训（形状/配方/计数器由断点决定）；"
              ".nnmodel = warm start（本页配方全权）。"),
    I("resume_epoch", "续训起始 epoch", "0", skip_zero=True, domain="io", advanced=True,
      hint="只对旧式 .bin 断点有意义；.nnckpt 由状态段自带。"),
    I("resume_step", "续训起始 step", "0", skip_zero=True, domain="io", advanced=True,
      hint="同上。"),
    I("epochs", "训练轮数", "10", domain="io",
      hint="整个数据集过几遍；0 = 不限（配合最大步数）。"),
    I("max_steps", "最大训练步数 (0=不限)", "0", skip_zero=True, domain="io",
      hint="调试用：跑固定步数就停。一步 = 一次 optimizer update。"),

    # ── ② 模型架构（由架构卡片渲染）──
    I("num_layers", "层数", "4", skip_zero=True, owner="arch", domain="arch",
      hint="块数；越多表达能力越强、越慢。逐层设置见下方的层列表。"),
    I("d_model", "d_model", "128", skip_zero=True, owner="arch", domain="arch",
      hint="隐层宽度。必须能被「注意力头数」整除。"),
    I("num_heads", "注意力头数", "4", skip_zero=True, owner="arch", domain="arch",
      hint="d_model 要能被它整除；每头维度 = d_model / 头数。"),
    I("d_ff", "FFN 宽度", "512", skip_zero=True, owner="arch", domain="arch",
      hint="前馈隐层宽度，通常是 d_model 的 2~4 倍。"),
    I("seq_len", "序列长度", "256", skip_zero=True, owner="arch", domain="arch",
      hint="每个样本的 token 数。KV cache 与显存随它线性增长，是显存最大的旋钮之一。"),
    O("positional_encoding", "位置编码", POSITIONAL_ENCODING_OPTIONS, "learned",
      owner="arch", domain="arch", hint="learned 需要和 seq_len 等长的表；rope/alibi 可外推。"),
    O("activation", "FFN 激活", ACTIVATION_OPTIONS, "gelu", owner="arch", domain="arch"),
    O("norm_type", "归一化层", GPT_NORM_OPTIONS, "layernorm", arg="norm",
      owner="arch", domain="arch"),
    E("arch_layout", "逐层排布（由层列表生成）", owner="arch", domain="arch",
      excludes=("cla_group",),
      hint="形如 rla,own:4,share；每层可加 @window 或 @window:prefix:stride 指定滑窗"
           "（RLA 需要 rope）。非空时取代 CLA 分组；用下方层列表生成。"),
    I("cla_group", "CLA 分组 (1=关)", "1", emit="always", owner="arch", domain="arch",
      hint="每 N 块共用一组 K/V。与逐层排布是同一件事的两种表达 —— "
           "层列表一旦有自定义排布，本项失效。"),

    # ── ③ 批次与吞吐 ──
    I("batch_size", "理论 global batch", "32", skip_zero=True, domain="batch",
      hint="一次 optimizer update 覆盖的样本数；显存只看 micro batch。"),
    I("accum_steps", "梯度累积次数", "1", skip_zero=True, domain="batch",
      hint="每步拆成几次前反向。micro batch = global batch / 累积次数。"),
    I("stride", "滑动窗口步长 (0=seq_len)", "0", skip_zero=True, domain="batch",
      hint="小于 seq_len 会产生重叠窗口，样本数变多。"),
    O("data_mode", "语料取数后端", DATA_MODE_OPTIONS, "mapped", domain="batch", advanced=True,
      hint="mapped = 只读映射直读（打开 O(1)、不整段物化、常驻交给页缓存）；"
           "materialize = 整段读进堆（映射不可用的环境：网络盘 / 加密或压缩卷）。"),
    I("prefetch_lookahead", "预取步数 (0=关)", "4", domain="batch", advanced=True,
      hint="后台提前装配未来 N 步的 micro-batch；0 = 每步同步装配（排障 / 逐位对照）。"),
    I("flush_interval", "flush 间隔", "1", emit="always", domain="batch",
      hint="每几个 step 排空一次 GPU 命令录制窗口。"),

    # ── ④ 优化与调度 ──
    O("optimizer", "优化器", optimizer_options("text_train"), "adam", domain="optim",
      hint="adamwquant / adamwint8 显著降低优化器状态占用。"),
    F("lr", "学习率", "0.001", domain="optim",
      hint="fixed 调度下恒定；cosine 下是峰值。"),
    O("lr_schedule", "调度", GPT_LR_SCHEDULE_OPTIONS, "fixed", domain="optim",
      hint="fixed 恒定；cosine 余弦退火；step_cosine 分段余弦（需要预热步数）。"),
    F("min_lr", "最小学习率", "1e-6", group="sched", domain="optim"),
    I("warmup_epochs", "预热轮数", "0", group="cosine", skip_zero=True, domain="optim"),
    I("warmup_steps", "预热步数", "0", group="step_cosine", skip_zero=True, domain="optim"),
    F("max_norm", "梯度裁剪 (0=不裁剪)", "0", group="sched", domain="optim",
      hint="按全局梯度范数裁剪；1.0 是常见起点。"),
    E("lr_per_epoch", "每轮 lr（逗号分隔）", domain="optim", advanced=True,
      excludes=("lr", "lr_schedule", "min_lr", "warmup_epochs", "warmup_steps"),
      hint="显式给出每轮学习率时，lr / 调度 / 预热全部失效（那些行会变灰）。"),
    F("weight_decay", "权重衰减", "0.01", domain="optim", advanced=True),
    F("beta1", "Adam β1", "", domain="optim", advanced=True, hint="留空 = 库默认 0.9。"),
    F("beta2", "Adam β2", "", domain="optim", advanced=True, hint="留空 = 库默认 0.999。"),

    # ── ⑤ 显存与性能 ──
    O("precision_preset", "精度预设", PRECISION_PRESETS, PRECISION_PRESETS[0],
      ui_only=True, domain="vram",
      hint="整份精度配置的快捷方式；需要逐槽微调就打开下面的手动四槽。"),
    B("precision_manual", "手动指定精度四槽", False, ui_only=True, domain="vram",
      hint="打开后由四槽决定，预设自动切到「自定义」。"),
    O("precision_param", "参数精度", PRECISION_PARAM_OPTIONS, "f32",
      group="prec_slots", domain="vram"),
    O("precision_compute", "计算精度", PRECISION_OPTIONS, "f32",
      group="prec_slots", domain="vram"),
    O("precision_stable", "稳定精度", PRECISION_OPTIONS, "f32",
      group="prec_slots", domain="vram"),
    O("precision_optimizer", "优化器精度", PRECISION_OPTIONS, "f32",
      group="prec_slots", domain="vram"),
    I("checkpoint_every", "梯度检查点间隔 (0=关)", "0", emit="always", domain="vram",
      hint="每 N 层重算激活以省显存，代价是变慢；与 CLA 互斥。"),
    B("activation_offload_var", "activation offload", arg="activation_offload",
      emit="always", domain="vram",
      hint="把激活搬到 host 内存：省显存、增加 PCIe 往返。"),

    # ── ⑥ 日志与诊断 ──
    I("log_interval", "日志间隔 (steps)", "50", emit="always", domain="debug"),
    I("save_interval", "保存间隔 (steps)", "100", emit="always", domain="debug",
      hint="每 N 步写一个 .nnckpt 断点。"),
    B("grad_log_var", "梯度日志", arg="grad_log", emit="always", domain="debug",
      hint="逐步打印梯度范数（排 NaN 用）。"),
    V("gpu"), V("f16"), V("t1_58"),
)

MNIST_TRAIN_FIELDS: Tuple[Field, ...] = (
    DIR("dataset", "数据目录", str(DATASETS_DIR / "mnist_data"), domain="io",
        hint="MNIST CSV 数据所在目录。"),
    SAVE("save_path", "模型保存到", "pretrained/mnist_model.nnmodel", arg="save",
         domain="io", hint="训练结束写出的推理模型；推理页默认用它。"),
    FILE("resume_path", "从断点继续 (.nnckpt)", arg="resume", domain="io"),
    I("epochs", "训练轮数", "10", domain="io"),
    I("max_samples", "最多使用样本数 (0=全部)", "0", domain="io", advanced=True),

    SEG("arch", "网络结构", ARCH_OPTIONS, "mlp", owner="arch", domain="arch",
        hint="mlp = 全连接；transformer = 图像切 patch 做自注意力；cnn = 卷积 + 池化。"),
    E("layer_dims", "各层维度", "784,512,256,128,64,10", group="mlp",
      owner="arch", domain="arch", hint="第一层必须 784（28×28），最后一层是类别数 10。"),
    I("d_model", "d_model", "64", group="tf", owner="arch", domain="arch"),
    I("num_heads", "注意力头数", "4", group="tf", owner="arch", domain="arch"),
    I("num_layers", "层数", "2", group="tf", owner="arch", domain="arch"),
    I("d_ff", "FFN 宽度", "128", group="tf", owner="arch", domain="arch"),
    I("patch_size", "patch 边长", "7", group="tf", owner="arch", domain="arch",
      hint="28×28 切成 7×7 的 patch → 16 个 token。"),
    I("eval_samples", "评估样本数", "200", group="tf", owner="arch", domain="arch"),
    E("cnn_channels", "卷积通道", "6,16", group="cnn", owner="arch", domain="arch"),
    E("cnn_kernels", "卷积核大小", "5,5", group="cnn", owner="arch", domain="arch"),
    I("cnn_pool", "池化边长", "2", group="cnn", owner="arch", domain="arch"),
    E("cnn_fc", "全连接层", "120,10", group="cnn", owner="arch", domain="arch"),
    O("norm", "归一化层", NORM_OPTIONS, "auto", owner="arch", domain="arch",
      hint="auto = 按结构默认（MLP/ViT 用 LayerNorm，CNN 在卷积后用 BatchNorm）。"),
    O("norm_place", "归一化位置", NORM_PLACE_OPTIONS, "auto", group="place",
      owner="arch", domain="arch", hint="只对 Transformer/CNN 有意义。"),

    I("batch_size", "批大小", "64", domain="batch"),
    B("shuffle_steps", "每轮打乱批次", True, literal=("true", "false"), domain="batch",
      hint="关闭后每轮 batch 顺序固定（可复现）。"),

    O("optimizer", "优化器", optimizer_options("mnist_train"), "adam", domain="optim"),
    F("lr", "学习率", "0.001", domain="optim"),
    O("lr_schedule", "调度", LR_SCHEDULE_OPTIONS, "fixed", domain="optim"),
    F("min_lr", "最小学习率", "1e-6", group="sched", domain="optim"),
    I("warmup_epochs", "预热轮数", "0", group="sched", domain="optim"),
    E("lr_per_epoch", "每轮 lr（逗号分隔）", domain="optim", advanced=True,
      excludes=("lr", "lr_schedule", "min_lr", "warmup_epochs")),
    F("weight_decay", "权重衰减", "0.01", domain="optim", advanced=True),

    O("precision_preset", "精度预设", PRECISION_PRESETS, PRECISION_PRESETS[0],
      ui_only=True, domain="vram"),
    B("precision_manual", "手动指定精度四槽", False, ui_only=True, domain="vram"),
    O("precision_param", "参数精度", PRECISION_PARAM_OPTIONS, "f32",
      group="prec_slots", domain="vram"),
    O("precision_compute", "计算精度", PRECISION_OPTIONS, "f32",
      group="prec_slots", domain="vram"),
    O("precision_stable", "稳定精度", PRECISION_OPTIONS, "f32",
      group="prec_slots", domain="vram"),
    O("precision_optimizer", "优化器精度", PRECISION_OPTIONS, "f32",
      group="prec_slots", domain="vram"),
    V("gpu"), V("f16"), V("t1_58"),
)

MNIST_INFER_FIELDS: Tuple[Field, ...] = (
    FILE("model_path", "模型", arg="model", domain="all",
         hint="训练页产出的 .nnmodel；也可以选旧版 .bin。"),
    SEG("input_method", "输入方式", ("单个文件", "目录", "画板绘制"), "单个文件",
        ui_only=True, domain="all",
        hint="画板会现场导出 784 值 CSV 交给 CLI，与文件输入完全等价。"),
    FILE("single_file_path", "图片文件 (CSV)", ui_only=True, domain="all",
         group="input_single", hint="一行 784 个 0~1 像素值的 CSV（与训练数据同格式）。"),
    DIR("dir_path", "图片目录", ui_only=True, domain="all", group="input_dir",
        hint="对目录下所有 CSV 逐张推理。"),
    I("topk", "显示前 K 个预测", "3", domain="all",
      hint="按概率从高到低列出 K 个候选数字。"),
    B("show_pixels", "打印 784 个像素（调试）", emit="always", domain="all",
      hint="把模型看到的输入原样打出来，确认预处理方向（黑底白字）。"),
    V("gpu"), V("input"),
)

TOKENIZER_TRAIN_FIELDS: Tuple[Field, ...] = (
    FILE("text_file", "训练文本", domain="all", hint="纯文本语料；BPE 在这里统计共现。"),
    O("tokenizer_type", "分词器类型", TOKENIZER_OPTIONS, "bpe", arg="tokenizer",
      domain="all", hint="bpe = 字节对编码；charbpe = 先按字符再按字节回退（中文友好）。"),
    SAVE("output_path", "词表保存到", "bpe_vocab.nnvocab", arg="output", domain="all",
         hint="产物（.nnvocab）；文本训练/推理时指定它。"),
    I("vocab_size", "目标词表大小", "5000", domain="all", hint="合并到的词表上限。"),
    I("min_freq", "最小词频", "2", domain="all", advanced=True),
    I("threads", "预分词线程数 (0=自动)", "0", domain="all", advanced=True,
      hint="只影响预分词阶段，结果与线程数无关（保序并行）。"),
)

TOKENIZER_INFER_FIELDS: Tuple[Field, ...] = (
    FILE("vocab_path", "词表", arg="vocab", domain="all",
         hint="要使用的 .nnvocab（编码/解码都靠它）。"),
    E("encode_text", "要编码的文本", "", arg="encode", mode="encode", domain="all",
      hint="直接输入一段文本，输出它的 token id 序列。"),
    FILE("encode_file", "要编码的文件", mode="encode", domain="all",
         hint="对整文件逐行编码；与上面的文本框二选一。"),
    B("show_bytes_var", "同时显示字节表示", arg="show_bytes", mode="encode",
      advanced=True, domain="all"),
    E("decode_ids", "要解码的 ID 列表", "", arg="decode", mode="decode", domain="all",
      hint="逗号分隔的整数 id，例如 128,4052,7。"),
    FILE("stats_file", "统计哪个文件", arg="text_file", mode="stats", domain="all",
         hint="逐行统计 token 数，用来决定 seq_len 取多大。"),
    I("top", "排行榜行数", "10", mode="stats", domain="all"),
    I("threads", "线程数 (0=自动)", "0", advanced=True, domain="all",
      hint="编码/统计的并行度；任意线程数结果逐字节一致。"),
)

TEXT_INFER_FIELDS: Tuple[Field, ...] = (
    FILE("model_path", "模型", arg="model", domain="all", hint="训练页产出的 .nnmodel。"),
    FILE("vocab_path", "词表（模型未内嵌时）", arg="vocab", domain="all",
         hint="新版 .nnmodel 自带词表；老文件才需要单独指定。"),
    Field("prompt_box", "提示文本", "text", "Once upon a time", arg="prompt",
          domain="all", hint="续写起点；多轮对话模式下改由对话输入框接管。"),
    I("max_tokens", "最多生成 token 数", "200", domain="all"),
    F("temperature", "温度（0 = 贪心）", "1.0", domain="all",
      hint="越低越确定；0 等价于每步取最大概率。"),
    I("top_k", "top-k (0=关闭)", "0", advanced=True, domain="all"),
    F("top_p", "top-p (1.0=关闭)", "1.0", advanced=True, domain="all",
      hint="核采样：保留累计概率达到 p 的最小集合。"),
    F("repeat_penalty", "重复惩罚 (1.0=关闭)", "1.0", advanced=True, domain="all"),
    I("repeat_window", "重复惩罚窗口 (0=全部)", "0", advanced=True, domain="all"),
    I("seed", "随机种子（留空=随机）", advanced=True, domain="all",
      hint="同 seed + 同 prompt ⇒ 同输出，便于复现问题。"),
    B("show_tokens_var", "显示 token 切分", arg="show_tokens", emit="always",
      advanced=True, domain="all"),
    Field("system_prompt", "系统提示（多轮对话）", "text", "你是一个有用的AI助手。",
          arg="system", advanced=True, domain="all",
          hint="整段对话的角色设定；每轮都会随历史一起发给 CLI。"),
    V("gpu"),
)


# ================================================================
#  页面注册
# ================================================================
PAGES: Dict[str, PageSpec] = {}


def _add(spec: PageSpec) -> None:
    PAGES[spec.key] = spec


_add(PageSpec(
    key="text_train", title="训练 · 文本模型", nav="训练",
    subtitle="按决策域填表：填完「数据」「架构」「批次」就能跑，其余保持默认即可。",
    exe="text_train", controller="GptTrainController",
    fields=TEXT_TRAIN_FIELDS, domains=DOMAINS_DATA,
    post=_post_train_ckpt,
    chart_metrics=(("Loss", ("batch_loss", "train_loss", "test_loss")),
                   ("Perplexity", ("perplexity",))),
    artifact_kind="text",
))
_add(PageSpec(
    key="mnist_train", title="训练 · 图像模型", nav="训练",
    subtitle="MLP / CNN / Transformer 三选一；训完可直接去「推理 · 图像识别」试笔迹。",
    exe="mnist_train", controller="MnistTrainController",
    fields=MNIST_TRAIN_FIELDS, domains=DOMAINS_DATA,
    post=_post_precision,
    chart_metrics=(("Loss", ("batch_loss", "train_loss", "test_loss")),
                   ("Accuracy", ("train_accuracy", "test_accuracy"))),
    artifact_kind="mnist",
))
_add(PageSpec(
    key="text_infer", title="推理 · 文本生成", nav="推理",
    subtitle="单次续写用「运行」；连续对话用下面的「发送」——每轮都会带上全部历史。",
    exe="text_infer", controller="GptInferController",
    fields=TEXT_INFER_FIELDS, domains=DOMAIN_SINGLE, post=_post_chat,
    chart_metrics=(),
))
_add(PageSpec(
    key="mnist_infer", title="推理 · 图像识别", nav="推理",
    subtitle="用训练好的 MNIST 模型识别手写数字：画板绘制 / 单张 CSV / 整个目录。",
    exe="mnist_infer", controller="MnistInferController",
    fields=MNIST_INFER_FIELDS, domains=DOMAIN_SINGLE, post=_post_mnist_infer,
))
_add(PageSpec(
    key="tokenizer_train", title="分词器 · 训练词表", nav="工具",
    subtitle="从纯文本训练 BPE / CharBPE 词表，产出 .nnvocab 供文本模型使用。",
    exe="tokenizer_train", controller="TokenizerTrainController",
    fields=TOKENIZER_TRAIN_FIELDS, domains=DOMAIN_SINGLE,
))
for _key, _mode, _title, _sub in (
    ("tokenizer_encode", "encode", "分词器 · 编码", "把文本切成 token id。"),
    ("tokenizer_decode", "decode", "分词器 · 解码", "把 token id 还原成文本，检查词表是否可逆。"),
    ("tokenizer_stats", "stats", "分词器 · 统计", "统计文件每行的 token 数，用于挑选 seq_len。"),
):
    _add(PageSpec(
        key=_key, title=_title, nav="工具", subtitle=_sub,
        exe="tokenizer_infer", controller="TokenizerInferController",
        fields=TOKENIZER_INFER_FIELDS, domains=DOMAIN_SINGLE, mode=_mode,
    ))


def page(key: str) -> PageSpec:
    return PAGES[key]


def nav_groups() -> List[Tuple[str, List[PageSpec]]]:
    order = ["训练", "推理", "工具"]
    out: Dict[str, List[PageSpec]] = {name: [] for name in order}
    for spec in PAGES.values():
        out.setdefault(spec.nav, []).append(spec)
    return [(name, out[name]) for name in order if out.get(name)]
