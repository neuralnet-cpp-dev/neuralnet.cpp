"""
train_pkg.py - 训练包（配置 + 数据）制作与按超参训练

用于在不同设备上便捷地进行训练/测试对比：

  1. 一个 JSON 配置（超参 + 数据路径）即可描述一次训练
  2. `pack` 命令把配置 + 训练集（文件或目录）打包成单个压缩文件
  3. 把压缩包拷到其他设备，`train` 命令自动解包并调用 cli_controllers 训练

包格式（外层压缩算法）：
  - 默认 gzip  (`.nnpkg` = tar.gz)：仅用 Python 标准库 tarfile，全平台通用，
    对文本语料压缩率高（通常 3~5x），任何工具都能打开
  - 可选 zstd (`.nnpkg.zst` 内容仍为 tar，外层 zstd)：需 `pip install zstandard`，
    压缩/解压更快、比率与 gzip 相当，适合超大语料；未安装时自动回退 gzip

包内结构：
  run.nnpkg
  ├── manifest.json      # 超参、任务类型、数据元信息、sha256 校验和
  └── data/              # 训练数据（文件或目录树）
      └── train/...      # GPT = 单个 .nndataset（词表/掩码/test 子集随数据集，
                         #  由 dataset_gen 生成）；MNIST = 数据集目录

用法：
  # 生成配置模板
  python train_pkg.py new --task gpt -o runs/gpt.json
  python train_pkg.py new --task mnist -o runs/mnist.json

  # 打包（配置 + 训练集 -> 单个压缩包）
  python train_pkg.py pack runs/gpt.json -o runs/gpt.nnpkg
  python train_pkg.py pack runs/gpt.json -o runs/gpt.nnpkg --compress zstd

  # 查看包内容
  python train_pkg.py info runs/gpt.nnpkg

  # 解包查看
  python train_pkg.py extract runs/gpt.nnpkg -o runs/gpt_extract

  # 训练：直接喂配置（本机）或压缩包（跨设备，自动解包并校验）
  python train_pkg.py train runs/gpt.json
  python train_pkg.py train runs/gpt.nnpkg --device gpu
  python train_pkg.py train runs/gpt.nnpkg --workdir runs/gpt_work --save runs/gpt.bin
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import ntpath
import stat
import sys
import tarfile
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

# cli_controllers 与本模块同目录
from cli_controllers import (
    MnistTrainController,
    GptTrainController,
    Metric,
)

# ── 可选 zstd ──────────────────────────────────────────────────────
try:
    import zstandard as _zstd
    HAVE_ZSTD = True
except ImportError:  # pragma: no cover - 依赖缺失时的回退路径
    _zstd = None
    HAVE_ZSTD = False

FORMAT_VERSION = 1
PKG_EXT = ".nnpkg"
MANIFEST_NAME = "manifest.json"

_GZIP_MAGIC = b"\x1f\x8b"
_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"

SUPPORTED_TASKS = ("gpt", "mnist")
SUPPORTED_COMPRESS = ("gzip", "zstd")

# 每种任务：数据 role -> 传给控制器的参数名
# GPT 只有一个数据角色（.nndataset 自带词表/掩码/test 子集，19 号设计）
TASK_DATA_ROLE_TO_ARG = {
    "gpt": {"train": "text_file"},
    "mnist": {"train": "dataset"},
}


# ═══════════════════════════════════════════════════════════════════
#  基础工具
# ═══════════════════════════════════════════════════════════════════

def sha256_file(path: Path) -> str:
    """计算文件 sha256（分块读取，适配超大文件）"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _detect_compress(path: Path) -> str:
    """按魔数检测外层压缩算法"""
    with open(path, "rb") as f:
        head = f.read(4)
    if head[:4] == _ZSTD_MAGIC:
        return "zstd"
    if head[:2] == _GZIP_MAGIC:
        return "gzip"
    return "gzip"  # 兜底


@contextmanager
def _tar_write(path: Path, compress: str) -> Iterator[tarfile.TarFile]:
    """按压缩算法打开 tar 写句柄"""
    compress = compress or "gzip"
    if compress not in SUPPORTED_COMPRESS:
        raise ValueError(f"不支持的压缩算法: {compress}，可选: {SUPPORTED_COMPRESS}")
    if compress == "zstd":
        if not HAVE_ZSTD:
            raise RuntimeError("zstd 需要 `pip install zstandard`，或改用 --compress gzip")
        with open(path, "wb") as f:
            cctx = _zstd.ZstdCompressor(level=3)
            with cctx.stream_writer(f) as w:
                with tarfile.open(fileobj=w, mode="w") as tar:
                    yield tar
    else:
        with tarfile.open(path, "w:gz") as tar:
            yield tar


@contextmanager
def _tar_read(path: Path) -> Iterator[tarfile.TarFile]:
    """自动识别压缩算法打开 tar 读句柄（上下文管理器，确保底层文件被关闭）"""
    compress = _detect_compress(path)
    if compress == "zstd":
        if not HAVE_ZSTD:
            raise RuntimeError("解压 zstd 包需要 `pip install zstandard`")
        raw = open(path, "rb")
        try:
            dctx = _zstd.ZstdDecompressor()
            with tarfile.open(fileobj=dctx.stream_reader(raw), mode="r|") as tar:
                yield tar
        finally:
            raw.close()
    else:
        with tarfile.open(path, "r:gz") as tar:
            yield tar


def _is_link(path: Path) -> bool:
    """拒绝符号链接及 Windows junction / reparse point。"""
    try:
        st = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISLNK(st.st_mode) or bool(
        getattr(st, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    )


def _member_path(root: Path, name: str) -> Path:
    """统一约束 tar 成员名与 manifest 中的数据路径。"""
    if not isinstance(name, str) or not name or "\\" in name or ":" in name:
        raise ValueError(f"包内含不安全路径: {name!r}")
    rel = PurePosixPath(name)
    if rel.is_absolute() or PureWindowsPath(name).drive or not rel.parts or ".." in rel.parts:
        raise ValueError(f"包内含不安全路径: {name!r}")
    dest = root
    for part in rel.parts:
        # Windows 设备名、尾随点/空格会绕开普通目录语义或形成路径别名。
        if (ntpath.isreserved(part) if hasattr(ntpath, "isreserved") else
                PureWindowsPath(part).is_reserved()) or part.endswith((".", " ")):
            raise ValueError(f"包内含不安全路径: {name!r}")
        dest = dest / part
        if _is_link(dest):
            raise ValueError(f"解包目录含链接或重解析点: {dest}")
    if root not in dest.resolve().parents:
        raise ValueError(f"包内路径逃逸出目录: {name!r}")
    return dest


def _safe_extract(tar: tarfile.TarFile, out_dir: Path) -> None:
    """仅解包普通文件与目录；不覆盖已有文件，兼容流式 tar。"""
    root = out_dir.resolve()
    for member in tar:
        dest = _member_path(root, member.name)
        if member.isdir():
            dest.mkdir(parents=True, exist_ok=True)
        elif member.isfile():
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as src, dest.open("xb") as dst:
                for chunk in iter(lambda: src.read(1 << 20), b""):
                    dst.write(chunk)
        else:
            raise ValueError(f"训练包不支持链接或特殊文件: {member.name!r}")


def _directory_files(root: Path) -> List[Path]:
    files = []
    for path in root.rglob("*"):
        if _is_link(path):
            raise ValueError(f"训练包数据目录含链接或重解析点: {path}")
        if path.is_file():
            files.append(path)
        elif not path.is_dir():
            raise ValueError(f"训练包数据目录含特殊文件: {path}")
    return sorted(files, key=lambda p: p.relative_to(root).as_posix())


def _directory_manifest(root: Path, files: List[Path]) -> List[Dict[str, Any]]:
    return [{"path": p.relative_to(root).as_posix(), "size": p.stat().st_size,
             "sha256": sha256_file(p)} for p in files]


def _data_paths(manifest: Dict[str, Any], root: Path) -> Dict[str, str]:
    task = validate_config(manifest, need_data=False)
    package = manifest.get("package")
    entries = package.get("data") if isinstance(package, dict) else None
    if not isinstance(entries, list):
        raise ValueError("训练包缺少数据清单")
    data_map: Dict[str, str] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("训练包数据清单条目无效")
        role, kind, size = entry.get("role"), entry.get("kind"), entry.get("size")
        if (not isinstance(role, str) or role not in TASK_DATA_ROLE_TO_ARG[task] or
                role in data_map or not isinstance(size, int) or size < 0):
            raise ValueError(f"训练包数据清单条目无效: {entry!r}")
        path = _member_path(root, entry.get("archive"))
        if kind == "file":
            valid = path.is_file() and path.stat().st_size == size
            if valid and entry.get("sha256"):
                valid = sha256_file(path) == entry["sha256"]
        elif kind == "dir":
            valid = path.is_dir()
            if valid:
                files = _directory_files(path)
                valid = sum(f.stat().st_size for f in files) == size
                # 老包只有目录总大小；新包精确检查成员名、尺寸与内容。
                if valid and "files" in entry:
                    valid = _directory_manifest(path, files) == entry["files"]
        else:
            raise ValueError(f"训练包含未知数据类型: {kind!r}")
        if not valid:
            raise ValueError(f"训练包数据缺失或校验不符: {path}；请使用新的空工作目录重新解包")
        data_map[role] = str(path)
    if set(data_map) != set(TASK_DATA_ROLE_TO_ARG[task]):
        raise ValueError("训练包缺少任务所需的数据角色")
    return data_map


# ═══════════════════════════════════════════════════════════════════
#  配置读写 / 校验
# ═══════════════════════════════════════════════════════════════════

def load_config(config_path: Path) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"配置 {config_path} 顶层必须是 JSON 对象")
    return cfg


def validate_config(cfg: Dict[str, Any], need_data: bool = True) -> str:
    """校验配置，返回任务类型；数据缺失时抛错"""
    task = cfg.get("task")
    if task not in SUPPORTED_TASKS:
        raise ValueError(f"config.task 必须为 {SUPPORTED_TASKS} 之一，当前: {task!r}")
    if cfg.get("format_version", FORMAT_VERSION) != FORMAT_VERSION:
        raise ValueError(f"不支持的 format_version: {cfg.get('format_version')}")
    if need_data:
        data = cfg.get("data")
        if not isinstance(data, dict) or not data.get("train"):
            raise ValueError("config.data 缺少必填的 train 字段")
    hyper = cfg.get("hyperparameters")
    if not isinstance(hyper, dict):
        raise ValueError("config.hyperparameters 必须为 JSON 对象")
    return task


def make_template(task: str, name: str = "run") -> Dict[str, Any]:
    """生成一份可编辑的配置模板"""
    if task == "gpt":
        return {
            "format_version": FORMAT_VERSION,
            "name": name,
            "task": "gpt",
            "device": "cpu",
            "data": {
                "train": "datasets/tinystories_20k.nndataset",
            },
            "hyperparameters": {
                "epochs": 10,
                "lr": 0.001,
                "batch_size": 4,
                "accum_steps": 1,
                "seq_len": 256,
                "stride": 0,
                "optimizer": "adam",
                "weight_decay": 0.01,
                "d_model": 256,
                "num_heads": 4,
                "num_layers": 4,
                "d_ff": 1024,
                "positional_encoding": "learned",
                "activation": "gelu",
                "norm": "layernorm",
                "log_interval": 50,
                "save_interval": 100,
                "lr_schedule": "fixed",
            },
        }
    elif task == "mnist":
        return {
            "format_version": FORMAT_VERSION,
            "name": name,
            "task": "mnist",
            "device": "cpu",
            "data": {"train": "datasets/mnist_data"},
            "hyperparameters": {
                "arch": "transformer",
                "epochs": 10,
                "lr": 0.001,
                "batch_size": 32,
                "optimizer": "adam",
                "weight_decay": 0.0,
                "d_model": 128,
                "num_heads": 4,
                "num_layers": 4,
                "d_ff": 512,
                "eval_samples": 100,
                "norm": "layernorm",
                "lr_schedule": "fixed",
            },
        }
    raise ValueError(f"未知任务: {task}")


# ═══════════════════════════════════════════════════════════════════
#  打包
# ═══════════════════════════════════════════════════════════════════

def _resolve_data_path(rel_or_abs: str, base_dir: Path) -> Path:
    """把配置里的数据路径解析为绝对路径（相对配置目录解析）"""
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    return (base_dir / p).resolve()


def pack(config_src: Any, out_path: str | Path, *,
         compress: str = "gzip",
         base_dir: Optional[Path] = None) -> Dict[str, Any]:
    """
    把配置 + 训练数据打包成单个压缩文件。

    Args:
        config_src: 配置字典，或配置 json 文件路径
        out_path:   输出包路径（.nnpkg）
        compress:   外层压缩算法: gzip（默认）/ zstd
        base_dir:   相对数据路径的解析基准（dict 配置时必传；文件配置默认用其所在目录）

    Returns:
        manifest（写入包内的 manifest.json 内容）
    """
    if isinstance(config_src, (str, Path)):
        cfg_path = Path(config_src)
        cfg = load_config(cfg_path)
        base_dir = base_dir or cfg_path.parent
    elif isinstance(config_src, dict):
        cfg = dict(config_src)
        base_dir = base_dir or Path.cwd()
    else:
        raise TypeError("config_src 必须是配置路径或配置字典")

    validate_config(cfg)
    task = cfg["task"]
    data_cfg = cfg.get("data") or {}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ── 收集待打包数据 ──────────────────────────────────────────
    entries: List[Dict[str, Any]] = []
    for role in TASK_DATA_ROLE_TO_ARG[task]:
        raw = data_cfg.get(role)
        if not raw:
            continue
        src = _resolve_data_path(str(raw), base_dir)
        if not src.exists():
            raise FileNotFoundError(f"打包数据不存在: {src}（来自 data.{role}）")

        if src.is_dir():
            files = _directory_files(src)
            kind, arc, size = "dir", f"data/{role}", sum(p.stat().st_size for p in files)
        else:
            kind, arc, size = "file", f"data/{role}/{src.name}", src.stat().st_size

        entries.append({
            "role": role, "kind": kind, "archive": arc,
            "original": str(raw), "size": size,
            "sha256": None if src.is_dir() else sha256_file(src),
        })
        if kind == "dir":
            entries[-1]["files"] = _directory_manifest(src, files)

    if not entries:
        raise ValueError("没有可打包的数据，请先填写 config.data.train")

    manifest: Dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "name": cfg.get("name", "run"),
        "task": task,
        "device": cfg.get("device", "cpu"),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "package": {"compress": compress, "data": entries},
        "hyperparameters": cfg.get("hyperparameters", {}),
    }

    # ── 写入压缩包 ──────────────────────────────────────────────
    with _tar_write(out_path, compress) as tar:
        # 先写 manifest，便于查看
        manifest_bytes = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
        info = tarfile.TarInfo(MANIFEST_NAME)
        info.size = len(manifest_bytes)
        info.mtime = int(time.time())
        tar.addfile(info, io.BytesIO(manifest_bytes))

        for e in entries:
            src = _resolve_data_path(e["original"], base_dir)
            tar.add(str(src), arcname=e["archive"], recursive=True)

    return manifest


# ═══════════════════════════════════════════════════════════════════
#  查看 / 解包
# ═══════════════════════════════════════════════════════════════════

def read_manifest(pkg_path: Path) -> Dict[str, Any]:
    """读取包内 manifest.json（不整体解包）"""
    with _tar_read(pkg_path) as tar:
        for member in tar:
            if member.name == MANIFEST_NAME and member.isfile():
                with tar.extractfile(member) as raw:
                    manifest = json.loads(raw.read().decode("utf-8"))
                if not isinstance(manifest, dict):
                    raise ValueError("训练包 manifest.json 必须为对象")
                return manifest
    raise ValueError("训练包缺少 manifest.json")


def list_package(pkg_path: Path) -> List[Dict[str, Any]]:
    """列出包内所有文件（名称 + 解压后大小）"""
    with _tar_read(pkg_path) as tar:
        return [{"name": m.name, "size": m.size} for m in tar.getmembers() if m.isfile()]


def _extract_verified(pkg_path: Path, out_dir: Path, manifest: Dict[str, Any]) -> Dict[str, str]:
    """校验暂存内容后再发布目录，返回最终数据路径（不重复读取大数据哈希）。"""
    out_dir = out_dir.absolute()
    if _is_link(out_dir) or (out_dir.exists() and
                            (not out_dir.is_dir() or any(out_dir.iterdir()))):
        raise ValueError(f"解包目标必须是新目录或空目录: {out_dir}")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    # 只清理本次私有暂存目录；失败不触碰调用者原目录。
    with tempfile.TemporaryDirectory(prefix=".nnpkg-", dir=out_dir.parent) as tmp:
        stage = Path(tmp) / "payload"
        stage.mkdir()
        with _tar_read(pkg_path) as tar:
            _safe_extract(tar, stage)
        if load_config(stage / MANIFEST_NAME) != manifest:
            raise ValueError("解包清单与包内清单不一致")
        staged_paths = _data_paths(manifest, stage.resolve())
        relative_paths = {r: Path(p).relative_to(stage.resolve()) for r, p in staged_paths.items()}
        if _is_link(out_dir):
            raise ValueError(f"解包目标变为链接: {out_dir}")
        if out_dir.exists():
            out_dir.rmdir()  # 只能移除空目录；并发新增文件会使操作失败。
        stage.rename(out_dir)
        return {r: str(out_dir.resolve() / p) for r, p in relative_paths.items()}


def extract(pkg_path: Path, out_dir: str | Path) -> Path:
    """解包到一个新目录或空目录并返回包路径。"""
    pkg_path = Path(pkg_path)
    _extract_verified(pkg_path, Path(out_dir), read_manifest(pkg_path))
    return pkg_path


def info_text(pkg_path: Path) -> str:
    """生成人类可读的包信息文本"""
    pkg_path = Path(pkg_path)
    manifest = read_manifest(pkg_path)
    total = pkg_path.stat().st_size
    lines = [
        f"训练包: {pkg_path}",
        f"  名称: {manifest.get('name')}",
        f"  任务: {manifest.get('task')}",
        f"  设备: {manifest.get('device')}",
        f"  创建: {manifest.get('created_at')}",
        f"  压缩: {manifest.get('package', {}).get('compress')}",
        f"  包大小: {total:,} bytes",
        "",
        "数据文件:",
    ]
    for e in manifest.get("package", {}).get("data", []):
        chk = f"  sha256={e['sha256'][:12]}…" if e.get("sha256") else ""
        lines.append(f"  [{e['role']}] {e['archive']} ({e['size']:,} bytes){chk}")
    lines.append("")
    lines.append("超参数:")
    for k, v in manifest.get("hyperparameters", {}).items():
        lines.append(f"  {k}: {v}")
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════
#  训练
# ═══════════════════════════════════════════════════════════════════

def _resolve_workdir(pkg_path: Path) -> Path:
    """默认解包工作目录：<包路径>.d"""
    return Path(str(pkg_path) + ".d")


def prepare(config_src: Any, *,
            workdir: Optional[str | Path] = None,
            base_dir: Optional[Path] = None) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """
    把输入（配置 json 或 .nnpkg）解析为 (manifest, data_path_map)。

    data_path_map: role -> 本地绝对路径（包时指向解包目录，配置时指向原路径）
    """
    src = Path(config_src) if isinstance(config_src, (str, Path)) else None

    if src is not None and src.suffix == PKG_EXT:
        pkg = src
        wd = (Path(workdir) if workdir else _resolve_workdir(pkg)).absolute()
        manifest = read_manifest(pkg)
        if _is_link(wd) or (wd.exists() and not wd.is_dir()):
            raise ValueError(f"训练包工作目录必须是实体目录: {wd}")
        if wd.exists() and any(wd.iterdir()):
            # 已有目录归调用者所有；清单与数据均匹配才允许复用。
            wd_manifest = wd / MANIFEST_NAME
            if (_is_link(wd_manifest) or not wd_manifest.is_file() or
                    load_config(wd_manifest) != manifest):
                raise ValueError(f"非空训练包工作目录的清单不匹配: {wd}；请指定新的空目录")
            return manifest, _data_paths(manifest, wd.resolve())
        print(f"[train_pkg] 解包 {pkg} -> {wd}")
        return manifest, _extract_verified(pkg, wd, manifest)

    # 普通配置
    cfg_path = Path(config_src)
    cfg = load_config(cfg_path)
    task = validate_config(cfg)
    base = base_dir or cfg_path.parent
    data_map: Dict[str, str] = {}
    for role in TASK_DATA_ROLE_TO_ARG[task]:
        raw = (cfg.get("data") or {}).get(role)
        if raw:
            data_map[role] = str(_resolve_data_path(str(raw), base))
    return cfg, data_map


def train(config_src: Any, *,
          device: Optional[str] = None,
          workdir: Optional[str | Path] = None,
          save: Optional[str] = None,
          output_callback: Optional[Callable[[str], None]] = None,
          error_callback: Optional[Callable[[str], None]] = None,
          metric_callback: Optional[Callable[[Metric], None]] = None,
          completion_callback: Optional[Callable[[int], None]] = None) -> int:
    """
    按配置/包中的超参执行训练（通过 cli_controllers 调用 CLI）。

    Returns: 进程退出码
    """
    manifest, data_map = prepare(config_src, workdir=workdir)
    task = manifest["task"]
    hyper = dict(manifest.get("hyperparameters") or {})

    # 1) 数据路径 -> 控制器参数
    role_map = TASK_DATA_ROLE_TO_ARG[task]
    for role, arg in role_map.items():
        local = data_map.get(role)
        if local:
            hyper[arg] = local

    # 2) 设备覆盖（CLI 优先，其次配置 device）
    #    本项目后端仅 CPU / Vulkan，**不支持 CUDA**（AGENTS §2）。
    dev = device or manifest.get("device") or "cpu"
    hyper.pop("gpu", None)
    hyper.pop("cuda", None)   # 兼容旧包：忽略历史 cuda 字段
    if dev == "gpu":
        hyper["gpu"] = True
    elif dev != "cpu":
        raise ValueError(f"未知设备: {dev}，可选 cpu/gpu")

    # 3) 保存路径覆盖
    if save:
        hyper["save"] = save

    # 4) 组装控制器
    controller: Any
    if task == "gpt":
        controller = GptTrainController()
    elif task == "mnist":
        controller = MnistTrainController()
    else:
        raise ValueError(f"未知任务: {task}")

    controller.set_output_callback(output_callback or (lambda line: print(line)))
    if error_callback:
        controller.set_error_callback(error_callback)
    if metric_callback:
        controller.set_metric_callback(metric_callback)
    if completion_callback:
        controller.set_completion_callback(completion_callback)

    print(f"[train_pkg] 任务={task} 设备={dev} 参数={json.dumps(hyper, ensure_ascii=False)}")
    return controller.run(**hyper)


# ═══════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════

def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--device", choices=["cpu", "gpu"],
                   help="覆盖训练设备（默认用配置里的 device；后端仅 CPU / Vulkan）")
    p.add_argument("--workdir", help="解包/工作目录（默认 <包路径>.d）")
    p.add_argument("--save", help="覆盖模型保存路径")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="train_pkg.py",
        description="训练包（配置+数据）制作与按超参训练",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("用法：")[-1].split("══")[0],
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_new = sub.add_parser("new", help="生成配置模板")
    p_new.add_argument("--task", choices=SUPPORTED_TASKS, required=True)
    p_new.add_argument("-o", "--output", default="train_config.json")
    p_new.add_argument("--name", default="run")

    p_pack = sub.add_parser("pack", help="把配置+数据打包成压缩包")
    p_pack.add_argument("config", help="配置文件路径")
    p_pack.add_argument("-o", "--output", help=f"输出包路径（默认 <config>.{PKG_EXT}）")
    p_pack.add_argument("--compress", choices=SUPPORTED_COMPRESS, default="gzip",
                        help="外层压缩算法（默认 gzip，可选 zstd）")

    p_info = sub.add_parser("info", help="查看压缩包内容")
    p_info.add_argument("pkg", help=f"{PKG_EXT} 包路径")
    p_info.add_argument("--list", action="store_true", help="列出所有文件")

    p_extract = sub.add_parser("extract", help="解包到目录")
    p_extract.add_argument("pkg", help=f"{PKG_EXT} 包路径")
    p_extract.add_argument("-o", "--output", help="输出目录")

    p_train = sub.add_parser("train", help="按配置/包中的超参训练")
    p_train.add_argument("config", help="配置文件 或 打包文件(.nnpkg)")
    _add_common(p_train)

    args = ap.parse_args(argv)

    try:
        if args.cmd == "new":
            cfg = make_template(args.task, args.name)
            out = Path(args.output)
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w", encoding="utf-8") as f:
                json.dump(cfg, f, ensure_ascii=False, indent=2)
            print(f"已生成模板: {out}")
            print("编辑其中的 data / hyperparameters 后执行:")
            print(f"  python train_pkg.py pack {out}")

        elif args.cmd == "pack":
            cfg_path = Path(args.config)
            out = Path(args.output) if args.output else cfg_path.with_suffix(PKG_EXT)
            manifest = pack(cfg_path, out, compress=args.compress)
            print(f"打包完成: {out}")
            print(f"  任务: {manifest['task']}  数据: {len(manifest['package']['data'])} 个  "
                  f"压缩: {manifest['package']['compress']}")
            print(f"  包大小: {out.stat().st_size:,} bytes")
            print("在目标设备上执行:")
            print(f"  python train_pkg.py train {out}")

        elif args.cmd == "info":
            pkg = Path(args.pkg)
            if args.list:
                for m in list_package(pkg):
                    print(f"{m['name']:40s} {m['size']:,} bytes")
            else:
                print(info_text(pkg))

        elif args.cmd == "extract":
            pkg = Path(args.pkg)
            out = Path(args.output) if args.output else Path(str(pkg) + "_extract")
            extract(pkg, out)
            print(f"已解包: {pkg} -> {out}")

        elif args.cmd == "train":
            code = train(args.config, device=args.device,
                         workdir=args.workdir, save=args.save)
            print(f"[train_pkg] 训练结束，退出码: {code}")
            return code

        return 0
    except (ValueError, OSError, RuntimeError, tarfile.TarError) as e:
        print(f"[错误] {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
