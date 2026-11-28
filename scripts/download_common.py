#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""预训练语料下载的共用管线（clean / 英文兜底 / 格式化 / 流式写出）。

`download_fineweb.py` / `download_openwebtext.py` / `download_fineweb_edu.py` /
`download_pretrain.py` 的"streaming 遍历 → 清洗 → 长度/语言/edu_score 过滤 →
按目标字节截停 → 进度与汇总"是同一段逻辑：四个入口脚本只保留各自的参数面与
数据集配置，管线在这里单一实现。

项目训练格式（参考 src/text_train.cpp 的滑动窗口）：
  - 每行 = 一个完整文档（行长不限），行内不含换行符
  - 训练端把每行编码为 [BOS]+tokens+[EOS] 后拼成连续 token 流再按 seq_len
    切窗，因此超长文档无需截断、短文档也会被窗口拼接利用
  - streaming 模式不整包下载，只按需拉取 parquet 分片

输出目录统一为仓库根的 `datasets/`（与 GUI 的 DATASETS_DIR、train_pkg 模板
引用的是同一个目录），各脚本的 `--output` 可覆盖。
"""
import os
import re
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
OUT_DIR = os.path.join(REPO_ROOT, "datasets")

# 触发进度打印的间隔（字节数）
PROGRESS_INTERVAL_BYTES = 5 * 1024 * 1024

# 简单的清洗：去 HTML 残留、合并空白、去掉换行（项目要求每行一个文档）
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_WS_RE = re.compile(r"\s+")


def clean_doc(text: str) -> str:
    """清洗一个文档：去 HTML 标签、压缩空白（含换行）、去首尾空白。"""
    if not text:
        return ""
    text = _HTML_TAG_RE.sub(" ", text)
    return _MULTI_WS_RE.sub(" ", text).strip()


def is_english_doc(text: str) -> bool:
    """兜底判英文：要求 ASCII 字母占全部字母 >= 60%。

    用于"英文为主"的数据集（fineweb / openwebtext，创建时已做过语言过滤），
    只为拦住偶发混入；全英文数据集（fineweb_edu）不用。这是启发式而非严格
    语言检测器——法/德/西等拉丁字母语言无法与英文区分。
    """
    if not text:
        return False
    letters = sum(1 for c in text if c.isalpha())
    if letters == 0:
        return False
    ascii_letters = sum(1 for c in text if ("a" <= c.lower() <= "z"))
    return ascii_letters / letters >= 0.6


def fmt_size(n: float) -> str:
    """字节数 → 人类可读（B/KB/MB/GB/TB）。"""
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def target_bytes_from_mb(target_mb: int) -> int:
    """MB → 字节；0 保留为 0（= 不限体积）。"""
    return target_mb * 1024 * 1024


def size_suffix(target_mb: int) -> str:
    """默认输出文件名里的体积后缀（不限体积时为 full）。"""
    return f"{target_mb}mb" if target_mb > 0 else "full"


def default_out_path(filename: str) -> str:
    """默认输出路径（仓库根 datasets/ 下）。"""
    return os.path.join(OUT_DIR, filename)


def open_dataset(dataset_id: str, subset=None, fallback_id=None):
    """以 streaming 模式加载数据集。

    `subset` 为 None 表示无子集数据集；给出 `fallback_id` 时，无子集数据集
    主 ID 加载失败会再试一次备选 ID（HF 上同一数据集的多个镜像）。
    """
    try:
        from datasets import load_dataset
    except ImportError:
        print("需要安装 datasets 库: pip install datasets", file=sys.stderr)
        sys.exit(1)

    if subset is not None:
        return load_dataset(dataset_id, subset, split="train", streaming=True)
    if fallback_id is None:
        return load_dataset(dataset_id, split="train", streaming=True)

    try:
        return load_dataset(dataset_id, split="train", streaming=True)
    except Exception as e:
        print(f"加载 {dataset_id} 失败: {e}", file=sys.stderr)
    print(f"尝试使用备选 ID '{fallback_id}'...", file=sys.stderr)
    try:
        return load_dataset(fallback_id, split="train", streaming=True)
    except Exception as e2:
        print(f"备选数据集也失败: {e2}", file=sys.stderr)
        sys.exit(1)


def write_stream(
    ds,
    out_path: str,
    *,
    min_len: int,
    max_len=None,
    english_filter: bool = False,
    has_edu_score: bool = False,
    min_edu_score: float = 0.0,
    target_bytes: int = 0,
) -> None:
    """遍历 streaming 数据集，清洗+过滤后逐行写出，达到目标体积即停。

    Args:
        ds:             streaming 数据集（`open_dataset` 的返回值）
        out_path:       输出文件路径（父目录自动创建）
        min_len:        最短字符数（更短视为噪声丢弃）
        max_len:        最长字符数（None = 不设上限；超长文档交给训练端切窗）
        english_filter: 是否做英文兜底过滤（全英文数据集关掉）
        has_edu_score:  数据集是否带 edu_score（`score` 字段，0-5 分）
        min_edu_score:  edu_score 下限；<= 0 表示不过滤
        target_bytes:   目标体积；0 表示不限（遍历整个子集）
    """
    unlimited = target_bytes == 0

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    written = 0
    skipped_short = 0
    skipped_long = 0
    skipped_lang = 0
    skipped_low_score = 0
    score_sum = 0.0
    bytes_written = 0
    last_progress = 0

    # newline="\n" 强制 LF：text_train 的 getline 虽已 trim \r，保持 LF 更通用
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for sample in ds:
            cleaned = clean_doc(sample.get("text", "") or "")

            if len(cleaned) < min_len:
                skipped_short += 1
                continue
            if max_len is not None and len(cleaned) > max_len:
                skipped_long += 1
                continue

            if english_filter and not is_english_doc(cleaned):
                skipped_lang += 1
                continue

            edu_score = sample.get("score") if has_edu_score else None
            if has_edu_score and min_edu_score > 0:
                if edu_score is None or edu_score < min_edu_score:
                    skipped_low_score += 1
                    continue

            line = cleaned + "\n"
            f.write(line)
            written += 1
            if edu_score is not None:
                score_sum += edu_score
            bytes_written += len(line.encode("utf-8"))

            if bytes_written - last_progress >= PROGRESS_INTERVAL_BYTES:
                skips = f"skipped(short={skipped_short},long={skipped_long}"
                if english_filter:
                    skips += f",lang={skipped_lang}"
                if has_edu_score:
                    skips += f",low_score={skipped_low_score}"
                skips += ")"
                extra = ""
                if has_edu_score and written:
                    extra = f"  avg_edu={score_sum / written:.2f}"
                print(
                    f"  docs={written:,}  "
                    f"size={fmt_size(bytes_written)}  "
                    f"{skips}{extra}"
                )
                last_progress = bytes_written

            if not unlimited and bytes_written >= target_bytes:
                break

    print()
    print(f"完成:")
    print(f"  写入文档数    : {written:,}")
    print(f"  跳过(过短)    : {skipped_short:,}")
    if max_len is not None:
        print(f"  跳过(过长)    : {skipped_long:,}")
    if english_filter:
        print(f"  跳过(非英文)  : {skipped_lang:,}")
    if has_edu_score:
        print(f"  跳过(分数过低) : {skipped_low_score:,}")
        if written:
            print(f"  平均 edu_score: {score_sum / written:.2f}")
    print(f"  实际大小      : {fmt_size(os.path.getsize(out_path))}")
    print(f"  输出文件      : {out_path}")
