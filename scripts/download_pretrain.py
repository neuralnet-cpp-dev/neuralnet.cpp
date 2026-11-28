"""下载 HuggingFace 英文预训练语料并转为项目预训练格式（统一入口）。

三个数据集各有独立的薄入口（`download_fineweb.py` / `download_openwebtext.py` /
`download_fineweb_edu.py`），本脚本用同一个参数面把它们收进一条命令：

  openwebtext  : Reddit 高赞链接抓取的网页文本（英文为主，Skylion007/openwebtext）
  fineweb      : HF 英文网页预训练语料（HuggingFaceFW/fineweb，
                 子集 sample-10BT / sample-100BT / CC-MAIN-*）
  fineweb_edu  : FineWeb 教育模型打分的教育类子语料（HuggingFaceFW/fineweb-edu，
                 每条带 edu_score 0-5 分，整个数据集全英文，
                 子集 sample-10BT / sample-100BT / sample-350BT / CC-MAIN-*）

项目训练格式（参考 src/text_train.cpp，滑动窗口）：
  - 每行 = 一个完整文档（行长不限），行内不含换行符
  - 纯文本模式（无对话标记），所有位置参与 loss
  - 训练端每行 [BOS]+tokens+[EOS] 后拼成连续 token 流，再按 seq_len 切窗
    ⇒ 超长文档无需截断，短文档也会被窗口拼接利用

管线本体（清洗/语言与长度过滤/流式写出）在 `download_common.py`，本文件只
声明三个数据集各自的配置与参数面。--target_mb 0 表示不限体积，遍历整个子集。
streaming 模式不整包下载，只按需拉取 parquet 分片。

用法:
  python scripts/download_pretrain.py fineweb_edu
  python scripts/download_pretrain.py fineweb --subset sample-100BT --target_mb 200
  python scripts/download_pretrain.py openwebtext --min_len 512 --max_len 50000
  python scripts/download_pretrain.py fineweb_edu --min_edu_score 3.5
  python scripts/download_pretrain.py fineweb_edu --min_edu_score 0   # 不做教育分数过滤
  python scripts/download_pretrain.py fineweb --target_mb 0           # 不限体积, 遍历整个子集

依赖: pip install datasets
"""
import argparse
import sys

from download_common import (
    default_out_path,
    fmt_size,
    open_dataset,
    size_suffix,
    target_bytes_from_mb,
    write_stream,
)

# 各数据集配置：
#   hf_id          : HuggingFace 数据集 ID
#   fallback_hf_id : 备选数据集 ID（无子集数据集加载失败时尝试）
#   default_subset : 默认子集（None 表示无子集）
#   english_filter : 是否做英文兜底过滤（全英文数据集关掉）
#   has_edu_score  : 是否带 edu_score（score 字段，0-5 分）
DATASETS = {
    "openwebtext": {
        "hf_id": "Skylion007/openwebtext",
        "fallback_hf_id": "openwebtext",
        "default_subset": None,
        "english_filter": True,
        "has_edu_score": False,
    },
    "fineweb": {
        "hf_id": "HuggingFaceFW/fineweb",
        "default_subset": "sample-10BT",
        "english_filter": True,
        "has_edu_score": False,
    },
    "fineweb_edu": {
        "hf_id": "HuggingFaceFW/fineweb-edu",
        "default_subset": "sample-10BT",
        "english_filter": False,  # 全英文数据集（language=en），无需语言过滤
        "has_edu_score": True,
    },
}

# 默认目标体积（MB）；0 表示不限，遍历整个子集
DEFAULT_TARGET_MB = 100

# 文档长度限制（字符数）：过短视为噪声丢弃
# 超长文档不设截断——训练端滑动窗口会自动切分；max_len 仅作防御性上限
DEFAULT_MIN_LEN = 256
DEFAULT_MAX_LEN = 100000

# fineweb_edu 的 edu_score 默认阈值（0-5 分，论文推荐用法是 >= 3）；0 关闭过滤
DEFAULT_MIN_EDU_SCORE = 3.0


def download(
    dataset_key: str,
    subset,
    target_bytes: int,
    min_edu_score: float,
    min_len: int,
    max_len: int,
    out_path: str,
) -> None:
    cfg = DATASETS[dataset_key]

    print(f"Dataset        : {cfg['hf_id']}" + (f"  subset: {subset}" if subset else ""))
    if cfg["has_edu_score"]:
        print(f"edu_score 过滤 : >= {min_edu_score}"
              if min_edu_score > 0 else "edu_score 过滤 : 关闭")
    print(f"Length filter  : {min_len} - {max_len} chars")
    print(f"Target size    : "
          f"{'不限（整个子集）' if target_bytes == 0 else fmt_size(target_bytes)}")
    print(f"Output file    : {out_path}")
    print(f"Streaming ...  : 启动（首次拉取分片可能稍慢）")

    ds = open_dataset(cfg["hf_id"], subset, fallback_id=cfg.get("fallback_hf_id"))
    write_stream(
        ds, out_path,
        min_len=min_len, max_len=max_len,
        english_filter=cfg["english_filter"],
        has_edu_score=cfg["has_edu_score"],
        min_edu_score=min_edu_score,
        target_bytes=target_bytes,
    )


def main():
    parser = argparse.ArgumentParser(
        description="下载 HuggingFace 英文预训练语料（项目格式：每行一个文档）"
    )
    parser.add_argument(
        "dataset",
        choices=list(DATASETS),
        help="数据集: openwebtext / fineweb / fineweb_edu",
    )
    parser.add_argument(
        "--subset",
        default=None,
        help="子集名 (fineweb / fineweb_edu 默认: sample-10BT；openwebtext 无子集)",
    )
    parser.add_argument(
        "--target_mb",
        type=int,
        default=DEFAULT_TARGET_MB,
        help=f"目标体积(MB), 达到即停止 (默认: {DEFAULT_TARGET_MB}; 0 = 不限, 遍历整个子集)",
    )
    parser.add_argument(
        "--min_len",
        type=int,
        default=DEFAULT_MIN_LEN,
        help=f"最小字符数 (默认: {DEFAULT_MIN_LEN})",
    )
    parser.add_argument(
        "--max_len",
        type=int,
        default=DEFAULT_MAX_LEN,
        help=f"最大字符数 (默认: {DEFAULT_MAX_LEN})",
    )
    parser.add_argument(
        "--min_edu_score",
        type=float,
        default=None,
        help=f"fineweb_edu 的 edu_score 下限 0-5 (默认: {DEFAULT_MIN_EDU_SCORE}; "
        "设 0 关闭过滤; 其他数据集无此字段)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="输出文件路径 (默认: datasets/<dataset>_en_<N>mb.txt, 不限时为 _full.txt)",
    )
    args = parser.parse_args()

    cfg = DATASETS[args.dataset]

    # 子集：无子集数据集忽略 --subset；有子集的默认 sample-10BT
    if cfg["default_subset"] is None:
        if args.subset is not None:
            print(f"警告: {args.dataset} 无子集, 忽略 --subset", file=sys.stderr)
        subset = None
    else:
        subset = args.subset if args.subset is not None else cfg["default_subset"]

    # edu_score 阈值：fineweb_edu 默认 3.0，其他数据集默认关闭
    if args.min_edu_score is None:
        min_edu_score = DEFAULT_MIN_EDU_SCORE if cfg["has_edu_score"] else 0.0
    elif not cfg["has_edu_score"]:
        print(f"警告: {args.dataset} 无 edu_score 字段, 忽略 --min_edu_score",
              file=sys.stderr)
        min_edu_score = 0.0
    else:
        min_edu_score = args.min_edu_score

    if args.target_mb < 0:
        print("--target_mb 不能为负", file=sys.stderr)
        sys.exit(2)
    if args.min_len > args.max_len:
        print(f"--min_len ({args.min_len}) 不能大于 --max_len ({args.max_len})",
              file=sys.stderr)
        sys.exit(2)

    out_path = args.output or default_out_path(
        f"{args.dataset}_en_{size_suffix(args.target_mb)}.txt")

    download(
        args.dataset,
        subset,
        target_bytes_from_mb(args.target_mb),
        min_edu_score,
        args.min_len,
        args.max_len,
        out_path,
    )


if __name__ == "__main__":
    main()
