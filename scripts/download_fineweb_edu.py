"""下载 HuggingFace FineWeb-Edu 数据集（全英文）并转为项目预训练格式。

FineWeb-Edu 是 HuggingFaceFW 在 FineWeb 基础上用教育模型打分得到的
教育类高质量语料：每条文档带 edu_score（0-5 分，越高教育内容越多）。
整个数据集全英文（language=en），无需再做语言过滤。

项目训练格式（参考 src/text_train.cpp，滑动窗口）：
  - 每行 = 一个完整文档（长度不限），行内不能含换行符
  - 纯文本模式（无对话标记），所有位置参与 loss
  - 训练端把每行编码为 [BOS]+tokens+[EOS] 后拼成连续 token 流，
    再按 seq_len 滑动切窗——因此超长文档无需截断，会被自动切成
    多个窗口，短文档也会被窗口切分/拼接利用

本脚本以 streaming 模式遍历 FineWeb-Edu，逐条抽取 text 字段，按
edu_score 与长度过滤后清洗写为单行，累计到目标字节数后停止；
--target_mb 0 表示不限体积，遍历整个子集。streaming 模式不会把
整个数据集下载到本地，只会按需拉取 parquet 分片。管线本体（清洗/
过滤/写出）在 `download_common.py`，本文件只保留 FineWeb-Edu 的
参数面与数据集配置。

用法:
  python scripts/download_fineweb_edu.py
  python scripts/download_fineweb_edu.py --target_mb 200
  python scripts/download_fineweb_edu.py --subset sample-100BT --min_edu_score 3.5
  python scripts/download_fineweb_edu.py --min_edu_score 0   # 不做教育分数过滤
  python scripts/download_fineweb_edu.py --min_len 512 --max_len 50000
  python scripts/download_fineweb_edu.py --target_mb 0       # 不限体积, 遍历整个子集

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

# FineWeb-Edu 配置项（子集）：
#   sample-10BT  : 10B token 抽样集（推荐起点，体积小、覆盖广）
#   sample-100BT : 100B token 抽样集
#   sample-350BT : 350B token 抽样集
#   CC-MAIN-*    : 单次 CC 抓取（2013-2025 各年份）
DATASET_ID = "HuggingFaceFW/fineweb-edu"
DEFAULT_SUBSET = "sample-10BT"
DEFAULT_TARGET_MB = 100

# edu_score 阈值（0-5 分，数据集中的 score 字段）。
# 论文推荐的默认用法是取 edu_score >= 3；设为 0 表示不过滤。
DEFAULT_MIN_EDU_SCORE = 3.0

# 文档长度过滤（字符数）：过短视为噪声丢弃
# 超长文档不截断——训练端滑动窗口会自动切分；max_len 仅作防御性上限
DEFAULT_MIN_LEN = 256
DEFAULT_MAX_LEN = 100000


def download(
    subset: str,
    target_bytes: int,
    min_edu_score: float,
    min_len: int,
    max_len: int,
    out_path: str,
) -> None:
    print(f"Dataset        : {DATASET_ID}")
    print(f"Subset         : {subset}")
    print(f"edu_score 过滤 : >= {min_edu_score}"
          if min_edu_score > 0 else "edu_score 过滤 : 关闭")
    print(f"Length filter  : {min_len} - {max_len} chars")
    # target_bytes == 0 表示不限体积，遍历整个子集
    print(f"Target size    : "
          f"{'不限（整个子集）' if target_bytes == 0 else fmt_size(target_bytes)}")
    print(f"Output file    : {out_path}")
    print(f"Streaming ...  : 启动（首次拉取分片可能稍慢）")

    ds = open_dataset(DATASET_ID, subset)
    write_stream(ds, out_path, min_len=min_len, max_len=max_len,
                 english_filter=False, has_edu_score=True,
                 min_edu_score=min_edu_score, target_bytes=target_bytes)


def main():
    parser = argparse.ArgumentParser(
        description="下载 FineWeb-Edu 教育类英文预训练语料（项目格式：每行一个文档）"
    )
    parser.add_argument(
        "--subset",
        default=DEFAULT_SUBSET,
        help=f"子集名 (默认: {DEFAULT_SUBSET}；可选 sample-10BT / sample-100BT / sample-350BT / CC-MAIN-*)",
    )
    parser.add_argument(
        "--target_mb",
        type=int,
        default=DEFAULT_TARGET_MB,
        help=f"目标体积(MB), 达到即停止 (默认: {DEFAULT_TARGET_MB}; 0 = 不限, 遍历整个子集)",
    )
    parser.add_argument(
        "--min_edu_score",
        type=float,
        default=DEFAULT_MIN_EDU_SCORE,
        help=f"edu_score 下限 0-5 (默认: {DEFAULT_MIN_EDU_SCORE}；设 0 关闭过滤)",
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
        "--output",
        default=None,
        help="输出文件路径 (默认: datasets/fineweb_edu_en_<N>mb.txt, 不限时为 _full.txt)",
    )
    args = parser.parse_args()

    if args.target_mb < 0:
        print("--target_mb 不能为负", file=sys.stderr)
        sys.exit(2)
    if args.min_len > args.max_len:
        print(f"--min_len ({args.min_len}) 不能大于 --max_len ({args.max_len})",
              file=sys.stderr)
        sys.exit(2)

    out_path = args.output or default_out_path(
        f"fineweb_edu_en_{size_suffix(args.target_mb)}.txt")
    download(args.subset, target_bytes_from_mb(args.target_mb),
             args.min_edu_score, args.min_len, args.max_len, out_path)


if __name__ == "__main__":
    main()
