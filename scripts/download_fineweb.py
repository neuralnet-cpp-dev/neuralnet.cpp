"""下载 HuggingFace FineWeb 数据集（英文）并转为项目预训练格式。

FineWeb 是 HuggingFaceFW 整理的英文网页预训练语料，本身就是英文
（创建时已通过语言过滤），适合作为 GPT base 模型的预训练数据。

项目训练格式（参考 src/text_train.cpp，滑动窗口）：
  - 每行 = 一个完整文档（长度不限），行内不能含换行符
  - 纯文本模式（无对话标记），所有位置参与 loss
  - 训练端把每行编码为 [BOS]+tokens+[EOS] 后拼成连续 token 流，
    再按 seq_len 滑动切窗——因此超长文档无需截断，会被自动切成
    多个窗口，短文档也会被窗口切分/拼接利用

本脚本以 streaming 模式遍历 FineWeb，逐条抽取 text 字段，清洗后写为
单行，累计到目标字节数后停止。streaming 模式不会把整个数据集下载
到本地，只会按需拉取 parquet 分片。管线本体（清洗/过滤/写出）在
`download_common.py`，本文件只保留 FineWeb 的参数面与数据集配置。

用法:
  python scripts/download_fineweb.py
  python scripts/download_fineweb.py --target_mb 200
  python scripts/download_fineweb.py --subset sample-10BT --target_mb 50
  python scripts/download_fineweb.py --target_mb 0      # 不限体积，遍历整个子集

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

# FineWeb 配置项：
#   sample-10BT  : 10B token 抽样集（推荐起点，体积小、覆盖广）
#   sample-100BT : 100B token 抽样集
#   CC-MAIN-*    : 单次 CC 抓取
DATASET_ID = "HuggingFaceFW/fineweb"
DEFAULT_SUBSET = "sample-10BT"
DEFAULT_TARGET_MB = 100

# 最短文档长度（字符数）：过短视为噪声丢弃
# 超长文档不设上限——训练端滑动窗口会自动切分，截断反而破坏文档完整性
MIN_DOC_LEN = 256


def download(subset: str, target_bytes: int, out_path: str) -> None:
    print(f"FineWeb subset : {subset}")
    print(f"Target size    : "
          f"{'不限（整个子集）' if target_bytes == 0 else fmt_size(target_bytes)}")
    print(f"Output file    : {out_path}")
    print(f"Streaming ...  : 启动（首次拉取分片可能稍慢）")

    ds = open_dataset(DATASET_ID, subset)
    write_stream(ds, out_path, min_len=MIN_DOC_LEN, max_len=None,
                 english_filter=True, target_bytes=target_bytes)


def main():
    parser = argparse.ArgumentParser(
        description="下载 FineWeb 英文预训练语料（项目格式：每行一个文档）"
    )
    parser.add_argument(
        "--subset",
        default=DEFAULT_SUBSET,
        help=f"FineWeb 子集名 (默认: {DEFAULT_SUBSET})",
    )
    parser.add_argument(
        "--target_mb",
        type=int,
        default=DEFAULT_TARGET_MB,
        help=f"目标体积(MB), 达到即停止 (默认: {DEFAULT_TARGET_MB}; 0 = 不限, 遍历整个子集)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="输出文件路径 (默认: datasets/fineweb_en_<N>mb.txt, 不限时为 _full.txt)",
    )
    args = parser.parse_args()

    if args.target_mb < 0:
        print("--target_mb 不能为负", file=sys.stderr)
        sys.exit(2)

    out_path = args.output or default_out_path(
        f"fineweb_en_{size_suffix(args.target_mb)}.txt")
    download(args.subset, target_bytes_from_mb(args.target_mb), out_path)


if __name__ == "__main__":
    main()
