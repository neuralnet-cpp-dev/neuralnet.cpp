"""下载 OpenWebText 数据集并转为项目预训练格式。

OpenWebText 是 Reddit 高赞链接抓取的网页文本，英文为主，适合作为
GPT base 模型的预训练数据。

项目训练格式（参考 src/text_train.cpp，滑动窗口）：
  - 每行 = 一个完整文档（长度不限），行内不能含换行符
  - 纯文本模式（无对话标记），所有位置参与 loss
  - 训练端把每行编码为 [BOS]+tokens+[EOS] 后拼成连续 token 流，
    再按 seq_len 滑动切窗——因此超长文档无需截断，会被自动切成
    多个窗口，短文档也会被窗口切分/拼接利用

本脚本以 streaming 模式遍历 OpenWebText，逐条抽取 text 字段，清洗后写为
单行，累计到目标字节数后停止。streaming 模式不会把整个数据集下载
到本地，只会按需拉取 parquet 分片。管线本体（清洗/过滤/写出）在
`download_common.py`，本文件只保留 OpenWebText 的参数面与数据集配置。

用法:
  python scripts/download_openwebtext.py
  python scripts/download_openwebtext.py --target_mb 200
  python scripts/download_openwebtext.py --min_len 256
  python scripts/download_openwebtext.py --target_mb 0      # 不限体积，遍历整个子集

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

# OpenWebText 配置
# 常用版本: "openwebtext" 或 "Skylion007/openwebtext"
DATASET_ID = "Skylion007/openwebtext"
FALLBACK_DATASET_ID = "openwebtext"
DEFAULT_TARGET_MB = 100

# 最短文档长度（字符数）：过短视为噪声丢弃
# 超长文档不设截断——训练端滑动窗口会自动切分；max_len 仅作防御性上限
DEFAULT_MIN_LEN = 256
DEFAULT_MAX_LEN = 100000


def download(dataset_name: str, target_bytes: int, min_len: int, max_len: int,
             out_path: str) -> None:
    print(f"Dataset        : {dataset_name}")
    print(f"Target size    : "
          f"{'不限（整个子集）' if target_bytes == 0 else fmt_size(target_bytes)}")
    print(f"Length filter  : {min_len} - {max_len} chars")
    print(f"Output file    : {out_path}")
    print(f"Streaming ...  : 启动（首次拉取分片可能稍慢）")

    # OpenWebText 通常只有 train split；官方 ID 失败时回退到备选镜像
    ds = open_dataset(dataset_name, None,
                      fallback_id=None if dataset_name != DATASET_ID
                      else FALLBACK_DATASET_ID)
    write_stream(ds, out_path, min_len=min_len, max_len=max_len,
                 english_filter=True, target_bytes=target_bytes)


def main():
    parser = argparse.ArgumentParser(
        description="下载 OpenWebText 预训练语料（项目格式：每行一个文档）"
    )
    parser.add_argument(
        "--dataset",
        default=DATASET_ID,
        help=f"数据集名称 (默认: {DATASET_ID})",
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
        "--output",
        default=None,
        help="输出文件路径 (默认: datasets/openwebtext_en_<N>mb.txt, 不限时为 _full.txt)",
    )
    args = parser.parse_args()

    if args.target_mb < 0:
        print("--target_mb 不能为负", file=sys.stderr)
        sys.exit(2)

    out_path = args.output or default_out_path(
        f"openwebtext_en_{size_suffix(args.target_mb)}.txt")
    download(args.dataset, target_bytes_from_mb(args.target_mb),
             args.min_len, args.max_len, out_path)


if __name__ == "__main__":
    main()
