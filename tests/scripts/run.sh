#!/bin/bash
# CNN 归一化 A/B：类型 × 挂载位置（其余超参与用户已知最优配置逐字一致）
# 用法: bash run.sh <name> [extra args...]
# 路径按脚本位置推导（可移植，换机器无需手改）：
#   ROOT            仓库根 = tests/scripts/../..（可用 NN_ROOT 覆盖）
#   NORM_SWEEP_DIR  输出目录（默认 $ROOT/build/norm_sweep）
set -u
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
ROOT=${NN_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}
D=${NORM_SWEEP_DIR:-$ROOT/build/norm_sweep}
NAME=$1; shift
mkdir -p "$D"
cd "$ROOT" || exit 1
{
  echo "### $NAME  extra: $*"
  ./build/mnist_train --arch cnn --gpu --epochs 18 --batch-size 128 \
    --lr 0.005 --optimizer adamw --weight-decay 0.001 \
    --cnn-channels 16,32 --cnn-fc 256,128,10 \
    --lr-schedule cosine --warmup-epochs 3 --min-lr 1e-6 \
    --save "$D/$NAME.bin" "$@"
  echo "EXIT=$?"
} > "$D/$NAME.log" 2>&1
