#!/usr/bin/env bash
# 离线评估：在视频上跑完整链路，输出逐帧 CSV 与汇总指标。
#
# 用法：
#   ./scripts/eval.sh <视频> config/camera_phone_1280x720.yaml [附加参数...]
#
# 不给内参文件时必须用 --fx 显式给出焦距，脚本不会替你猜一个值。
set -e

cd "$(dirname "$0")/.."

VIDEO="${1:?用法: eval.sh <视频> [内参yaml] [附加参数...]}"
shift || true

CALIB=""
if [ $# -gt 0 ] && [ -f "$1" ]; then
    CALIB="$1"
    shift
fi

MODEL="models/basket_yolov8_448.onnx"
CSV="results/$(basename "${VIDEO%.*}")_eval.csv"

ARGS=(--video "$VIDEO" --out "$CSV")
if [ -f "$MODEL" ]; then
    ARGS+=(--model "$MODEL")
fi
if [ -n "$CALIB" ]; then
    ARGS+=(--calib "$CALIB")
fi
ARGS+=("$@")

PYTHONPATH=src/basket_perception python3 src/basket_perception/scripts/eval_offline.py "${ARGS[@]}"
