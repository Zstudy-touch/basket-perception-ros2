#!/usr/bin/env bash
# 把手机视频转成 ROS 2 bag。
#
# 用法：
#   ./scripts/make_bag.sh <视频> <内参yaml> <输出bag目录> [帧率]
#
# 内参 yaml 由 calibrate_from_images.py 或 calibrate_scale.py 生成。
set -e

cd "$(dirname "$0")/.."

VIDEO="${1:?用法: make_bag.sh <视频> <内参yaml> <输出bag目录> [帧率]}"
CALIB="${2:?缺少内参 yaml，先跑 scripts/calibrate_scale.py}"
OUT="${3:?缺少输出目录，例如 ~/bags/n1}"
FPS="${4:-0}"

if [ ! -f "$CALIB" ]; then
    echo "错误：内参文件不存在 $CALIB" >&2
    exit 1
fi

ARGS=(--video "$VIDEO" --camera-info "$CALIB" --out "$OUT" --quality 90)
if [ "$FPS" != "0" ]; then
    ARGS+=(--fps "$FPS")
fi

python3 src/basket_perception/scripts/video_to_bag.py "${ARGS[@]}"

echo
echo "bag 已生成：$OUT"
ros2 bag info "$OUT" 2>/dev/null || echo "（ros2 bag info 需要在 source ROS 环境的终端里执行）"
