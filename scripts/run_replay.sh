#!/usr/bin/env bash
# 一键回放：起 bag play + 检测节点 + 静态 TF + RViz。
#
# 用法：
#   ./scripts/run_replay.sh <bag目录> [参数文件]
set -e

cd "$(dirname "$0")/.."

BAG="${1:?用法: run_replay.sh <bag目录> [参数文件]}"
PARAMS="${2:-}"

if [ ! -d "$BAG" ]; then
    echo "错误：bag 目录不存在 $BAG" >&2
    exit 1
fi

if [ ! -f install/setup.bash ]; then
    echo "错误：还没编译。先执行 ./scripts/build.sh" >&2
    exit 1
fi

# shellcheck disable=SC1091
source install/setup.bash

MODEL="$PWD/models/basket_yolov8_448.onnx"
LAUNCH_ARGS=(bag_path:="$BAG")
if [ -f "$MODEL" ]; then
    LAUNCH_ARGS+=(model_path:="$MODEL")
fi
if [ -n "$PARAMS" ]; then
    LAUNCH_ARGS+=(params_file:="$PARAMS")
fi

echo "回放：$BAG"
echo "模型：$MODEL"
ros2 launch basket_perception replay.launch.py "${LAUNCH_ARGS[@]}"
