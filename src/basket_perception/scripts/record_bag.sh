#!/usr/bin/env bash
# 录制 / 检查回放数据包。
#
# 用法：
#   ./record_bag.sh ~/bags/session_normal              # RGB-D 录制
#   ./record_bag.sh --mono ~/bags/mono_normal          # 单目（UVC 相机）录制
#   ./record_bag.sh --check ~/bags/session_normal      # 检查（录完立刻跑一次）
#   ./record_bag.sh --check --mono ~/bags/mono_normal
#
# 为什么单独做一个检查模式：
#   缺 /tf_static 或 camera_info 的 bag 在回放时表现为"全部 INVALID"，
#   症状与算法失效完全一样。与其到时候花两小时排查，不如录完花两秒检查。

set -euo pipefail

# RGB-D：三路同步，缺一路节点就起不来（单目模式下深度缺失是允许的）
RGBD_TOPICS=(
  "/camera/ir/image_raw"
  "/camera/depth/image_raw"
  "/camera/ir/camera_info"
  "/tf"
  "/tf_static"
)

# 单目：v4l2_camera 的默认话题名
MONO_TOPICS=(
  "/image_raw"
  "/camera_info"
  "/tf"
  "/tf_static"
)

usage() {
  sed -n '2,12p' "$0"
  exit 1
}

check_bag() {
  local bag="$1"
  local mode="$2"

  if [[ ! -d "$bag" ]]; then
    echo "错误：目录不存在 $bag" >&2
    exit 1
  fi

  local info
  info="$(ros2 bag info "$bag" 2>&1)" || {
    echo "错误：ros2 bag info 失败，bag 可能损坏" >&2
    echo "$info" >&2
    exit 1
  }

  echo "$info"
  echo "----------------------------------------"
  echo "检查模式：$mode"

  local topics=("${RGBD_TOPICS[@]}")
  [[ "$mode" == "mono" ]] && topics=("${MONO_TOPICS[@]}")

  local missing=0
  for topic in "${topics[@]}"; do
    # 同时接受原始话题与 image_transport 的压缩变体
    if echo "$info" | grep -qE "Topic: ${topic}(/compressed)?"; then
      echo "[OK]   $topic"
    else
      echo "[MISS] $topic"
      missing=$((missing + 1))
    fi
  done

  if ! echo "$info" | grep -q "Topic: /clock"; then
    echo "[WARN] /clock 缺失（ros2 bag play --clock 会自动生成，通常无碍）"
  fi

  # 单目 bag 里若意外出现深度话题，说明可能录错了数据源
  if [[ "$mode" == "mono" ]] && echo "$info" | grep -q "Topic: /camera/depth"; then
    echo "[WARN] 单目 bag 中出现深度话题，确认是否录错了设备"
  fi

  echo "----------------------------------------"
  if [[ "$missing" -gt 0 ]]; then
    echo "结论：缺 ${missing} 个必需话题，回放结果不可信，请重新录制" >&2
    exit 2
  fi
  echo "结论：话题完整，可以回放"
}

record_bag() {
  local out="$1"
  local mode="$2"

  if [[ -e "$out" ]]; then
    echo "错误：$out 已存在，避免覆盖历史数据，请换一个名字" >&2
    exit 1
  fi

  local topics=("${RGBD_TOPICS[@]}")
  [[ "$mode" == "mono" ]] && topics=("${MONO_TOPICS[@]}")

  echo "即将录制以下话题到 $out"
  printf '  %s\n' "${topics[@]}" "/clock"
  echo

  if [[ "$mode" == "mono" ]]; then
    echo "单目提示：640x480 MJPEG 约 2 MB/s；1080p 原始约 90 MB/s。"
    echo "          录前把分辨率降到 640x480 或 720p，否则 1 分钟就上 GB。"
  else
    echo "提示：640x480 原始 IR 图约 27 MB/s，60 s 约 1.6 GB。"
  fi
  echo
  read -r -p "按 Enter 开始，Ctrl-C 结束..." _

  ros2 bag record -o "$out" --include-hidden-topics "${topics[@]}" /clock
}

main() {
  local mode="rgbd"
  local do_check=0
  local target=""

  for arg in "$@"; do
    case "$arg" in
      --mono) mode="mono" ;;
      --check) do_check=1 ;;
      -h|--help) usage ;;
      *) target="$arg" ;;
    esac
  done

  [[ -n "$target" ]] || usage

  if [[ "$do_check" -eq 1 ]]; then
    check_bag "$target" "$mode"
  else
    record_bag "$target" "$mode"
  fi
}

main "$@"
