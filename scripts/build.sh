#!/usr/bin/env bash
# 编译工作空间。首次编译与改动代码后都需要执行。
set -e

cd "$(dirname "$0")/.."

if [ -z "$ROS_DISTRO" ]; then
    echo "当前终端没有 source ROS 环境，尝试自动 source ..."
    for d in /opt/ros/jazzy /opt/ros/humble /opt/ros/iron; do
        if [ -f "$d/setup.bash" ]; then
            # shellcheck disable=SC1090
            source "$d/setup.bash"
            echo "已 source $d/setup.bash"
            break
        fi
    done
fi

if [ -z "$ROS_DISTRO" ]; then
    echo "错误：找不到 ROS 2 环境。请手动 source /opt/ros/<distro>/setup.bash" >&2
    exit 1
fi

colcon build --symlink-install --packages-select basket_perception_msgs basket_perception
echo
echo "编译完成。接下来执行： source install/setup.bash"
