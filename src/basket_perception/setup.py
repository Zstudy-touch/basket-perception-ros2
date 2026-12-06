"""basket_perception 的安装脚本。

注意 launch / config / rviz 三类资源必须显式声明安装路径，
否则 ros2 launch 只能从源码树里找到它们，colcon build 之后会报"There is no launch file"，
这是 ament_python 包最常见的部署故障。
"""

import os
from glob import glob

from setuptools import setup

package_name = "basket_perception"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        # ament 资源索引，缺了它 ros2 run 会找不到这个包
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        (os.path.join("share", package_name, "rviz"), glob("rviz/*.rviz")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="basket-perception-ros2",
    maintainer_email="noreply@example.com",
    description="运动载体视角下的篮筐三维定位与有效性判定",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "detector_node = basket_perception.detector_node:main",
        ],
    },
)
