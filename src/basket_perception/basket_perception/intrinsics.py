"""内参 YAML 的统一读取。

【为什么要单独一个模块】
  项目里有两个标定工具、三个消费方（转 bag、离线评估、实时节点），
  它们对 YAML 的书写格式曾经不一致：一个写 `camera_matrix: {rows, cols, data}`，
  另一个写 3x3 的二维列表。结果是"标定成功、转 bag 时报 KeyError"，
  而错误信息指向转 bag 的代码，很容易误判成 bag 脚本有问题。

  现在只允许一个入口：本模块同时接受两种写法，写文件的一方保持简单格式即可。

支持的格式：
  camera_matrix: [[fx,0,cx],[0,fy,cy],[0,0,1]]            # 简化写法（推荐）
  camera_matrix: {rows: 3, cols: 3, data: [fx,0,cx,...]}  # ROS CameraInfo 风格
  dist_coeffs: [k1,k2,p1,p2,k3]                           # 简化写法
  distortion_coefficients: {rows:1, cols:5, data: [...]}   # ROS CameraInfo 风格
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml


def _as_flat(value) -> list[float]:
    """把 {data: [...]} 或 [...] 统一成扁平列表。"""
    if isinstance(value, dict):
        data = value.get("data")
        if data is None:
            raise ValueError("内参字段是字典但缺少 data 键")
        return [float(v) for v in data]
    if isinstance(value, (list, tuple)):
        # 允许二维列表（3x3），展平即可，reshape 时再按行列还原
        return [float(v) for v in np.asarray(value, dtype=np.float64).reshape(-1)]
    raise ValueError(f"无法解析内参字段：{type(value)}")


def load_camera_yaml(path: str | Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """读取标定文件，返回 (K 3x3, D 列向量, 原始字典)。"""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} 不是合法的内参 YAML")
    return parse_camera_dict(data)


def parse_camera_dict(data: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    """从已加载的字典解析内参，两种书写格式都接受。"""
    if "camera_matrix" not in data:
        raise ValueError("内参字典缺少 camera_matrix 字段")

    k = np.array(_as_flat(data["camera_matrix"]), dtype=np.float64)
    if k.size != 9:
        raise ValueError(f"camera_matrix 应为 9 个数，实际 {k.size}")
    k = k.reshape(3, 3)

    dist = data.get("dist_coeffs", data.get("distortion_coefficients"))
    if dist is None:
        # 没有畸变字段时按零畸变处理，而不是报错：
        # 单点尺度标定本来就不产出畸变系数，这是合法情形
        d = np.zeros((5, 1), dtype=np.float64)
    else:
        d = np.array(_as_flat(dist), dtype=np.float64).reshape(-1, 1)

    return k, d, data


def fx_from_camera_yaml(path: str | Path) -> float:
    """只取 fx，供只关心焦距的脚本使用。"""
    k, _, _ = load_camera_yaml(path)
    return float(k[0, 0])
