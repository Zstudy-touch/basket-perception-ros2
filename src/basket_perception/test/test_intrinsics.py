"""内参解析的回归测试。

对应一次真实故障：两个标定工具写出的 YAML 格式不同（一个写 3x3 列表，
一个写 ROS CameraInfo 的 {rows, cols, data}），而转 bag 的脚本只认后者。
症状是"标定成功、转 bag 报 KeyError"，错误信息指向 bag 脚本，很容易误判。
本测试把两种格式都锁死。
"""

from __future__ import annotations

import numpy as np
import pytest
import yaml

from basket_perception.intrinsics import (
    fx_from_camera_yaml,
    load_camera_yaml,
    parse_camera_dict,
)

K_FLAT = [[950.0, 0.0, 640.0], [0.0, 950.0, 360.0], [0.0, 0.0, 1.0]]


def test_flat_list_format():
    """简化写法：camera_matrix 是 3x3 二维列表。"""
    k, d, _ = parse_camera_dict(
        {"camera_matrix": K_FLAT, "dist_coeffs": [0.1, -0.2, 0.0, 0.0, 0.05]}
    )
    assert k.shape == (3, 3)
    assert k[0, 0] == pytest.approx(950.0)
    assert d.shape == (5, 1)
    assert d[0, 0] == pytest.approx(0.1)


def test_ros_camera_info_format():
    """ROS 风格：camera_matrix 与 distortion_coefficients 都是 {rows, cols, data}。"""
    k, d, _ = parse_camera_dict(
        {
            "camera_matrix": {"rows": 3, "cols": 3, "data": [v for row in K_FLAT for v in row]},
            "distortion_coefficients": {"rows": 1, "cols": 3, "data": [0.01, 0.02, 0.03]},
        }
    )
    assert k[1, 1] == pytest.approx(950.0)
    assert k[0, 2] == pytest.approx(640.0)
    assert d.ravel().tolist() == pytest.approx([0.01, 0.02, 0.03])


def test_missing_distortion_is_zero_not_error():
    """没有畸变字段时按零畸变处理，而不是报错。

    单点尺度标定本来就不产出畸变系数，这是合法情形；
    若在这里报错，用户会以为标定失败。
    """
    k, d, _ = parse_camera_dict({"camera_matrix": K_FLAT})
    assert np.allclose(d, 0.0)
    assert k[0, 0] == pytest.approx(950.0)


def test_invalid_size_raises():
    """长度不对必须报错而不是静默 reshape 成错的矩阵。"""
    with pytest.raises(ValueError, match="9"):
        parse_camera_dict({"camera_matrix": [1.0, 2.0, 3.0]})


def test_load_from_file(tmp_path):
    """端到端：写一个简化格式的文件再读回。"""
    p = tmp_path / "calib.yaml"
    p.write_text(
        yaml.safe_dump(
            {
                "image_width": 1280,
                "image_height": 720,
                "camera_matrix": K_FLAT,
                "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
                "calibration_method": "single_distance_scale",
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    k, _, raw = load_camera_yaml(p)
    assert k[0, 2] == pytest.approx(640.0)
    assert raw["calibration_method"] == "single_distance_scale"
    assert fx_from_camera_yaml(p) == pytest.approx(950.0)
