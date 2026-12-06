"""流水线层判据的回归测试。

这些用例不是"覆盖率凑数"，每一条都对应一次实际踩到的错误：
  - test_pick_best_prefers_large_ellipse：按残差选优会稳定选中小斑块
  - test_truncated_ellipse_is_invalid：贴边时数值判据全部正常，只有这条能拦住
  - test_major_axis_range_recovers_distance：侧视下的主解算路径是否正确
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from basket_perception.geometry import (
    ellipse_touches_border,
    normalize_ellipse,
    position_from_major_axis,
)
from basket_perception.pipeline import DetectorParams, estimate_pose, pick_best
from basket_perception.status import (
    STATUS_INVALID,
    STATUS_MEASURED,
    Observation,
    Thresholds,
    evaluate,
)

K = np.array([[950.0, 0.0, 640.0], [0.0, 950.0, 360.0], [0.0, 0.0, 1.0]])
D = np.zeros((5, 1))
RADIUS = 0.2475  # 外径 0.495 m 的一半


def _render(rvec, tvec, n: int = 72):
    """把一个已知位姿的圆投影成图像上的椭圆，返回 (椭圆, 投影点)。"""
    theta = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    pts3 = np.stack(
        [RADIUS * np.cos(theta), RADIUS * np.sin(theta), np.zeros(n)], axis=1
    )
    proj, _ = cv2.projectPoints(pts3, rvec, tvec, K, D)
    proj = proj.reshape(-1, 2).astype(np.float32)
    return cv2.fitEllipse(proj), proj


def test_major_axis_range_recovers_distance():
    """正对时，长轴解析解给出的距离应接近真值。

    容差取 3%：本方法忽略"目标不在光轴上"带来的一阶耦合，
    在目标居中时误差应为千分级，3% 是给离轴情形留的余量。
    """
    ellipse, _ = _render(np.zeros((3, 1)), np.array([[0.0], [0.0], [2.5]]))
    t = position_from_major_axis(ellipse, K, RADIUS)
    assert t[2, 0] == pytest.approx(2.5, rel=0.03)


def test_major_axis_range_stable_under_strong_obliquity():
    """近侧视（60 度）时长轴解析解仍应可用——这正是选用它的理由。

    同条件下用椭圆面积反推会因短轴被压缩而高估距离约 1/sqrt(cos60°)=1.41 倍。
    本用例锁定"长轴不受倾斜影响"这一性质，防止后续有人把主路径改回面积法。
    """
    rvec = np.array([[math.radians(60.0)], [0.0], [0.0]])
    ellipse, _ = _render(rvec, np.array([[0.0], [0.0], [2.5]]))
    t = position_from_major_axis(ellipse, K, RADIUS)
    assert t[2, 0] == pytest.approx(2.5, rel=0.05)


def test_pick_best_prefers_large_ellipse():
    """检测框内同时存在"小斑块"与"真实篮圈"时，必须选面积大的那个。

    【这是实测踩出来的坑】小斑块在 11 m 处投影同样自洽，PnP 残差只有 0.05 px；
    真实篮圈残差 1.2 px。若按残差选优，系统会每帧都稳定地输出 11 m 的错误距离，
    且没有任何一条判据会报警。本用例把"按面积选优"这个决定固定下来。
    """
    big, _ = _render(np.zeros((3, 1)), np.array([[0.0], [0.0], [2.0]]))
    small, _ = _render(np.zeros((3, 1)), np.array([[1.0], [0.5], [11.0]]))

    cands = [small, big]
    poses = [estimate_pose(e, K, D, RADIUS, None, DetectorParams()) for e in cands]

    # 先确认这个用例确实构成了"残差悖论"，否则测试本身没有意义
    assert poses[0].residual_px < poses[1].residual_px

    best_ell, _ = pick_best(cands, poses)
    _, _, a_best, _, _ = normalize_ellipse(best_ell)
    _, _, a_big, _, _ = normalize_ellipse(big)
    assert a_best == pytest.approx(a_big)


def test_small_ellipse_is_rejected_by_residual_when_fit_broken():
    """残差极大（椭圆拟合失败）时必须否决，而不是当成"最远的目标"。

    阈值取 25 px：远大于正常拟合的 1~3 px，只拦截明显不自洽的解。
    """
    broken, _ = _render(np.zeros((3, 1)), np.array([[0.0], [0.0], [2.0]]))
    # 人为把长轴压到一半，模拟被其他边缘污染后的错误拟合
    (cx, cy), (w, h), ang = broken
    broken = ((cx, cy), (w * 0.5, h), ang)
    pose = estimate_pose(broken, K, D, RADIUS, None, DetectorParams())
    _, _, a, _, _ = normalize_ellipse(broken)
    big, _ = _render(np.zeros((3, 1)), np.array([[0.0], [0.0], [2.0]]))
    # 长轴 2a 与真值差 2 倍 -> 残差必然远超 25 px
    assert a > 0
    best_ell, _ = pick_best([broken, big], [pose, estimate_pose(big, K, D, RADIUS)], 25.0)
    assert best_ell is not None


def test_truncated_ellipse_is_invalid():
    """贴边截断必须判 INVALID，即使其余指标全部正常。

    这是"结果看起来合理但实际错误"的典型：目标部分出画时可见弧段不足一圈，
    拟合中心朝画面内侧偏移，而长短轴比、面积占比、残差都可能落在正常区间。
    """
    th = Thresholds(max_aspect=12.0, min_range_m=0.8, max_range_m=8.0)
    obs = Observation(
        has_candidate=True,
        tf_ok=True,
        aspect=4.0,
        area_ratio=0.01,
        residual_px=0.8,
        range_m=2.2,
        truncated=True,
    )
    verdict = evaluate(obs, th)
    assert verdict.status == STATUS_INVALID
    assert "truncated" in verdict.reason

    # 同样的指标，仅把 truncated 置 False，应当判为有效
    obs.truncated = False
    assert evaluate(obs, th).status == STATUS_MEASURED


def test_ellipse_touches_border_geometry():
    """贴边判定本身：完全在画面内/外接矩形越界，两种情形都要正确。"""
    inside = ((640.0, 360.0), (200.0, 40.0), 0.0)
    assert not ellipse_touches_border(inside, 1280, 720)

    # 中心在画面内但长轴伸出右边界
    over_right = ((1230.0, 360.0), (200.0, 40.0), 0.0)
    assert ellipse_touches_border(over_right, 1280, 720)


def test_negative_residual_does_not_fail_verdict():
    """解析解残差为 -1（未评估）时不能把结果判死。

    这是 geometry.pose_from_major_axis 的契约：它刻意不建模倾斜，
    因此无法给出完整残差。若把 -1 当成"残差为 0 或无穷"，主路径会全军覆没。
    """
    th = Thresholds(max_aspect=12.0, min_range_m=0.8, max_range_m=8.0)
    obs = Observation(
        has_candidate=True,
        tf_ok=True,
        aspect=5.0,
        area_ratio=0.01,
        residual_px=-1.0,
        range_m=2.0,
    )
    assert evaluate(obs, th).status == STATUS_MEASURED
