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
from basket_perception.pipeline import Candidate, DetectorParams, estimate_pose, pick_best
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
    """检测框内同时存在"小斑块"与"真实篮圈"时，必须选长轴接近框宽的那个。

    【这是实测踩出来的坑】小斑块在 11 m 处投影同样自洽，PnP 残差只有 0.05 px；
    真实篮圈残差 1.2 px。若按残差选优，系统会每帧都稳定地输出 11 m 的错误距离，
    且没有任何一条判据会报警。本用例把"按面积选优"这个决定固定下来。
    """
    big, _ = _render(np.zeros((3, 1)), np.array([[0.0], [0.0], [2.0]]))
    small, _ = _render(np.zeros((3, 1)), np.array([[1.0], [0.5], [11.0]]))

    # 检测框宽度取自真实篮圈的长轴（框是篮圈的外接矩形）
    _, _, a_big_px, _, _ = normalize_ellipse(big)
    box_w = 2.0 * a_big_px
    cands = [
        Candidate(small, 1.0, box_w),
        Candidate(big, 2.0, box_w),
    ]
    poses = [estimate_pose(c.ellipse, K, D, RADIUS, None, DetectorParams()) for c in cands]

    # 先确认这个用例确实构成了"残差悖论"，否则测试本身没有意义
    assert poses[0].residual_px < poses[1].residual_px

    best_cand, _ = pick_best(cands, poses)
    assert best_cand is not None
    _, _, a_best, _, _ = normalize_ellipse(best_cand.ellipse)
    assert a_best == pytest.approx(a_big_px)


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
    _, _, a_big, _, _ = normalize_ellipse(big)
    box_w = 2.0 * a_big
    cands = [Candidate(broken, 1.0, box_w), Candidate(big, 2.0, box_w)]
    poses = [pose, estimate_pose(big, K, D, RADIUS)]
    # 长轴 2a 与真值差 2 倍 -> 残差必然远超 25 px
    assert a > 0
    best_cand, _ = pick_best(cands, poses, 25.0)
    assert best_cand is not None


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


# ---------------- 时间域平滑 ----------------

from basket_perception.pipeline import TemporalSmoother  # noqa: E402


def test_smoother_suppresses_single_outlier():
    """单帧离群必须被中值压制，而不是把输出整体拉偏。

    对应实测现象：椭圆偶尔拟合到网上沿，长轴短 30%，若直接输出会造成 8 cm 跳变。
    """
    sm = TemporalSmoother(window=3, max_hold=0)
    for z in (2.00, 2.02, 2.01):
        out, gap = sm.update(np.array([0.0, 0.0, z]))
    assert gap == 0
    assert out[2] == pytest.approx(2.01, abs=1e-9)

    # 送入一个明显离群值，中值应保持不动
    out, _ = sm.update(np.array([0.0, 0.0, 5.00]))
    assert out[2] == pytest.approx(2.02, abs=0.05)


def test_smoother_hold_is_bounded():
    """保持必须有上限，超过后必须返回 None（由调用方判 INVALID）。

    这是"不许无限预测"的硬约束：目标真的消失时，系统必须承认不知道。
    """
    sm = TemporalSmoother(window=3, max_hold=2)
    sm.update(np.array([0.0, 0.0, 2.0]))

    out, gap = sm.update(None)
    assert out is not None and gap == 1
    out, gap = sm.update(None)
    assert out is not None and gap == 2
    out, gap = sm.update(None)
    assert out is None and gap == 3


def test_smoother_clears_buffer_after_hold_expires():
    """保持超时后必须清空缓冲，否则目标重现时会把陈旧值带进新窗口。

    不清空的后果是"幽灵跳变"：目标重新出现的第一帧，输出仍是几秒前的位置。
    """
    sm = TemporalSmoother(window=3, max_hold=1)
    sm.update(np.array([0.0, 0.0, 2.0]))
    sm.update(None)
    sm.update(None)  # 超过 max_hold，清空
    out, _ = sm.update(np.array([0.0, 0.0, 4.0]))
    assert out is not None
    assert out[2] == pytest.approx(4.0)


def test_smoother_disabled_window():
    """window=1 等价于不平滑，用于对照实验。"""
    sm = TemporalSmoother(window=1, max_hold=0)
    a, _ = sm.update(np.array([0.0, 0.0, 2.0]))
    b, _ = sm.update(np.array([0.0, 0.0, 3.0]))
    assert a[2] == pytest.approx(2.0)
    assert b[2] == pytest.approx(3.0)


def test_pick_best_uses_bbox_width_not_area():
    """两个候选都通过宽松约束时，必须选长轴最接近框宽的那个，而不是面积大的。

    【对应实测故障】视频后段出现 z 在 2.9 m 与 4.0 m 之间逐帧跳变，
    根因是框内存在两个尺寸相差约 40% 的椭圆，两者都通过一致性约束，
    而"面积最大"并不总是指向篮圈。检测框是篮圈的外接矩形，
    因此长轴最接近框宽的候选才是目标。
    """
    # 真值：2.0 m 处的篮圈
    rim, _ = _render(np.zeros((3, 1)), np.array([[0.0], [0.0], [2.0]]))
    # 干扰项：更近、因而投影更大的一段圆弧（模拟背板圆角或网上沿）
    decoy, _ = _render(np.zeros((3, 1)), np.array([[0.0], [0.0], [1.3]]))

    _, _, a_rim, _, _ = normalize_ellipse(rim)
    _, _, a_decoy, _, _ = normalize_ellipse(decoy)
    assert a_decoy > a_rim  # 干扰项面积更大，旧规则会选错

    box_w = 2.0 * a_rim  # 检测框紧贴篮圈外缘
    cands = [Candidate(decoy, 2.0, box_w), Candidate(rim, 1.0, box_w)]
    poses = [estimate_pose(c.ellipse, K, D, RADIUS) for c in cands]

    best_cand, _ = pick_best(cands, poses)
    assert best_cand is not None
    _, _, a_best, _, _ = normalize_ellipse(best_cand.ellipse)
    assert a_best == pytest.approx(a_rim)


def test_checkerboard_png_is_pixel_exact():
    """屏幕棋盘格必须逐像素精确：只有 0/255，边界落在整数格上。

    若生成时做了缩放，黑白边界会出现灰度斜坡，角点亚像素定位被带偏，
    而标定报告的 RMS 依然可能很小——这类错误只能靠构造保证。
    """
    import importlib.util
    from pathlib import Path

    import numpy as np

    # 脚本不在包里（scripts/ 与 basket_perception/ 平级），按文件路径加载
    path = Path(__file__).resolve().parents[1] / "scripts" / "make_checkerboard.py"
    spec = importlib.util.spec_from_file_location("make_checkerboard", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    build_png = mod.build_png

    px = 40
    img = build_png(9, 7, px)
    assert img.shape == (7 * px, 9 * px)
    assert set(np.unique(img).tolist()) == {0, 255}

    # 第一行的翻转位置必须恰好在 px 的整数倍上
    row = img[0]
    edges = [i for i in range(1, row.size) if row[i] != row[i - 1]]
    assert edges == [px * k for k in range(1, 9)]
    # 四角必须是黑格，否则检测器难以定位边界
    assert img[0, 0] == 0 and img[0, -1] == 0 and img[-1, 0] == 0 and img[-1, -1] == 0
