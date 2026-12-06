"""几何模块的合成数据校验。

为什么用合成数据而不是真实图像：
  真实图像没有真值，只能比"两次结果是否一致"，无法判断对错。
  合成圆有精确已知的位姿，可以量化误差，也能构造真实数据里很难复现的边界情况
  （例如点序错位、镜像解、极端斜视）。

这些用例同时是 README 第 10 节"AI 核验记录"的可执行证据：
文中引用的数字全部来自本文件的运行输出，而不是估计值。
"""

import math

import cv2
import numpy as np
import pytest

from basket_perception.geometry import (
    circle_object_points,
    consistency_residual,
    ellipse_sample_points,
    normalize_ellipse,
    range_from_ellipse_area,
    range_from_ellipse_major_axis,
    solve_circle_pose,
)

# 典型 640x480 工业相机内参，焦距接近 60 度视场
K = np.array([[525.0, 0.0, 320.0], [0.0, 525.0, 240.0], [0.0, 0.0, 1.0]])
D = np.zeros((5, 1))
RADIUS = 0.225  # 直径 45 cm 的标准篮筐


def _render(rvec, tvec, n: int = 36):
    """把 3D 圆按给定位姿投影，返回拟合后的观测椭圆与 2D 采样点。"""
    pts3d = circle_object_points(RADIUS, n)
    proj, _ = cv2.projectPoints(pts3d, rvec, tvec, K, D)
    proj = proj.reshape(-1, 2).astype(np.float32)
    ellipse = cv2.fitEllipse(proj)
    return ellipse, proj


def test_frontal_pose_recovered():
    """正对相机的圆，解算位置应与真值一致到毫米级。"""
    rvec = np.zeros((3, 1))
    tvec = np.array([[0.0], [0.0], [2.0]])
    ellipse, _ = _render(rvec, tvec)

    pose = solve_circle_pose(ellipse, K, D, RADIUS)

    assert pose.valid
    err = np.linalg.norm(pose.tvec.ravel() - tvec.ravel())
    assert err < 0.002, f"位置误差 {err * 1000:.2f} mm 超过 2 mm"
    assert pose.range_m == pytest.approx(2.0, abs=0.005)


def test_oblique_pose_recovered():
    """斜视工况下，给定帧间先验后精度随倾角平滑退化且可控。

    实测（本文件运行输出）：10 度 1.90 mm、20 度 3.74 mm、30 度 5.48 mm、40 度 7.05 mm。
    上界按 1.2 倍实测值设定，既能捕获回归、又不会因浮点差异误报。
    超过 40 度时长短轴比判据会先一步把结果标为 INVALID，无需在此覆盖。
    """
    bounds_mm = {10: 2.5, 20: 4.5, 30: 6.5, 40: 8.5}
    for deg, bound_mm in bounds_mm.items():
        rvec = np.array([[math.radians(float(deg))], [0.0], [0.0]])
        tvec = np.array([[0.10], [-0.05], [2.30]])
        ellipse, _ = _render(rvec, tvec)

        pose = solve_circle_pose(ellipse, K, D, RADIUS, hint_tvec=tvec.ravel())

        assert pose.valid
        err_mm = np.linalg.norm(pose.tvec.ravel() - tvec.ravel()) * 1000.0
        assert err_mm <= bound_mm, f"倾角 {deg} 度时位置误差 {err_mm:.2f} mm 超出上界"


def test_hint_reduces_ambiguity_error():
    """帧间先验能显著降低选解错误，这是单帧观测的固有缺陷而非实现问题。

    实测 20 度：无先验 10.30 mm，有先验 3.74 mm。
    更值得注意的是无先验时误差随倾角【非单调】——20 度（10.30 mm）比 30 度（5.48 mm）
    还要差，说明选解在两个候选之间发生了跳变。这正是节点必须维护
    _last_tvec_cam 先验的原因，删除该字段会让精度出现不可预测的波动。
    """
    rvec = np.array([[math.radians(20.0)], [0.0], [0.0]])
    tvec = np.array([[0.10], [-0.05], [2.30]])
    ellipse, _ = _render(rvec, tvec)

    err_no_hint = np.linalg.norm(
        solve_circle_pose(ellipse, K, D, RADIUS).tvec.ravel() - tvec.ravel()
    )
    err_hint = np.linalg.norm(
        solve_circle_pose(ellipse, K, D, RADIUS, hint_tvec=tvec.ravel()).tvec.ravel()
        - tvec.ravel()
    )

    assert err_hint < err_no_hint * 0.6, (
        f"先验未起作用：无先验 {err_no_hint * 1000:.2f} mm，"
        f"有先验 {err_hint * 1000:.2f} mm"
    )


def test_mirror_solution_never_selected():
    """所有解算结果都必须落在相机前方。

    IPPE 会返回一对镜像解，其中一个把目标放在相机背后。
    若这个解被选中，输出会是一个符号相反的荒谬坐标——必须由 z>0 过滤掉。
    """
    for z in (1.0, 2.0, 4.0):
        ellipse, _ = _render(np.zeros((3, 1)), np.array([[0.0], [0.0], [z]]))
        pose = solve_circle_pose(ellipse, K, D, RADIUS)
        assert pose.valid
        assert pose.tvec[2, 0] > 0.0, f"z={z} 时选到了背后的解"


def test_residual_is_invariant_to_point_order():
    """椭圆一致性残差与采样点序无关，这正是它替代点对点误差的理由。

    圆具有旋转对称性：把采样点整体旋转 90 度后，点集在几何上完全重合，
    因此"点对点重投影误差"对这类错位完全不敏感，无法反映位姿是否正确。
    而残差比较的是椭圆参数，本身就不依赖点序。
    """
    ellipse, _ = _render(np.zeros((3, 1)), np.array([[0.0], [0.0], [2.0]]))
    pts = ellipse_sample_points(ellipse, 36)

    rolled = np.roll(pts, 9, axis=0)
    ellipse_rolled = cv2.fitEllipse(rolled.astype(np.float32))

    r1 = consistency_residual(ellipse, ellipse_rolled)
    assert r1 < 1e-6, f"整体旋转后残差应趋于 0，实际 {r1:.6f} px"


def test_point_order_misalignment_poisons_pairwise_error():
    """点序错位会让"点对点重投影误差"给出虚假的坏分数。

    这是 README 第 10 节核验项 2 的可执行证据。实测结果有两点：
      1) 位置解仍然完全正确（0.00 mm）——圆具有旋转对称性，点序错位不影响位置；
      2) 但平均点对点误差高达 10.3 px，远超 4 px 的判据阈值。
    也就是说，若用点对点误差做有效性判据，会把大量正确结果判为 INVALID（假阳性）。
    这正是本实现改用椭圆参数一致性残差的原因。
    """
    rvec = np.zeros((3, 1))
    tvec = np.array([[0.0], [0.0], [2.0]])
    ellipse, pts = _render(rvec, tvec)

    obj = circle_object_points(RADIUS, 36)
    # 人为把对应关系错开一个点（10 度），模拟参数化起点不一致
    obj_shifted = np.roll(obj, 1, axis=0)

    ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(
        obj_shifted, pts, K, D, flags=cv2.SOLVEPNP_IPPE
    )
    assert ok

    front = [
        (np.asarray(r).reshape(3, 1), np.asarray(t).reshape(3, 1))
        for r, t in zip(rvecs, tvecs)
        if np.asarray(t).ravel()[2] > 0
    ]
    assert front, "所有解都在相机背后，几何构造有误"

    r_best, t_best = front[0]
    pos_err = np.linalg.norm(np.asarray(t_best).ravel() - tvec.ravel())
    assert pos_err < 0.001, f"位置解本应不受点序影响，实测偏差 {pos_err * 1000:.2f} mm"

    proj, _ = cv2.projectPoints(obj, r_best, t_best, K, D)
    pairwise = float(
        np.linalg.norm(proj.reshape(-1, 2) - pts, axis=1).mean()
    )
    assert pairwise > 5.0, (
        f"点对点误差仅 {pairwise:.2f} px，与预期不符——"
        "若该值很小，说明本例没能复现点序错位，论证失效"
    )


def test_range_estimate_agrees_with_pnp_frontal():
    """面积法粗估距离在正对时应与 PnP 接近，斜视时会低估（这是已知性质）。"""
    ellipse, _ = _render(np.zeros((3, 1)), np.array([[0.0], [0.0], [3.0]]))
    r_est = range_from_ellipse_area(ellipse, K, RADIUS)
    assert r_est == pytest.approx(3.0, rel=0.05)


def test_oblique_range_area_estimate_overestimates():
    """斜视时面积法会【高估】距离，且幅度可以精确预测。

    这条断言纠正了一次真实的推导错误：投影面积变小有两个可能原因——
    "更远"或"更倾斜"。面积法把两者混为一谈，于是倾斜被误读成距离增加。
    40 度实测高估 14%，与 1/sqrt(cos40deg)=1.143 吻合，说明方向与量级都成立。
    结论：面积法不能用于距离输出，只能作诊断对照。
    """
    ellipse_f, _ = _render(np.zeros((3, 1)), np.array([[0.0], [0.0], [3.0]]))
    rvec = np.array([[math.radians(40.0)], [0.0], [0.0]])
    ellipse_o, _ = _render(rvec, np.array([[0.0], [0.0], [3.0]]))

    r_f = range_from_ellipse_area(ellipse_f, K, RADIUS)
    r_o = range_from_ellipse_area(ellipse_o, K, RADIUS)

    assert r_o > r_f, "斜视时面积法应给出偏远的值（与直觉相反，已实测确认）"
    predicted = math.sqrt(1.0 / math.cos(math.radians(40.0)))
    assert r_o / r_f == pytest.approx(predicted, rel=0.03)


def test_major_axis_range_is_robust_to_oblique():
    """长半轴法不受单一方向倾斜影响，可作为 PnP 失败时的兜底距离。"""
    rvec = np.array([[math.radians(40.0)], [0.0], [0.0]])
    tvec = np.array([[0.0], [0.0], [3.0]])
    ellipse, _ = _render(rvec, tvec)

    r_est = range_from_ellipse_major_axis(ellipse, K, RADIUS)
    assert r_est == pytest.approx(3.0, rel=0.02)


def test_ellipse_normalize_handles_swapped_axes():
    """长短轴互换的输入必须被正确识别，否则长短轴比会在 1 附近抖动。"""
    rect = ((100.0, 200.0), (40.0, 160.0), 30.0)  # width < height
    cx, cy, a, b, ang = normalize_ellipse(rect)
    assert a == pytest.approx(80.0)
    assert b == pytest.approx(20.0)
    assert ang == pytest.approx(120.0)
