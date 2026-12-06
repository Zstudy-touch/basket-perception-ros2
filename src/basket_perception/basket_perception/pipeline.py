"""与 ROS 无关的感知流水线：椭圆拟合 -> 位姿解算 -> 质量指标。

【为什么要把这段逻辑从节点里抽出来】
  同一套几何必须在三个地方跑：实时节点、rosbag 回放、离线评估脚本。
  如果各写一份，阈值和预筛条件会逐渐漂移，最终表现为"回放结果和录屏对不上"，
  而这类偏差在答辩现场几乎无法解释。
  因此本模块是唯一的实现，节点与离线脚本都只是它的调用方。

  本模块不 import rclpy，因此可以在没有 ROS 的机器上（例如 Windows 侧）
  直接跑离线评估，也便于用 pytest 覆盖边界条件。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from basket_perception.geometry import (
    CirclePose,
    ellipse_area_px,
    ellipse_aspect,
    ellipse_touches_border,
    normalize_ellipse,
    pose_from_major_axis,
    position_from_major_axis,
    solve_circle_pose,
)
from basket_perception.onnx_detector import OnnxBasketDetector
from basket_perception.status import Observation


@dataclass
class DetectorParams:
    """检测环节的可调参数，默认值对应 1280x720 手机视频。"""

    min_contour_points: int = 30
    min_axis_px: float = 8.0
    # 侧视是常态：实测视频长短轴比 3.0~5.5，上限必须放宽到 9，
    # 否则整段数据都会被预筛丢弃，表现为"模型明明检到了却没有输出"
    prefilter_max_aspect: float = 9.0
    max_candidates_for_pnp: int = 5
    # 检测框外扩比例：框通常紧贴环外缘，不留余量会切掉轮廓导致拟合偏小，
    # 而偏小会直接导致距离偏大（z ∝ 1/a）
    roi_pad_ratio: float = 0.10
    # PnP 与解析解距离偏差超过该比例即认为 PnP 选错解，改用解析解
    pnp_analytic_tolerance: float = 0.40
    # 椭圆长轴与检测框宽的允许相对偏差。
    # 物理依据：检测框是紧贴篮圈外缘的外接矩形，因此"圆环的长轴"必然与框宽同量级。
    # 框内有网、背板边缘等结构，它们拟合出的椭圆长轴会明显偏小，
    # 这条约束能在进入几何解算之前就把它们剔除，比事后用残差判据可靠得多。
    bbox_axis_tolerance: float = 0.35


def fit_ellipses_in_region(
    gray: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    params: DetectorParams,
) -> list[tuple]:
    """在矩形区域内拟合椭圆，返回 [(全图坐标椭圆, 面积), ...]。

    自适应 Canny 的原因：图像亮度随距离与反光剧烈变化，固定阈值在近处全是
    噪声、远处全是空洞。用区域亮度中值做基准是经典做法。
    """
    h, w = gray.shape[:2]
    x0 = max(0, int(round(x0)))
    y0 = max(0, int(round(y0)))
    x1 = min(w, int(round(x1)))
    y1 = min(h, int(round(y1)))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return []

    roi = gray[y0:y1, x0:x1]
    blur = cv2.GaussianBlur(roi, (5, 5), 0)
    med = float(np.median(blur))
    low = int(max(8.0, 0.66 * med))
    high = int(max(low + 10.0, min(255.0, 1.33 * med)))
    edges = cv2.Canny(blur, low, high)

    # 细圆管 + 视频压缩块效应会把轮廓打成虚线段，闭运算把它们接起来
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

    out: list[tuple] = []
    for cnt in contours:
        if len(cnt) < params.min_contour_points:
            continue
        area = cv2.contourArea(cnt)
        # 面积下限 120 px²：低于此值的轮廓大多是压缩噪声，拟合出的轴长不可信
        if area < 120.0:
            continue
        try:
            ell = cv2.fitEllipse(cnt)
            _, _, a, b, _ = normalize_ellipse(ell)
        except (cv2.error, ValueError, TypeError):
            continue
        if b < params.min_axis_px:
            continue
        if a / max(b, 1e-6) > params.prefilter_max_aspect:
            continue

        # 局部坐标平移回全图坐标：平移不改变轴长与倾角，只改中心
        (cx, cy), axes, ang = ell
        out.append((((cx + x0, cy + y0), axes, ang), area))
    return out


def detect_candidates(
    gray: np.ndarray,
    onnx: OnnxBasketDetector | None,
    params: DetectorParams,
) -> list[tuple]:
    """返回候选椭圆，按面积降序，最多 max_candidates_for_pnp 个。

    两种模式共用同一套拟合逻辑，只有搜索区域不同：
      - 有 ONNX：只在检测框内拟合，背景里的圆形图案不会变成候选
      - 无 ONNX：全图拟合，作为 baseline
    这样"开模型 vs 不开模型"的差异可以干净地归因于候选区域，
    正是任务书要求的"用同一份数据对照，说明它解决了什么问题"。
    """
    h, w = gray.shape[:2]
    scored: list[tuple] = []

    if onnx is not None:
        # 模型是按彩色训练的，输入灰度图需复制三通道，否则第一个卷积的统计量对不上
        bgr = gray if gray.ndim == 3 else cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        dets = onnx.detect(bgr)
        for det in dets:
            pad_x = params.roi_pad_ratio * det.width
            pad_y = params.roi_pad_ratio * det.height
            found = fit_ellipses_in_region(
                gray,
                det.x1 - pad_x,
                det.y1 - pad_y,
                det.x2 + pad_x,
                det.y2 + pad_y,
                params,
            )
            # 用框宽校验长轴：框是篮圈的外接矩形，长轴必须与框宽同量级。
            # 实测中网圈、背板边缘会给出 60 px 量级的椭圆，若不加这条约束，
            # 它们会被当成"远处的小篮筐"输出 7 m 的错误距离且每帧都自洽。
            for ell, area in found:
                _, _, a, _, _ = normalize_ellipse(ell)
                ratio = abs(2.0 * a - det.width) / max(det.width, 1e-6)
                if ratio <= params.bbox_axis_tolerance:
                    scored.append((ell, area))
    else:
        scored = fit_ellipses_in_region(gray, 0.0, 0.0, float(w), float(h), params)

    scored.sort(key=lambda x: x[0], reverse=True)
    return [e for e, _ in scored[: params.max_candidates_for_pnp]]


def estimate_pose(
    ellipse,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    radius_m: float,
    hint_tvec: np.ndarray | None = None,
    params: DetectorParams | None = None,
) -> CirclePose:
    """单个椭圆的位姿估计：长轴解析解做初值，PnP 精修，异常时回退解析解。

    三步的理由见 geometry.position_from_major_axis 与 solve_circle_pose 的注释。
    这里只负责"组合"，不重复解释几何原理。
    """
    p = params or DetectorParams()
    analytic = position_from_major_axis(ellipse, camera_matrix, radius_m)
    hint = hint_tvec if hint_tvec is not None else analytic

    pose = solve_circle_pose(
        ellipse, camera_matrix, dist_coeffs, radius_m, hint_tvec=hint
    )

    analytic_range = float(np.linalg.norm(analytic))
    if (
        not pose.valid
        or pose.range_m <= 0.0
        or abs(pose.range_m - analytic_range) / max(analytic_range, 1e-9)
        > p.pnp_analytic_tolerance
    ):
        return pose_from_major_axis(ellipse, camera_matrix, dist_coeffs, radius_m)
    return pose


def pick_best(
    candidates: list[tuple],
    poses: list[CirclePose],
    residual_reject_px: float = 25.0,
) -> tuple:
    """在多个候选中挑一个：按面积取最大，残差只用于否决。

    【为什么不是"取残差最小"——这是一个实测踩出来的坑】
      检测框内除篮圈外还有网、背板边缘、地面杂物。一个 19 px 的小斑块在 11 m 处
      投影同样自洽，PnP 残差只有 0.05 px；而真实篮圈（长半轴 139 px）的残差是
      1.40 px。若按残差选优，系统会稳定地选中小斑块并输出 11 m 的错误距离，
      而且每一帧都"看起来合法"。
      根因是：残差衡量的是"这个椭圆能否被某个圆解释"，而不是"这是不是篮圈"。
      识别"是哪个物体"是检测模型的职责，几何只负责否决明显不自洽的解。
      因此选优依据改为面积（检测框内的主结构），残差超过 residual_reject_px
      直接丢弃——它说明椭圆拟合本身失败，而不是目标不对。
    """
    best_ell, best_pose = None, None
    for ell, pose in zip(candidates, poses):
        if not pose.valid:
            continue
        if 0.0 <= pose.residual_px and pose.residual_px > residual_reject_px:
            continue
        if best_ell is None or ellipse_area_px(ell) > ellipse_area_px(best_ell):
            best_ell, best_pose = ell, pose
    return best_ell, best_pose


def build_observation(
    ellipse, pose: CirclePose, image_shape: tuple[int, int]
) -> Observation:
    """把一次成功估计转成质量指标集合，交给 status.evaluate 判定。"""
    h, w = image_shape
    obs = Observation(has_candidate=True)
    obs.aspect = ellipse_aspect(ellipse)
    obs.area_ratio = ellipse_area_px(ellipse) / max(float(h * w), 1.0)
    obs.residual_px = pose.residual_px
    obs.range_m = pose.range_m
    obs.truncated = ellipse_touches_border(ellipse, w, h)
    return obs
