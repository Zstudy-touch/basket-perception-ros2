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
    # 取 0.5 而不是更严的 0.35：实测 1203 帧，0.35 时只有 66.5% 的帧产生实测值，
    # 放宽到 0.5 提高到 73.7%，代价是相邻帧抖动从 10.5 mm 升到 13.7 mm
    # ——中值滤波已经把抖动压到厘米级，此时多换 7 个百分点的覆盖率更划算。
    # 原始取舍曲线见 docs/results.md 第 3 节。
    bbox_axis_tolerance: float = 0.50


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

    # 细圆管 + 视频压缩块效应会把轮廓打成虚线段，闭运算把它们接起来。
    # 核大小 9 而不是 5：实测同一段 600 帧视频，5x5 时框内能通过一致性约束的帧
    # 只有 68%，9x9 提高到 76%，且相邻帧长轴比中位从 1.061 降到 1.048。
    # 原因是篮圈投影只有 20~35 px 高，5x5 接不上断裂的弧段，大核才够。
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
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


class TemporalSmoother:
    """对相机系三维位置做时间中值滤波，并提供"保持帧数"。

    【为什么需要它——实测数据】
      同一段 600 帧手持视频，相邻帧的长轴长度比中位 1.048、P90 1.34。
      由于 z ∝ 1/a，这直接表现为相邻帧距离跳变约 8 cm（3.3%）。
      根因是椭圆拟合在"篮圈外缘"与"内缘"之间跳动：管径 22.5 mm 对应 9% 的轴长差，
      而侧视时短轴只有 20~35 px，两条边缘在 Canny 里常常同时存在且强度相近。
      这不是控制逻辑能修正的，只能用时间域信息压制。

    【为什么用中值而不是均值】
      均值会被偶发的错误拟合（例如某帧拟合到网上沿的圆弧）拉偏；
      中值对这类离群点免疫，且不引入额外的相位滞后。

    【代价，必须写进文档】
      窗口 5 在 30 fps 下是 167 ms，相当于引入约 80 ms 的滞后。
      对"手持缓慢移动"的场景可接受；对快速运动场景应把窗口调到 1（关闭）。

    【保持帧数的作用】
      实测 600 帧里状态翻转 67 次，绝大多数只断 1~5 帧。
      这种"闪断"不是目标真的消失了，而是椭圆拟合偶尔失败。
      允许在最近 max_hold 帧内沿用中值结果并标记为 PREDICTED，
      超过则如实回到 INVALID——这样既不骗人，也不逐帧抖动。
    """

    def __init__(self, window: int = 5, max_hold: int = 5) -> None:
        self.window = max(1, int(window))
        self.max_hold = max(0, int(max_hold))
        self._buf: list[np.ndarray] = []
        self._gap = 0  # 距最近一次有效观测经过的帧数

    def update(self, tvec: np.ndarray | None) -> tuple[np.ndarray | None, int]:
        """送入本帧观测（None 表示本帧无有效观测），返回 (中值位置, 间隔帧数)。

        间隔帧数 0 表示本帧就是有效观测；1 表示上一帧有效、本帧缺失，依此类推。
        """
        if tvec is not None:
            vec = np.asarray(tvec, dtype=np.float64).ravel()[:3]
            self._buf.append(vec)
            if len(self._buf) > self.window:
                self._buf.pop(0)
            self._gap = 0
        else:
            self._gap += 1

        if not self._buf:
            return None, self._gap

        # 逐个分量取中值：三个分量独立，且中值对单帧离群不敏感
        stacked = np.stack(self._buf, axis=0)
        median = np.median(stacked, axis=0)

        if self._gap > self.max_hold:
            # 超过保持上限后不再输出，并清空缓冲：
            # 否则目标重现时会把陈旧的中值一起带进新窗口，产生"幽灵"跳变
            self._buf.clear()
            return None, self._gap
        return median, self._gap

    def reset(self) -> None:
        self._buf.clear()
        self._gap = 0
