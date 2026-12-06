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
    ellipse_touches_border,
    ellipse_area_px,
    ellipse_aspect,
    ellipse_touches_border,
    normalize_ellipse,
    pose_from_major_axis,
    position_from_center_and_axis,
    position_from_major_axis,
    solve_circle_pose,
)
from basket_perception.onnx_detector import OnnxBasketDetector
from basket_perception.status import Observation


@dataclass
class Candidate:
    """一个候选椭圆及其来源信息。

    带上 bbox_width 是为了让选优阶段能用"检测框宽度"这个先验。
    只传椭圆本身的话，选优只能比较面积或残差，而两者在实测中都会被
    "尺寸差 40% 但同样自洽"的伪目标骗过（见 pick_best 的注释）。
    """

    ellipse: tuple
    area: float
    bbox_width: float | None = None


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
    scored: list[Candidate] = []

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
                    scored.append(Candidate(ell, area, float(det.width)))
    else:
        scored = [
            Candidate(ell, area, None)
            for ell, area in fit_ellipses_in_region(gray, 0.0, 0.0, float(w), float(h), params)
        ]

    scored.sort(key=lambda c: c.area, reverse=True)
    return scored[: params.max_candidates_for_pnp]


def pose_from_box(det, camera_matrix: np.ndarray, radius_m: float) -> CirclePose:
    """完全由检测框构造椭圆的几何解：框中心定方位，框宽定尺度。

    【为什么用框而不是拟合结果——实测对比】
      同一段 450 帧视频，相邻帧横向抖动中位：
        椭圆中心 + 框宽：|Δx| 19.8 mm, |Δy| 8.8 mm
        框中心   + 框宽：|Δx| 11.5 mm, |Δy| 7.5 mm
      框中心在两个方向上都更好。原因是我原先"椭圆中心是亚像素级所以更准"的判断
      漏掉了一个前提：亚像素精度只在拟合锁对了目标时成立。拟合偶尔锁到篮圈内部
      更小的闭合轮廓时，不仅轴长偏小，中心也会偏，反而比框中心更抖。

    【构造依据】
      椭圆的轴对齐包围矩形，四条边各与椭圆相切于一点，切点正是四条边的中点。
      因此"中心取框中心、半轴取 (w/2, h/2)、长轴水平"是唯一满足这一点的椭圆。
      距离只需要长半轴：z = f·R/(w/2)。

      前提：长轴水平。实测本视频长轴偏离水平中位 2.0°、P90 4.7°，误差可忽略；
      若拍摄时手机有明显滚转，w/2 会大于真实半轴，距离被低估，需重新确认。

    返回的 tvec 在相机坐标系，rvec 置零（本方法不估计姿态），残差记 -1（未评估）。
    """
    cx = 0.5 * (det.x1 + det.x2)
    cy = 0.5 * (det.y1 + det.y2)
    tvec = position_from_center_and_axis(
        cx, cy, max(0.5 * det.width, 1e-6), camera_matrix, radius_m
    )
    return CirclePose(
        np.zeros((3, 1), dtype=np.float64),
        tvec,
        -1.0,
        float(np.linalg.norm(tvec)),
        True,
        "geom:box_tangency",
    )


def observation_from_box(
    det, image_shape: tuple[int, int], range_m: float = -1.0
) -> Observation:
    """由检测框构造质量指标。

    与椭圆路径的差别：没有"椭圆一致性残差"可用，改用框自身的形状指标。
    框的宽高比是圆投影长短轴比的单调函数，同样能反映斜视程度；
    框贴边同样意味着目标被截断，判据含义不变。
    """
    h, w = image_shape
    obs = Observation(has_candidate=True)
    obs.aspect = float(det.width) / max(float(det.height), 1e-6)
    obs.area_ratio = float(det.width * det.height) / max(float(h * w), 1.0)
    # 无残差可评估：-1 会被 status 视为"该项不可得"，不参与短板判定
    obs.residual_px = -1.0
    # range_m 必须显式传入：留 -1 会被 status 判为"超出量程"，
    # 症状是所有帧都 INVALID 且原因全是 range_out_of_spec
    obs.range_m = float(range_m)
    obs.truncated = (
        det.x1 <= 2.0
        or det.y1 <= 2.0
        or det.x2 >= w - 1 - 2.0
        or det.y2 >= h - 1 - 2.0
    )
    return obs


def estimate_pose(
    ellipse,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    radius_m: float,
    hint_tvec: np.ndarray | None = None,
    params: DetectorParams | None = None,
    scale_axis_px: float | None = None,
) -> CirclePose:
    """单个椭圆的位姿估计：解析解定尺度，PnP 给姿态与残差。

    【尺度来源：优先用检测框宽度，而不是拟合出的长轴】
      实测 450 帧，相邻帧的相对变化：
        检测框宽度：中位 1.018，P90 1.054
        拟合长轴  ：中位 1.048，P90 1.340
      拟合长轴偶尔会锁到篮圈内部的小轮廓上，偏小 30%，导致距离在 2.9 m 与 4.0 m
      之间逐帧跳变。检测框是模型的回归输出，虽粗糙但不存在这类"锁错目标"的失效。
      因此：框宽定尺度，椭圆定亚像素中心，拟合轴只用于一致性校验。
      无检测框（全图基线）时才退回用拟合长轴。

    PnP 仍然参与，但只提供姿态与椭圆一致性残差，不参与定位——
    侧视 77 度时它的距离解本来就是病态的。
    """
    p = params or DetectorParams()
    if scale_axis_px and scale_axis_px > 0.0:
        cx, cy, _, _, _ = normalize_ellipse(ellipse)
        analytic = position_from_center_and_axis(
            cx, cy, 0.5 * scale_axis_px, camera_matrix, radius_m
        )
    else:
        analytic = position_from_major_axis(ellipse, camera_matrix, radius_m)
    hint = hint_tvec if hint_tvec is not None else analytic

    pose = solve_circle_pose(
        ellipse, camera_matrix, dist_coeffs, radius_m, hint_tvec=hint
    )

    analytic_range = float(np.linalg.norm(analytic))

    if not pose.valid:
        # PnP 完全失败时，仍有解析解可用；但此时没有残差，判据会自动跳过该项
        return pose_from_major_axis(ellipse, camera_matrix, dist_coeffs, radius_m)

    # 【输出用解析解的 tvec，不用 PnP 的】
    # PnP 在 77 度侧视下距离解是病态的：实测它与解析解的中位偏差 2.1%、P90 6.5%，
    # 且两解随帧交替，是后段逐帧跳变的直接来源之一。
    # 姿态（rvec）仍取 PnP 的结果，供可视化与后续扩展使用；
    # 残差也取 PnP 的，因为它是"椭圆拟合是否自洽"的度量，与尺度来源无关。
    reason = "scale:bbox+pnp_orient" if scale_axis_px else "scale:ellipse+pnp_orient"
    return CirclePose(
        pose.rvec,
        analytic,
        pose.residual_px,
        analytic_range,
        True,
        reason,
    )


def pick_best(
    candidates: list[Candidate],
    poses: list[CirclePose],
    residual_reject_px: float = 25.0,
) -> tuple[Candidate | None, CirclePose | None]:
    """在多个候选中挑一个：取"长轴最接近检测框宽"的那个。

    【为什么是这条规则——两次实测都指向它】
      第一次错用"残差最小"：网圈的残差 0.05 px 反而小于真实篮圈 1.40 px，
      系统会稳定选中网圈并输出 11 m，且每帧自洽、无判据报警。
      改用"面积最大"后，前半段正常，但视频后段出现 2.9 m 与 4.0 m 之间逐帧跳变：
      框内存在两个尺寸相差约 40% 的椭圆，两者都通过宽松的一致性约束，
      面积大的那个并不总是篮圈。

      根因是前两条规则都在用"椭圆自身"的性质判断"它是不是目标"。
      而"是不是目标"由检测框给出：框紧贴篮圈外缘，因此【椭圆长轴必须最接近框宽】。
      实测 887 个有效帧里，正确候选的 (2a − 框宽)/框宽 中位数是 0.004，
      这一先验的强度远高于面积或残差。

      残差仍然保留，但只作为否决条件（>25 px 说明拟合本身失败）。
    """
    best: tuple[Candidate | None, CirclePose | None] = (None, None)
    best_score = float("inf")

    for cand, pose in zip(candidates, poses):
        if not pose.valid:
            continue
        if 0.0 <= pose.residual_px and pose.residual_px > residual_reject_px:
            continue

        _, _, a, _, _ = normalize_ellipse(cand.ellipse)
        if cand.bbox_width and cand.bbox_width > 0.0:
            score = abs(2.0 * a - cand.bbox_width) / cand.bbox_width
        else:
            # 无检测框（全图基线）时没有先验，退回面积最大
            score = -cand.area

        if score < best_score:
            best_score = score
            best = (cand, pose)
    return best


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
