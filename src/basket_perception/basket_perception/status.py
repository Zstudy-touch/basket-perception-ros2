"""MEASURED / INVALID / PREDICTED 三态判定。

这是任务书"验收红线第 2 条"的落点，也是整份作业最容易丢分的地方。
绝大多数提交会把精度调上去、却把失效判据留空，导致系统在看不见目标时
仍然吐出看起来合理的数字——这在工程上比没有系统更危险。

设计原则：
  1) 每一条判据都对应一个【物理原因】，不接受"置信度低所以不可信"这类同义反复。
  2) 判据用"短板原则"合成：任何一项接近阈值，整体置信度就下降。
     不用加权平均，因为平均会让一个致命缺陷被其他好指标稀释掉。
  3) 本模块是纯函数、无 ROS 依赖，可直接用 pytest 覆盖边界值。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

STATUS_INVALID = 0
STATUS_MEASURED = 1
STATUS_PREDICTED = 2


@dataclass
class Thresholds:
    """全部判据阈值集中在此，便于扫参脚本统一遍历。

    默认值是根据结构光相机 + 手持运动场景给出的初始猜测，
    【必须】用真实 bag 通过 scripts/sweep_thresholds.py 重新标定后再写进 README。
    """

    # 长短轴比上限。超过说明斜视过陡，圆的透视信息退化，距离解开始失稳
    max_aspect: float = 3.2
    # 椭圆面积占整幅图像的比例下限：太小则拟合被噪声主导
    min_area_ratio: float = 0.002
    # 上限：太大说明目标即将出画或已经贴脸，边缘被截断会让拟合中心系统性偏移
    max_area_ratio: float = 0.45
    # 投影椭圆与观测椭圆的参数一致性残差上限（像素）
    max_residual_px: float = 4.0
    # 结构光有效量程（Astra Pro 标称 0.6~8 m，留出边界余量）
    min_range_m: float = 0.6
    max_range_m: float = 7.5
    # PnP 距离与深度图粗测距离的相对偏差上限
    max_depth_deviation: float = 0.25
    # 相邻有效观测之间的位置跳变速度上限（m/s）。默认关闭，见下方说明
    enable_jump_check: bool = False
    max_jump_speed_mps: float = 4.0


@dataclass
class Observation:
    """一次测量中可获得的全部质量指标。缺失项用 None 表示"不可得"。"""

    has_candidate: bool = False
    aspect: float = 0.0
    area_ratio: float = 0.0
    residual_px: float = -1.0
    range_m: float = -1.0
    depth_range_m: float | None = None
    tf_ok: bool = False
    jump_speed_mps: float | None = None
    # 椭圆是否被画面边界截断：可见弧段不足一整圈时，拟合中心会朝画面内侧偏移，
    # 而残差、长短轴比、面积三项都可能看起来正常，属于"结果合理但错误"的典型情形
    truncated: bool = False


@dataclass
class Verdict:
    status: int
    reason: str
    confidence: float
    # 每条判据的单独余量，供诊断话题与扫参脚本使用
    margins: dict[str, float] = field(default_factory=dict)


def _margin(value: float, limit: float) -> float:
    """value 越大越差时的归一化余量：1.0 表示理想，0.0 表示刚好触线。"""
    if limit <= 0.0:
        return 1.0
    return max(0.0, min(1.0, 1.0 - value / limit))


def _margin_band(value: float, low: float, high: float) -> float:
    """value 需落在 [low, high] 内时的余量，越靠中间越好。"""
    if value <= 0.0:
        return 0.0
    if value < low or value > high:
        return 0.0
    span = high - low
    if span <= 0.0:
        return 1.0
    # 距最近边界的相对距离，映射到 0~1
    dist = min(value - low, high - value) / (span / 2.0)
    return max(0.0, min(1.0, dist))


def evaluate(obs: Observation, th: Thresholds) -> Verdict:
    """三态判定的唯一入口。

    判据按"越根本越先查"的顺序短路，reason 返回第一条未通过的判据，
    这样录屏时观众看到的原因总是指向最本质的那个问题。
    """
    # ---- 硬前置条件：没有任何一条都不该继续 ----
    if not obs.tf_ok:
        return Verdict(
            STATUS_INVALID,
            "tf_unavailable: 查不到 base_link <- camera 的变换，位置无法表达",
            0.0,
            {"tf": 0.0},
        )

    if not obs.has_candidate:
        return Verdict(
            STATUS_INVALID,
            "no_candidate: 视野内无有效椭圆候选",
            0.0,
            {"candidate": 0.0},
        )

    # 贴边截断放在所有数值判据之前：它是"几何前提不成立"，
    # 而不是"数值质量下降"。目标部分出画时可见弧段不足一圈，
    # 拟合出的中心与轴长都不可信，此时任何数值判据都可能仍然看起来正常。
    if obs.truncated:
        return Verdict(
            STATUS_INVALID,
            "truncated_at_border: 篮圈被画面边界截断，可见弧段不足一圈，拟合中心不可信",
            0.0,
            {"truncated": 0.0},
        )

    # ---- 逐条判据，同时收集余量 ----
    m_aspect = _margin(obs.aspect, th.max_aspect)
    m_area = _margin_band(obs.area_ratio, th.min_area_ratio, th.max_area_ratio)
    # 残差为负表示"本次估计方法不产生该判据"（见 geometry.pose_from_major_axis），
    # 此时给满分余量而不是给 0，否则会把所有解析解批量误杀
    m_residual = 1.0 if obs.residual_px < 0.0 else _margin(obs.residual_px, th.max_residual_px)
    m_range = _margin_band(obs.range_m, th.min_range_m, th.max_range_m)

    margins = {
        "aspect": m_aspect,
        "area": m_area,
        "residual": m_residual,
        "range": m_range,
    }

    # 深度一致性：只在深度有效时才作为判据。结构光在细圆管上常有空洞，
    # 若因空洞而惩罚，会把大量本可用的观测误判为失效，所以"缺深度"不算错。
    if obs.depth_range_m is not None and obs.depth_range_m > 0.0 and obs.range_m > 0.0:
        dev = abs(obs.depth_range_m - obs.range_m) / obs.range_m
        m_depth = _margin(dev, th.max_depth_deviation)
        margins["depth"] = m_depth
    else:
        dev = None
        margins["depth"] = 1.0

    if obs.jump_speed_mps is not None and th.enable_jump_check:
        m_jump = _margin(obs.jump_speed_mps, th.max_jump_speed_mps)
        margins["jump"] = m_jump
    else:
        m_jump = 1.0

    # 短板原则：任何一项归零，整体即不可信
    confidence = min(margins.values()) if margins else 0.0
    confidence = max(0.02, min(0.99, confidence))

    # ---- 按严重程度短路，给出人类可读的原因 ----
    if m_range <= 0.0:
        return Verdict(
            STATUS_INVALID,
            f"range_out_of_spec: {obs.range_m:.2f} m 超出 [{th.min_range_m}, {th.max_range_m}] m",
            0.0,
            margins,
        )
    if m_aspect <= 0.0:
        return Verdict(
            STATUS_INVALID,
            f"aspect_degenerate: 长短轴比 {obs.aspect:.2f} > {th.max_aspect:.2f}，透视退化",
            0.0,
            margins,
        )
    if m_area <= 0.0:
        return Verdict(
            STATUS_INVALID,
            f"area_out_of_band: 面积占比 {obs.area_ratio:.4f} 不在 "
            f"[{th.min_area_ratio}, {th.max_area_ratio}]",
            0.0,
            margins,
        )
    if m_residual <= 0.0:
        return Verdict(
            STATUS_INVALID,
            f"residual_high: 椭圆一致性残差 {obs.residual_px:.2f} px > {th.max_residual_px}",
            0.0,
            margins,
        )
    if dev is not None and margins.get("depth", 1.0) <= 0.0:
        return Verdict(
            STATUS_INVALID,
            f"depth_inconsistent: 深度 {obs.depth_range_m:.2f} m 与 PnP "
            f"{obs.range_m:.2f} m 偏差 {dev * 100:.1f}%",
            0.0,
            margins,
        )
    if th.enable_jump_check and obs.jump_speed_mps is not None and m_jump <= 0.0:
        return Verdict(
            STATUS_INVALID,
            f"temporal_jump: 跳变速度 {obs.jump_speed_mps:.2f} m/s > {th.max_jump_speed_mps}",
            0.0,
            margins,
        )

    return Verdict(STATUS_MEASURED, "ok", confidence, margins)


def status_name(status: int) -> str:
    """给日志与 RViz 文本用的可读名称。"""
    return {
        STATUS_INVALID: "INVALID",
        STATUS_MEASURED: "MEASURED",
        STATUS_PREDICTED: "PREDICTED",
    }.get(status, "UNKNOWN")


def haversine_free_distance(p1, p2) -> float:
    """两个三维点的欧氏距离。命名带前缀是为了避免与地理距离混淆。"""
    return math.dist(tuple(p1), tuple(p2))
