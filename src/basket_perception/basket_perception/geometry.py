"""篮筐几何解算。

设计原则：本模块只做纯数学，不依赖 ROS。这样可以用 pytest 在无 ROS 环境下单测，
也便于把同一份逻辑拿去做离线扫参（scripts/sweep_thresholds.py）。

坐标系约定（与 OpenCV 一致，务必注意）：
  - 3D 点单位为米
  - 相机坐标系：x 向右、y 向下、z 向前（光轴正向）
  - 像素坐标：原点在左上角，u 向右、v 向下

为什么用"IR 图拟合椭圆 + PnP"而不是"直接读深度"：
  篮筐由细圆管构成，结构光在细结构边缘极易产生深度空洞与飞点。
  直接采样环上某点的深度，结果不可靠且无法判定何时不可靠。
  改用椭圆 + 已知内径做 PnP，尺度由实测直径保证，深度只做校验。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class CirclePose:
    """圆环位姿解算结果。"""

    rvec: np.ndarray | None
    tvec: np.ndarray | None
    residual_px: float
    range_m: float
    valid: bool
    reason: str


def normalize_ellipse(ellipse) -> tuple[float, float, float, float, float]:
    """把 cv2.fitEllipse 的输出统一成 (cx, cy, 长半轴 a, 短半轴 b, 长轴倾角 ang_deg)。

    为什么要统一：fitEllipse 返回的 RotatedRect 中 size.width 与 size.height
    并不保证 size.width 一定是长轴，不同 OpenCV 版本/输入下可能互换。
    如果直接用 width 当长轴，长短轴比就会在 1 附近来回跳，判据全部失效。
    """
    (cx, cy), (w, h), ang = ellipse
    if w >= h:
        a, b = w / 2.0, h / 2.0
        long_axis_deg = ang
    else:
        # width 实际是短轴，长轴与之相差 90 度
        a, b = h / 2.0, w / 2.0
        long_axis_deg = ang + 90.0
    return float(cx), float(cy), float(a), float(b), float(long_axis_deg % 180.0)


def circle_object_points(radius: float, n: int = 36) -> np.ndarray:
    """生成 3D 圆上的采样点，圆位于 z=0 平面，圆心在原点。

    n 取 36：椭圆周长的采样密度足够让 IPPE 稳定，同时计算量可忽略。
    再小（如 8）会让 IPPE 对椭圆拟合噪声过度敏感。
    """
    theta = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.stack(
        [radius * np.cos(theta), radius * np.sin(theta), np.zeros(n)], axis=1
    ).astype(np.float64)


def ellipse_sample_points(ellipse, n: int = 36) -> np.ndarray:
    """在观测椭圆上均匀采样 2D 点。

    注意：这里采样的起始角与 3D 圆的起始角并不保证对应同一个物理点。
    但本模块不使用"点对点重投影误差"，而是用"投影后的椭圆参数与观测椭圆
    参数的差异"作为残差（见 consistency_residual），因此对点序不敏感。
    这也是本实现比教科书式 PnP 更稳健的原因。
    """
    cx, cy, a, b, ang_deg = normalize_ellipse(ellipse)
    t = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    x = a * np.cos(t)
    y = b * np.sin(t)
    # 像素坐标系 y 轴向下，此处用标准旋转矩阵即可，方向与图像一致
    ca, sa = math.cos(math.radians(ang_deg)), math.sin(math.radians(ang_deg))
    u = cx + x * ca - y * sa
    v = cy + x * sa + y * ca
    return np.stack([u, v], axis=1).astype(np.float64)


def consistency_residual(obs_ellipse, proj_ellipse) -> float:
    """计算观测椭圆与投影椭圆的参数一致性残差（单位：像素）。

    为什么不用点对点重投影误差：
      圆投影成椭圆后，椭圆参数化的起始点与 3D 圆参数化的起始点无法可靠对应，
      强行配对会让残差里混入一个纯旋转的假误差，导致判据误杀。
      改用中心距 + 长轴差 + 短轴差 的加权和，物理意义明确且与点序无关。

    权重 0.5 / 0.25 / 0.25：中心位置是我们最终要输出的量，权重最高；
    轴长反映尺度与距离，权重各半。
    """
    c1x, c1y, a1, b1, _ = normalize_ellipse(obs_ellipse)
    c2x, c2y, a2, b2, _ = normalize_ellipse(proj_ellipse)
    d_center = math.hypot(c1x - c2x, c1y - c2y)
    d_a = abs(a1 - a2)
    d_b = abs(b1 - b2)
    return 0.5 * d_center + 0.25 * d_a + 0.25 * d_b


def solve_circle_pose(
    ellipse,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    radius_m: float,
    n: int = 36,
    hint_tvec: np.ndarray | None = None,
) -> CirclePose:
    """由单个椭圆 + 已知圆半径解算圆在位姿（相机坐标系下）。

    使用 cv2.solvePnPGeneric + SOLVEPNP_IPPE：
      - IPPE 专门针对平面目标，比 ITERATIVE 在点少时更稳定
      - Generic 版本会返回全部候选解（通常 2 个），其中一个是"镜像解"（z<0）
        必须显式剔除，否则会得到目标在相机背后的荒谬结果

    【为什么还需要 hint_tvec —— 透视二义性】
      剔除镜像解之后，通常仍剩两个解。二者的投影椭圆几乎完全重合，
      任何基于图像相似度的判据（重投影误差、椭圆参数一致性）都无法区分它们。
      实测（test_geometry_synthetic.py）：倾角 20 度时两解位置相差 7.6 mm，
      40 度时相差 16.1 mm，而二者的残差差异小于 0.01 px。

      这是单目观测圆目标的固有性质，不是实现缺陷：一个略斜且略远的圆，
      与一个更正且略近的圆，投影到图像上可以完全一致。
      破解只能依靠帧间信息，因此引入 hint_tvec（上一帧的有效解，已变换到相机系）。
      无 hint 时退回确定性 tie-break，保证同一份数据的输出可复现。
    """
    obj_pts = circle_object_points(radius_m, n)
    img_pts = ellipse_sample_points(ellipse, n)

    try:
        ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(
            obj_pts,
            img_pts,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_IPPE,
        )
    except cv2.error as exc:
        # OpenCV 在点共线/退化时会抛异常，属于正常输入异常，不应让节点崩溃
        return CirclePose(None, None, -1.0, -1.0, False, f"pnp_exception: {exc.code}")

    if not ok or not rvecs:
        return CirclePose(None, None, -1.0, -1.0, False, "pnp_no_solution")

    candidates: list[CirclePose] = []
    for rvec, tvec in zip(rvecs, tvecs):
        rvec = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
        tvec = np.asarray(tvec, dtype=np.float64).reshape(3, 1)

        # 剔除镜像解：目标必须位于相机前方
        if tvec[2, 0] <= 0.0:
            continue

        proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, camera_matrix, dist_coeffs)
        proj = proj.reshape(-1, 2)
        if proj.shape[0] < 5:
            continue

        try:
            proj_ellipse = cv2.fitEllipse(proj.astype(np.float32))
        except cv2.error:
            continue

        residual = consistency_residual(ellipse, proj_ellipse)
        # 距离用 tvec 的模长而非 z 分量：斜视时 z 分量会低估真实距离
        dist = float(np.linalg.norm(tvec))
        candidates.append(CirclePose(rvec, tvec, residual, dist, True, "ok"))

    if not candidates:
        return CirclePose(None, None, -1.0, -1.0, False, "pnp_all_solutions_behind")

    if len(candidates) == 1:
        return candidates[0]

    if hint_tvec is not None:
        hint = np.asarray(hint_tvec, dtype=np.float64).ravel()[:3]
        return min(candidates, key=lambda c: float(np.linalg.norm(c.tvec.ravel() - hint)))

    # 无 hint 时的确定性 tie-break：
    # 残差差异小于 0.05 px 视为"图像上不可区分"，改选 z 分量较大者。
    # 依据是对同一椭圆，"更远且更斜"的解与观测的真实几何更一致；
    # 这条规则的经验性已在 README 第 3.6 节如实说明，不假装它是理论最优。
    best = min(candidates, key=lambda c: c.residual_px)
    rivals = [c for c in candidates if c.residual_px - best.residual_px < 0.05]
    if len(rivals) > 1:
        best = max(rivals, key=lambda c: c.tvec[2, 0])
    return best


def range_from_ellipse_area(
    ellipse, camera_matrix: np.ndarray, radius_m: float
) -> float:
    """用椭圆面积粗估距离（米），仅作诊断对照，不要用于输出。

    推导与实测结论（数字来自 test_geometry_synthetic.py，非估计）：
      圆投影后 a*b = (f*R/z)^2 * cos(theta)，theta 为圆平面法向与光轴夹角。
      反解得 z_est = f*R/sqrt(a*b) = z_true / sqrt(cos(theta))。
      因 cos(theta) <= 1，故 z_est >= z_true —— 本式【高估】距离。
      40 度斜视实测高估 14%（3.42 m vs 真值 3.00 m）；正对时误差可忽略。

    需要留意的认知陷阱：先验直觉容易认为"投影变小 => 以为更远 => 高估"，
    但这与"面积缩小是因为倾斜而非距离"是两回事，两者叠加后方向相反。
    此处以实测为准，保留本函数作为"已知有偏"的对照量。
    """
    _, _, a, b, _ = normalize_ellipse(ellipse)
    ab = max(a * b, 1e-6)
    f = math.sqrt(float(camera_matrix[0, 0]) * float(camera_matrix[1, 1]))
    return f * radius_m / math.sqrt(ab)


def range_from_ellipse_major_axis(
    ellipse, camera_matrix: np.ndarray, radius_m: float
) -> float:
    """用长半轴粗估距离，比面积法稳健，可作为 PnP 失败时的兜底距离。

    推导：设倾斜主要绕图像的一个轴发生，则另一个方向的轴长被压缩 cos(theta)，
    而长轴方向的投影尺寸不受倾斜影响：a = f*R/z，故 z = f*R/a。
    实测 40 度斜视误差 < 1%（面积法同条件高估 14%）。

    适用前提：倾斜发生在一个方向上。绕光轴滚转不改变任何轴长，因此该前提
    在绝大多数真实取景下成立；仅在"复合倾斜 + 极端角度"下才需回退到 PnP。
    """
    _, _, a, _, _ = normalize_ellipse(ellipse)
    f = math.sqrt(float(camera_matrix[0, 0]) * float(camera_matrix[1, 1]))
    return f * radius_m / max(a, 1e-6)


def ellipse_aspect(ellipse) -> float:
    """长短轴比。接近 1 表示正对，越大表示斜视越严重。

    斜视过大时圆的透视信息退化，PnP 的距离解会快速失稳，
    这是必须触发 INVALID 的物理原因，而不是主观判断。
    """
    _, _, a, b, _ = normalize_ellipse(ellipse)
    return a / max(b, 1e-6)


def position_from_center_and_axis(
    cx: float, cy: float, semi_major_px: float,
    camera_matrix: np.ndarray, radius_m: float,
) -> np.ndarray:
    """由"圆心像素坐标 + 长半轴像素长度"解析求三维位置（相机坐标系，米）。

    与 position_from_major_axis 的区别只是长半轴由外部给定，
    因为本项目实测发现：检测框宽度比椭圆拟合的长轴更稳定（相邻帧比 1.018 vs 1.048，
    P90 1.054 vs 1.34），而拟合轴偶尔会锁到篮圈内部的小轮廓上、偏小 30%。
    因此尺度改由检测框提供，椭圆只负责给出亚像素中心。
    """
    fx = float(camera_matrix[0, 0])
    fy = float(camera_matrix[1, 1])
    cx0 = float(camera_matrix[0, 2])
    cy0 = float(camera_matrix[1, 2])
    z = fx * radius_m / max(semi_major_px, 1e-6)
    x = (cx - cx0) * z / fx
    y = (cy - cy0) * z / fy
    return np.array([[x], [y], [z]], dtype=np.float64)


def position_from_major_axis(
    ellipse, camera_matrix: np.ndarray, radius_m: float
) -> np.ndarray:
    """由"长轴定距离 + 中心定方位"解析求出圆心三维位置（相机坐标系，米）。

    【为什么这是本项目的主解算路径】
      真实取景里篮圈常常接近侧视：本项目的实测视频长短轴比在 3.0~5.5 之间，
      对应圆平面法向与光轴夹角约 70~80 度。在这种姿态下：
        - 短轴只剩 20~35 px，椭圆的面积与短轴完全被像素噪声主导；
        - IPPE 的两个候选解投影几乎重合，图像上不可区分，选解只能靠先验。
      而长轴方向不受倾斜影响（a = f*R/z），因此"长轴定距离、中心定方位"
      在侧视下依然是良态的。这不是降低精度，而是选择唯一良态的那条路径。

    与 PnP 的关系：本函数给出初值与兜底；PnP 在此基础上修正主点偏移、
    径向畸变与"目标不在画面中心"带来的斜视耦合误差。二者互为校验，
    偏差过大本身就说明椭圆拟合不可信（见 status 的 residual 判据）。

    返回 3x1 数组，可直接作为 solve_circle_pose 的 hint_tvec。
    """
    cx, cy, a, _, _ = normalize_ellipse(ellipse)
    # a = f*R/z  =>  z = f*R/a ；用 fx 而非 sqrt(fx*fy)，因为长轴方向的
    # 比例因子就是 fx（像素为正方形时 fx≈fy，非正方形像素才会不同）
    return position_from_center_and_axis(cx, cy, a, camera_matrix, radius_m)


def pose_from_major_axis(
    ellipse,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    radius_m: float,
) -> CirclePose:
    """把解析解包装成 CirclePose，供"PnP 失败时兜底"使用。

    残差记为 -1.0，含义是【未评估】而不是【残差为零】：
      本方法刻意不建模倾斜姿态（假设圆面正对光轴来定位中心），
      因此无法给出"投影椭圆与观测椭圆是否一致"的完整残差。
      若强行用正对假设去算残差，短轴会差一倍，反而会误判为拟合失败。
      status.evaluate 把负残差视为"该项不可得"，不参与短板判定。
      这是本模块唯一允许缺失的判据，理由写在 README 的判据表里。
    """
    tvec = position_from_major_axis(ellipse, camera_matrix, radius_m)
    # 姿态用"正对光轴"占位：下游只用 tvec，rvec 仅用于可视化时的坐标轴朝向
    rvec = np.zeros((3, 1), dtype=np.float64)
    return CirclePose(rvec, tvec, -1.0, float(np.linalg.norm(tvec)), True, "major_axis")


def ellipse_touches_border(ellipse, width: int, height: int, margin_px: float = 2.0) -> bool:
    """判断椭圆是否被画面边界截断（贴边）。

    为什么必须单独判据：篮圈部分出画时，可见弧段不足一整圈，拟合出的椭圆
    中心会朝画面内侧系统性偏移——而残差、长短轴比、面积三项都可能看起来正常。
    这是"结果看起来合理但实际错误"的典型情形，必须显式拦截。
    距离阈值 2 px：考虑椭圆拟合本身的抖动，贴边 2 px 以内即视为被截断。
    """
    cx, cy, a, b, ang_deg = normalize_ellipse(ellipse)
    # 用外接矩形近似判断：旋转椭圆的精确包围盒公式虽可写，但对"是否贴边"
    # 这个二值判断没有必要，外接矩形已经足够保守
    ca = abs(math.cos(math.radians(ang_deg)))
    sa = abs(math.sin(math.radians(ang_deg)))
    half_w = math.sqrt((a * ca) ** 2 + (b * sa) ** 2)
    half_h = math.sqrt((a * sa) ** 2 + (b * ca) ** 2)
    return (
        cx - half_w <= margin_px
        or cy - half_h <= margin_px
        or cx + half_w >= width - 1 - margin_px
        or cy + half_h >= height - 1 - margin_px
    )



def ellipse_area_px(ellipse) -> float:
    """椭圆面积（像素平方），用于判断目标过小（噪声主导）或过大（出画风险）。"""
    _, _, a, b, _ = normalize_ellipse(ellipse)
    return math.pi * a * b
