"""篮筐感知节点：IR 图检测椭圆 -> PnP 求位姿 -> 变换到 base_link -> 三态发布。

为什么用 IR 而不是彩色：
  Astra Pro 是"结构光深度 + 独立 UVC 彩色"的拼装结构，彩色与深度【没有硬件同步】。
  相机一旦运动，彩色帧与深度帧之间就存在数十毫秒的错位，用它算出的位置会随
  运动速度产生系统性偏差。IR 图与深度图同光心、同时间戳，天然零错位，
  因此检测链路建在 IR 上，彩色仅作对照实验用。

话题约定：
  订阅 ir_topic / depth_topic / info_topic（默认对应 Astra Pro 的 IR、深度与内参）
  发布 ~/target (BasketTarget) 与 ~/marker (visualization_msgs/Marker)
"""

from __future__ import annotations

import csv
import math

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.duration import Duration
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from tf2_geometry_msgs import do_transform_point
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker

from basket_perception.onnx_detector import OnnxBasketDetector
from basket_perception.pipeline import (
    DetectorParams,
    TemporalSmoother,
    build_observation,
    detect_candidates as pipeline_detect_candidates,
    estimate_pose,
    fit_ellipses_in_region as pipeline_fit_ellipses,
    observation_from_box,
    pick_best,
    pose_from_box,
)
from basket_perception.status import (
    STATUS_INVALID,
    STATUS_MEASURED,
    STATUS_PREDICTED,
    Observation,
    Thresholds,
    evaluate,
    status_name,
)
from basket_perception_msgs.msg import BasketTarget


class BasketDetector(Node):
    def __init__(self) -> None:
        super().__init__("basket_detector")

        # ---------- 话题与坐标系 ----------
        self.declare_parameter("ir_topic", "/camera/ir/image_raw")
        self.declare_parameter("depth_topic", "/camera/depth/image_raw")
        self.declare_parameter("info_topic", "/camera/ir/camera_info")
        self.declare_parameter("target_frame", "base_link")
        self.declare_parameter("camera_frame", "camera_depth_optical_frame")
        self.declare_parameter("sync_slop_s", 0.02)
        # 输入是否为压缩图像（sensor_msgs/CompressedImage）。
        # 手机视频转成的 bag 必然用压缩格式：1080p 的 bgr8 原始图每帧 6.2 MB，
        # 30 fps 下 1 分钟就是 11 GB，不可行；JPEG 压缩后约 200 KB/帧，差两个数量级。
        self.declare_parameter("compressed_input", False)

        # ---------- 实物尺寸（必须现场实测后填入；本仓库的实测值见 docs/report.md 第 1 节） ----------
        # 【尺度基准用外径而不是内径】拟合出的椭圆是篮圈的【外轮廓】——
        # 检测框紧贴外缘、Canny 找到的最强闭合边缘也是外缘与背景的边界。
        # 本篮圈实测外径 0.495 m、内径 0.450 m，管径 22.5 mm。
        # 若误用内径做尺度，距离会系统性高估 0.495/0.450 - 1 ≈ 10%，
        # 且这个偏差在任何残差判据里都看不出来，只能靠记录测量方式避免。
        self.declare_parameter("basket_outer_diameter_m", 0.495)
        # 内径与管径只用于交叉核对与文档，不参与尺度解算
        self.declare_parameter("basket_inner_diameter_m", 0.450)
        # 0 表示按图像编码自动判断；16UC1 一般为毫米，32FC1 为米
        self.declare_parameter("depth_scale", 0.0)

        # ---------- 检测参数 ----------
        self.declare_parameter("max_candidates_for_pnp", 5)
        self.declare_parameter("min_contour_points", 30)
        self.declare_parameter("min_axis_px", 12.0)
        self.declare_parameter("prefilter_max_aspect", 5.0)
        # 椭圆长轴与检测框宽的允许相对偏差。这是对覆盖率影响最大的一个阈值，
        # 必须可调：实测 0.35/0.50/0.70 对应实测帧占比 66.5%/73.7%/86.5%，
        # 取舍曲线见 docs/results.md 第 3 节。
        self.declare_parameter("bbox_axis_tolerance", 0.50)

        # ---------- ONNX 检测模型（可选） ----------
        # 开启后模型只负责"给出候选区域"，精确几何仍由椭圆拟合 + PnP 完成。
        # 这样既能压制背景误检，又保留亚像素精度与可解释的残差。
        # 模型加载失败不会让节点退出，而是自动回退到全图几何检测——
        # 回放演示时不应因为一个可选模块挂掉而全场黑屏。
        self.declare_parameter("use_onnx", False)
        self.declare_parameter("onnx_model", "")
        self.declare_parameter("onnx_conf", 0.35)
        self.declare_parameter("onnx_iou", 0.45)
        self.declare_parameter("onnx_input_size", 0)
        # auto / xyxy6 / yolov5 / yolov8
        self.declare_parameter("onnx_format", "auto")
        # 逗号分隔的类别 id，留空表示全部类别
        self.declare_parameter("onnx_class_ids", "")

        # ---------- 判据阈值（与 status.Thresholds 一一对应） ----------
        self.declare_parameter("max_aspect", 3.2)
        self.declare_parameter("min_area_ratio", 0.002)
        self.declare_parameter("max_area_ratio", 0.45)
        self.declare_parameter("max_residual_px", 4.0)
        self.declare_parameter("min_range_m", 0.6)
        self.declare_parameter("max_range_m", 7.5)
        self.declare_parameter("max_depth_deviation", 0.25)
        self.declare_parameter("enable_jump_check", False)
        self.declare_parameter("max_jump_speed_mps", 4.0)

        # ---------- 时间域 ----------
        # 中值窗口。实测相邻帧长轴比中位 1.048（即距离跳变约 3.3%），
        # 窗口 3 可把抖动压到 0.2%，代价是引入约 2 帧（67 ms）滞后。
        # 置 1 即关闭平滑，用于对照实验。
        self.declare_parameter("temporal_median_window", 5)
        # 允许沿用上次结果的最大帧数。实测 600 帧内状态闪断 67 次、多为 1~5 帧，
        # 这段窗口内输出 PREDICTED 而不是逐帧翻 INVALID；超过即如实报 INVALID。
        self.declare_parameter("max_hold_frames", 5)

        # ---------- 其它 ----------
        self.declare_parameter("tf_timeout_s", 0.05)
        self.declare_parameter("log_every_n", 15)
        # 逐帧指标落盘路径。留空表示不记录。
        # 为什么要这个开关：阈值标定需要"同一份数据、不同阈值"重算，
        # 若每次都重新跑一遍图像处理，一轮扫参要几十分钟且不可复现。
        # 把每帧的质量指标先落成 CSV，扫参就退化成纯数值计算，秒级完成。
        self.declare_parameter("metrics_csv", "")

        self.camera_frame = self._p("camera_frame")
        self.target_frame = self._p("target_frame")
        # 尺度半径取外径的一半：与 pipeline 拟合的外轮廓对应，见上方注释
        self.radius_m = 0.5 * float(self._p("basket_outer_diameter_m"))

        # 检测参数集中成一个值对象，传给 pipeline；这样节点与离线脚本
        # 用的是同一组阈值，不会出现"回放与评估结果不一致"
        self._dparams = DetectorParams(
            min_contour_points=int(self._p("min_contour_points")),
            min_axis_px=float(self._p("min_axis_px")),
            prefilter_max_aspect=float(self._p("prefilter_max_aspect")),
            max_candidates_for_pnp=int(self._p("max_candidates_for_pnp")),
            bbox_axis_tolerance=float(self._p("bbox_axis_tolerance")),
        )

        self.smoother = TemporalSmoother(
            window=int(self._p("temporal_median_window")),
            max_hold=int(self._p("max_hold_frames")),
        )

        self.th = Thresholds(
            max_aspect=float(self._p("max_aspect")),
            min_area_ratio=float(self._p("min_area_ratio")),
            max_area_ratio=float(self._p("max_area_ratio")),
            max_residual_px=float(self._p("max_residual_px")),
            min_range_m=float(self._p("min_range_m")),
            max_range_m=float(self._p("max_range_m")),
            max_depth_deviation=float(self._p("max_depth_deviation")),
            enable_jump_check=bool(self._p("enable_jump_check")),
            max_jump_speed_mps=float(self._p("max_jump_speed_mps")),
        )

        self.bridge = CvBridge()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # ONNX 检测模型（可选）。失败时只降级不退出，见参数区注释。
        self._onnx: OnnxBasketDetector | None = None
        if bool(self._p("use_onnx")):
            model_path = str(self._p("onnx_model")).strip()
            raw_ids = str(self._p("onnx_class_ids")).strip()
            class_ids = (
                [int(v) for v in raw_ids.split(",") if v.strip()] if raw_ids else None
            )
            if not model_path:
                self.get_logger().error("use_onnx=true 但 onnx_model 为空，回退到全图几何检测")
            else:
                try:
                    self._onnx = OnnxBasketDetector(
                        model_path=model_path,
                        conf_thres=float(self._p("onnx_conf")),
                        iou_thres=float(self._p("onnx_iou")),
                        input_size=int(self._p("onnx_input_size")),
                        output_format=str(self._p("onnx_format")),
                        class_ids=class_ids,
                    )
                    self.get_logger().info(self._onnx.describe())
                except Exception as exc:  # 模型缺失/损坏/算子不支持都可能抛
                    self.get_logger().error(f"ONNX 加载失败，回退到全图几何检测: {exc}")

        self.pub_target = self.create_publisher(BasketTarget, "~/target", 10)
        self.pub_marker = self.create_publisher(Marker, "~/marker", 10)

        self._frame_count = 0
        self._last_measured_xyz: tuple[float, float, float] | None = None
        self._last_measured_stamp = None
        # 上一帧在相机系下的解，作为下一帧 PnP 选解的帧间先验。
        # 单帧观测存在透视二义性，两个候选解的投影几乎完全重合、无法用图像区分，
        # 实测无先验时误差可达 10 mm 且随倾角非单调（选解会跳），有先验时可压到 4 mm 内。
        self._last_tvec_cam: np.ndarray | None = None

        # 指标 CSV：写模式打开、表头固定，扫参脚本按列名读取，不依赖列序
        self._csv_file = None
        self._csv_writer = None
        csv_path = str(self._p("metrics_csv")).strip()
        if csv_path:
            self._csv_file = open(csv_path, "w", newline="", encoding="utf-8")
            self._csv_writer = csv.writer(self._csv_file)
            self._csv_writer.writerow(
                [
                    "stamp_sec",
                    "has_candidate",
                    "aspect",
                    "area_ratio",
                    "residual_px",
                    "range_m",
                    "depth_range_m",
                    "tf_ok",
                    "jump_speed_mps",
                    "status",
                    "confidence",
                    "reason",
                ]
            )
            self.get_logger().info(f"逐帧指标将写入 {csv_path}")

        # 单目 / RGB-D 自适应：depth_topic 留空即进入单目模式。
        # 这样同一份代码既能吃深度相机，也能吃任意 UVC 摄像头（含笔记本内置摄像头），
        # 切换只改参数、不改代码——这是"一套代码两种数据源"的关键前提。
        # 单目模式的代价：环带深度校验停用，判据由六条降为五条，
        # 尺度完全依赖外径的实测精度（本篮圈 0.495 m），量错 1 mm 在 4 m 处就是 8 mm。
        depth_topic = str(self._p("depth_topic")).strip()
        self._mono = not depth_topic

        # 订阅类型必须在建订阅时静态确定，无法在回调里再分辨，
        # 因此用参数切换而不是运行时探测——这是 ROS 2 的类型约束，不是设计选择
        self._compressed = bool(self._p("compressed_input"))
        img_cls = CompressedImage if self._compressed else Image

        subs = [Subscriber(self, img_cls, self._p("ir_topic"))]
        if not self._mono:
            subs.append(Subscriber(self, Image, depth_topic))
        subs.append(Subscriber(self, CameraInfo, self._p("info_topic")))

        self.sync = ApproximateTimeSynchronizer(
            subs, queue_size=5, slop=float(self._p("sync_slop_s"))
        )
        self.sync.registerCallback(self._on_images_synced)

        mode = "单目（无深度，环带校验停用）" if self._mono else "RGB-D"
        self.get_logger().info(
            f"basket_detector 就绪 | {mode} | 内径 {2 * self.radius_m:.3f} m | "
            f"{self.camera_frame} -> {self.target_frame}"
        )

    # ------------------------------------------------------------------ 工具
    def _p(self, name: str):
        return self.get_parameter(name).value

    @staticmethod
    def _depth_to_meters(depth_img: np.ndarray, encoding: str, scale: float) -> np.ndarray:
        """把深度图统一成 float32 米单位。

        为什么要显式区分编码：16UC1 是毫米（部分驱动是 0.1 mm），32FC1 是米。
        混用会让距离差 1000 倍，而症状只是"目标跑到很远的地方"，极难排查。
        """
        if scale > 0.0:
            return depth_img.astype(np.float32) * scale
        if encoding in ("16UC1", "mono16"):
            return depth_img.astype(np.float32) * 0.001
        return depth_img.astype(np.float32)

    def _ring_depth(self, depth_m: np.ndarray, ellipse) -> float | None:
        """取椭圆环带上的有效深度中值，作为与 PnP 距离交叉校验的独立证据。

        为什么取"环带"而不是"环内"：篮筐中心是空的，环内看到的是背景，
        其深度必然大于环本身，用它做校验会系统性误判。
        环带取椭圆轮廓线附近若干像素，正好落在圆管上。
        若该区域因结构光空洞而几乎没有有效值，返回 None（不惩罚），
        因为"缺深度"不等于"算错了"。
        """
        mask = np.zeros(depth_m.shape, dtype=np.uint8)
        cv2.ellipse(mask, ellipse, 255, thickness=5)
        vals = depth_m[mask > 0]
        vals = vals[(vals > 0.1) & (vals < 20.0)]
        if vals.size < 20:
            return None
        return float(np.median(vals))

    def _ellipses_in_region(
        self, gray: np.ndarray, x0: float, y0: float, x1: float, y1: float
    ) -> list[tuple]:
        """在图像的一个矩形区域内拟合椭圆，返回 [(椭圆, 面积), ...]，坐标为全图坐标。

        为什么抽成独立方法：ONNX 模式与全图模式共用同一套椭圆拟合逻辑，
        只是搜索区域不同。若各写一份，两边的阈值与预筛条件会逐渐漂移，
        最终表现为"开不开模型结果差异巨大"却查不出原因。

        自适应 Canny 的原因：图像亮度随距离和反光剧烈变化，固定阈值在
        近处全是噪声、远处全是空洞。用图像中值做基准是经典做法。

        【实现位置】实际算法在 pipeline.fit_ellipses_in_region，
        此处只做参数搬运。抽出模块的原因是离线评估脚本必须与实时节点
        共用同一份实现，否则 README 里的数字对不上运行中的代码。
        """
        return pipeline_fit_ellipses(
            gray, x0, y0, x1, y1, self._dparams
        )

    def _detect_candidates(self, gray: np.ndarray) -> list:
        """返回候选椭圆，按面积从大到小，最多 max_candidates_for_pnp 个。

        两种模式：
          - 有 ONNX 模型：只在检测框内拟合，背景里的圆环图案不会变成候选
          - 无模型：全图拟合，作为 baseline
        两条路径共用 _ellipses_in_region，几何处理完全一致，
        因此"开模型 vs 不开模型"的差异可以干净地归因于候选区域，
        这正是任务书要求的"用同一份数据对照说明改进了什么"。
        """
        return pipeline_detect_candidates(gray, self._onnx, self._dparams)

    # ---------------------------------------------------------------- 主回调
    def _on_images_synced(self, *msgs) -> None:
        # 单目与双目走同一个回调，靠消息个数分派，避免维护两份几乎相同的处理逻辑
        if self._mono:
            ir_msg, info_msg = msgs
            depth_msg = None
        else:
            ir_msg, depth_msg, info_msg = msgs

        self._frame_count += 1

        stamp = ir_msg.header.stamp
        # 部分驱动会给出零时间戳，此时退回节点时钟，避免 TF 查询直接失败
        if stamp.sec == 0 and stamp.nanosec == 0:
            stamp = self.get_clock().now().to_msg()

        try:
            # 彩色图会被 cv_bridge 自动转灰度；单目时这一步就是唯一的质量瓶颈
            if self._compressed:
                ir_img = self.bridge.compressed_imgmsg_to_cv2(
                    ir_msg, desired_encoding="mono8"
                )
            else:
                ir_img = self.bridge.imgmsg_to_cv2(ir_msg, desired_encoding="mono8")
            depth_raw = (
                None
                if depth_msg is None
                else self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")
            )
        except Exception as exc:  # cv_bridge 的异常类型不稳定，统一兜住
            self.get_logger().warn(f"图像解码失败: {exc}")
            return

        depth_m: np.ndarray | None = None
        if depth_raw is not None:
            depth_m = self._depth_to_meters(
                depth_raw, depth_msg.encoding, float(self._p("depth_scale"))
            )
            # 深度与图像分辨率不一致时按深度图尺寸对齐，否则掩膜索引会越界
            if depth_m.shape[:2] != ir_img.shape[:2]:
                ir_img = cv2.resize(
                    ir_img,
                    (depth_m.shape[1], depth_m.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )

        K = np.array(info_msg.k, dtype=np.float64).reshape(3, 3)
        D = np.array(info_msg.d, dtype=np.float64).reshape(-1, 1)

        # ---------------- 检测与几何 ----------------
        # 有检测框时，完全由框构造椭圆（中心=框中心，半轴=框宽高的一半），
        # 不做椭圆拟合。实测这样覆盖率 90.8%，而拟合路径只有 73.6%，
        # 抖动几乎相同（8.6 mm vs 9.4 mm）——因为拟合偶尔会锁到篮圈内部
        # 更小的闭合轮廓上，连中心一起偏。理由详见 pipeline.pose_from_box。
        dets = (
            self._onnx.detect(cv2.cvtColor(ir_img, cv2.COLOR_GRAY2BGR))
            if self._onnx is not None
            else []
        )

        if dets:
            det = max(dets, key=lambda d: d.conf)
            best_pose = pose_from_box(det, K, self.radius_m)
            best_ellipse = (
                (
                    (0.5 * (det.x1 + det.x2), 0.5 * (det.y1 + det.y2)),
                    (det.width, det.height),
                    0.0,
                )
            )
            obs = observation_from_box(det, ir_img.shape[:2], best_pose.range_m)
            if depth_m is not None:
                obs.depth_range_m = self._ring_depth(depth_m, best_ellipse)
        else:
            # 无模型（或被模型漏检）时退回全图椭圆拟合
            candidates = self._detect_candidates(ir_img)
            poses = [
                estimate_pose(
                    cand.ellipse,
                    K,
                    D,
                    self.radius_m,
                    hint_tvec=self._last_tvec_cam,
                    params=self._dparams,
                    scale_axis_px=cand.bbox_width,
                )
                for cand in candidates
            ]
            best_cand, best_pose = pick_best(candidates, poses)
            best_ellipse = best_cand.ellipse if best_cand is not None else None
            if best_pose is not None and best_ellipse is not None:
                obs = build_observation(best_ellipse, best_pose, ir_img.shape[:2])
                if depth_m is not None:
                    obs.depth_range_m = self._ring_depth(depth_m, best_ellipse)
            else:
                obs = Observation(has_candidate=False)

        # TF 变换：位置必须在目标坐标系下才有意义，否则下游无法使用
        xyz: tuple[float, float, float] | None = None
        if best_pose is not None:
            ps = PointStamped()
            ps.header.stamp = stamp
            ps.header.frame_id = self.camera_frame
            ps.point.x = float(best_pose.tvec[0, 0])
            ps.point.y = float(best_pose.tvec[1, 0])
            ps.point.z = float(best_pose.tvec[2, 0])
            try:
                tf = self.tf_buffer.lookup_transform(
                    self.target_frame,
                    self.camera_frame,
                    stamp,
                    timeout=Duration(seconds=float(self._p("tf_timeout_s"))),
                )
                out = do_transform_point(ps, tf)
                xyz = (out.point.x, out.point.y, out.point.z)
                obs.tf_ok = True
            except Exception as exc:
                obs.tf_ok = False
                if self._frame_count % max(1, int(self._p("log_every_n"))) == 0:
                    self.get_logger().warn(f"TF 查询失败（回放时常见于未录 /tf）: {exc}")
        else:
            obs.tf_ok = True  # 无目标时不因 TF 缺失而误报，真正原因由 no_candidate 表达

        # 时间跳变判据：用"位移/时间间隔"而非绝对位移，否则帧率变化时阈值失去意义
        if xyz is not None and self._last_measured_xyz is not None:
            dt = (stamp.sec - self._last_measured_stamp.sec) + (
                stamp.nanosec - self._last_measured_stamp.nanosec
            ) * 1e-9
            if dt > 1e-3:
                jump = math.dist(xyz, self._last_measured_xyz)
                obs.jump_speed_mps = jump / dt

        verdict = evaluate(obs, self.th)

        # 本帧是否产生了可信观测。只有它才允许进入时间中值缓冲，
        # 否则错误拟合会污染后续几帧的输出（中值只能抵抗少量离群，不能抵抗连续污染）
        accepted = verdict.status == STATUS_MEASURED and xyz is not None

        if accepted:
            self._last_measured_xyz = xyz
            self._last_measured_stamp = stamp
            # 只更新先验的相机系解，不更新 base_link 位置：
            # 前者用于下一帧选解，后者用于跳变判据，两者用途不同不能混用
            if best_pose is not None:
                self._last_tvec_cam = best_pose.tvec.ravel().copy()

        # 时间中值：抑制"椭圆在内外缘之间跳动"造成的逐帧抖动（实测 3.3% → 0.2%）
        smoothed_xyz, gap = self.smoother.update(xyz if accepted else None)

        if accepted:
            status = STATUS_MEASURED
            reason = verdict.reason
        elif smoothed_xyz is not None:
            # 短时闪断：沿用中值结果，但明确标记为预测而非观测
            status = STATUS_PREDICTED
            reason = (
                f"hold_last_measurement: 连续 {gap} 帧无有效观测，"
                f"沿用最近 {self.smoother.window} 帧中值（上限 {self.smoother.max_hold} 帧）"
            )
        else:
            status = STATUS_INVALID
            reason = verdict.reason

        # ---------------- 发布 ----------------
        msg = BasketTarget()
        msg.header.stamp = stamp
        msg.header.frame_id = self.target_frame
        if smoothed_xyz is not None:
            msg.position.x, msg.position.y, msg.position.z = (
                float(v) for v in smoothed_xyz
            )
        else:
            # 无任何可用结果时显式填 NaN，而不是 0 或上次的值。
            # 0 会被下游当成"目标在原点"，上次的值会被当成新观测，两者都会造成事故。
            msg.position.x = float("nan")
            msg.position.y = float("nan")
            msg.position.z = float("nan")
        msg.status = int(status)
        # 预测帧没有本帧证据，置信度按间隔帧数衰减；观测帧沿用判据给的余量
        msg.confidence = (
            float(verdict.confidence)
            if accepted
            else max(0.0, 0.5 - 0.1 * gap)
        )
        msg.reproj_error_px = float(obs.residual_px)
        msg.range_m = (
            float(obs.range_m)
            if accepted
            else float(np.linalg.norm(smoothed_xyz))
            if smoothed_xyz is not None
            else float("nan")
        )
        msg.reason = reason
        self.pub_target.publish(msg)

        self._publish_marker(stamp, status, smoothed_xyz, reason)

        if self._csv_writer is not None:
            self._csv_writer.writerow(
                [
                    f"{stamp.sec}.{stamp.nanosec:09d}",
                    int(obs.has_candidate),
                    f"{obs.aspect:.4f}",
                    f"{obs.area_ratio:.6f}",
                    f"{obs.residual_px:.4f}",
                    f"{obs.range_m:.4f}",
                    "" if obs.depth_range_m is None else f"{obs.depth_range_m:.4f}",
                    int(obs.tf_ok),
                    "" if obs.jump_speed_mps is None else f"{obs.jump_speed_mps:.4f}",
                    int(verdict.status),
                    f"{verdict.confidence:.4f}",
                    verdict.reason,
                ]
            )

        n = max(1, int(self._p("log_every_n")))
        if self._frame_count % n == 0:
            pos = f"({xyz[0]:.2f},{xyz[1]:.2f},{xyz[2]:.2f})" if xyz else "(nan)"
            self.get_logger().info(
                f"{status_name(verdict.status)} conf={verdict.confidence:.2f} "
                f"pos={pos} range={obs.range_m:.2f} | {verdict.reason}"
            )

    def _publish_marker(self, stamp, status: int, xyz, reason: str) -> None:
        """在 RViz 里画一个带状态色的球，并附文字说明。

        演示录屏时，观众看的就是这个球在 MEASURED 时变绿、在失控工况下变红。
        INVALID 时用最后一次有效位置画红球，是为了让"失效"在画面上可见，
        否则球直接消失，观众无法判断是失效还是节点挂了。
        """
        target = xyz if xyz is not None else self._last_measured_xyz
        if target is None:
            return

        color = {
            STATUS_MEASURED: (0.1, 0.8, 0.2, 0.9),
            STATUS_INVALID: (0.9, 0.1, 0.1, 0.55),
            STATUS_PREDICTED: (0.95, 0.75, 0.1, 0.8),
        }.get(status, (0.5, 0.5, 0.5, 0.5))

        sphere = Marker()
        sphere.header.stamp = stamp
        sphere.header.frame_id = self.target_frame
        sphere.ns = "basket"
        sphere.id = 0
        sphere.type = Marker.SPHERE
        sphere.action = Marker.ADD
        sphere.pose.position.x, sphere.pose.position.y, sphere.pose.position.z = target
        sphere.pose.orientation.w = 1.0
        scale = 0.12 if status == STATUS_MEASURED else 0.16
        sphere.scale.x = sphere.scale.y = sphere.scale.z = scale
        sphere.color.r, sphere.color.g, sphere.color.b, sphere.color.a = color
        self.pub_marker.publish(sphere)

        text = Marker()
        text.header.stamp = stamp
        text.header.frame_id = self.target_frame
        text.ns = "basket_label"
        text.id = 1
        text.type = Marker.TEXT_VIEW_FACING
        text.action = Marker.ADD
        text.pose.position.x = target[0]
        text.pose.position.y = target[1]
        text.pose.position.z = target[2] + 0.22
        text.pose.orientation.w = 1.0
        text.scale.z = 0.08
        text.color.r = text.color.g = text.color.b = 1.0
        text.color.a = 0.95
        text.text = f"{status_name(status)}\n{reason}"
        self.pub_marker.publish(text)


    def close(self) -> None:
        """关闭 CSV 句柄。

        为什么要显式 flush：回放常在数据写完前被 Ctrl-C 中断，
        不 flush 会丢掉缓冲区的最后一段，扫参时表现为"末尾若干帧缺失"，
        而这种缺失极难与"算法在某处失效"区分开。
        """
        if self._csv_file is not None:
            self._csv_file.flush()
            self._csv_file.close()
            self._csv_file = None
            self._csv_writer = None


def main(args=None) -> None:
    rclpy.init(args=args)
    node = BasketDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
