#!/usr/bin/env python3
"""把手机录制的视频转换成标准 ROS 2 bag。

为什么需要这一步：
  手机不是 ROS 设备，拍出来的是 mp4/mov。而验收要求"一键启动回放"，
  所以必须把视频还原成带时间戳、带内参、带坐标系的话题流。
  转换后它与真实相机录的 bag 在结构上完全等价，下游节点无法也无需区分。

时间轴约定：
  bag 的时间戳从 0 开始，按 1/fps 严格等间隔递增。
  这样做的好处是同一段视频无论转多少次，产生的 bag 逐字节一致，
  "可复现"才有意义。代价是回放时显示的是 1970 年，属正常现象。
  前提是拍摄时锁定帧率（手机相机设置里选 30/60 fps），
  若用了可变帧率，等间隔假设不成立，运动速度会被错误还原。

用法：
  python3 video_to_bag.py --video basket.mp4 --camera-info mono.yaml \
      --out ~/bags/phone_n1 --quality 90
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

try:
    from rclpy.serialization import serialize_message
    from rosbag2_py import (
        ConverterOptions,
        SequentialWriter,
        StorageOptions,
        TopicMetadata,
    )
    from sensor_msgs.msg import CameraInfo, CompressedImage
except ImportError as exc:  # pragma: no cover
    print(
        f"导入 ROS 2 模块失败：{exc}\n"
        "本脚本必须在 source /opt/ros/humble/setup.bash 之后的终端里运行。",
        file=sys.stderr,
    )
    raise SystemExit(1)

# 允许以脚本方式直接运行：把包目录加入 sys.path，才能 import basket_perception
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from basket_perception.intrinsics import parse_camera_dict  # noqa: E402


def build_camera_info(model: dict, frame_id: str, stamp_s: float,
                      width: int, height: int, scale: float) -> CameraInfo:
    """按缩放比例改写内参后构造 CameraInfo。

    缩放必须同时作用于内参：若只缩图像不改 fx/fy/cx/cy，
    所有距离会按缩放比例系统性偏移，而画面看起来完全正常，极难发现。
    """
    msg = CameraInfo()
    msg.header.frame_id = frame_id
    msg.header.stamp.sec = int(stamp_s)
    msg.header.stamp.nanosec = int((stamp_s - int(stamp_s)) * 1e9)
    msg.height = int(height)
    msg.width = int(width)

    # 统一走 intrinsics 模块解析：两种标定工具写出的格式不同，
    # 此处若不兼容，症状是"标定成功但转 bag 报 KeyError"，很容易误判
    k, d_vec, raw = parse_camera_dict(model)
    d = d_vec.reshape(-1)

    # 标称内参会让距离整体偏约 ±5%（系统性，不是抖动）。
    # 只提示一次，不阻断——相对比较不受影响，但绝对精度要按此打折。
    if str(raw.get("calibration_method", "")).startswith("nominal"):
        unc = float(raw.get("fx_uncertainty_rel", 0.05)) * 100
        print(
            f"内参为标称值（±{unc:.0f}%），距离存在系统性偏差；"
            "相对比较可用，绝对精度需按此折算。",
            file=sys.stderr,
        )

    if abs(scale - 1.0) > 1e-9:
        k[0, 0] *= scale
        k[2, 0] *= scale
        k[1, 1] *= scale
        k[2, 1] *= scale

    msg.distortion_model = model.get("distortion_model", "plumb_bob")
    msg.d = [float(v) for v in d]
    msg.k = [float(v) for v in k.reshape(-1)]
    msg.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    msg.p = [
        float(k[0, 0]), 0.0, float(k[0, 2]), 0.0,
        0.0, float(k[1, 1]), float(k[1, 2]), 0.0,
        0.0, 0.0, 1.0, 0.0,
    ]
    return msg


def rotate_frame(frame: np.ndarray, degrees: int) -> np.ndarray:
    """手机竖拍时视频是横躺的，需要显式旋转。

    注意：旋转会改变主点位置，而本函数在旋转之后才把尺寸写进 CameraInfo，
    因此必须在读取原始宽高之后、调用 build_camera_info 之前完成旋转。
    """
    if degrees == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if degrees == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if degrees == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def main() -> int:
    ap = argparse.ArgumentParser(description="手机视频 -> ROS 2 bag")
    ap.add_argument("--video", required=True, help="输入视频路径")
    ap.add_argument("--camera-info", required=True, help="标定 yaml（ROS camera_info 格式）")
    ap.add_argument("--out", required=True, help="输出 bag 目录（必须不存在）")
    ap.add_argument("--image-topic", default="/image_raw/compressed")
    ap.add_argument("--info-topic", default="/camera_info")
    ap.add_argument("--frame-id", default="camera_optical_frame")
    ap.add_argument("--quality", type=int, default=90, help="JPEG 质量 1-100")
    ap.add_argument("--scale", type=float, default=1.0, help="缩放系数，如 0.5")
    ap.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270])
    ap.add_argument("--fps", type=float, default=0.0, help="覆盖视频标称帧率")
    ap.add_argument("--start", type=float, default=0.0, help="起始秒")
    ap.add_argument("--duration", type=float, default=0.0, help="截取时长秒，0 表示到结尾")
    ap.add_argument("--max-frames", type=int, default=0, help="限制帧数，调试用")
    args = ap.parse_args()

    video = Path(args.video)
    out = Path(args.out)
    if not video.is_file():
        print(f"视频不存在：{video}", file=sys.stderr)
        return 1
    if out.exists():
        print(f"输出目录已存在，避免覆盖：{out}", file=sys.stderr)
        return 1

    model = yaml.safe_load(Path(args.camera_info).read_text(encoding="utf-8"))
    if "camera_matrix" not in model:
        print("标定文件缺少 camera_matrix，确认用的是 ROS camera_info 格式", file=sys.stderr)
        return 1

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"无法打开视频：{video}", file=sys.stderr)
        return 1

    src_fps = args.fps if args.fps > 0 else cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps <= 0 or src_fps > 1000:
        print(f"视频帧率异常（{src_fps}），请用 --fps 显式指定", file=sys.stderr)
        return 1

    fps = float(src_fps)
    writer = SequentialWriter()
    writer.open(
        StorageOptions(uri=str(out), storage_id="sqlite3"),
        ConverterOptions(
            input_serialization_format="cdr", output_serialization_format="cdr"
        ),
    )
    writer.create_topic(
        TopicMetadata(
            name=args.image_topic,
            type="sensor_msgs/msg/CompressedImage",
            serialization_format="cdr",
        )
    )
    writer.create_topic(
        TopicMetadata(
            name=args.info_topic,
            type="sensor_msgs/msg/CameraInfo",
            serialization_format="cdr",
        )
    )

    if args.start > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000.0)

    written = 0
    index = 0
    max_out = 0
    if args.duration > 0:
        max_out = int(round(args.duration * fps))
    if args.max_frames > 0:
        max_out = min(max_out, args.max_frames) if max_out > 0 else args.max_frames

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if max_out > 0 and written >= max_out:
            break

        frame = rotate_frame(frame, args.rotate)
        if abs(args.scale - 1.0) > 1e-9:
            frame = cv2.resize(
                frame, None, fx=args.scale, fy=args.scale,
                interpolation=cv2.INTER_AREA,
            )

        ok_enc, buf = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(args.quality)]
        )
        if not ok_enc:
            continue

        stamp_s = index / fps

        img = CompressedImage()
        img.header.frame_id = args.frame_id
        img.header.stamp.sec = int(stamp_s)
        img.header.stamp.nanosec = int(round((stamp_s - int(stamp_s)) * 1e9))
        img.format = "jpeg"
        img.data = buf.tobytes()

        info = build_camera_info(
            model, args.frame_id, stamp_s,
            frame.shape[1], frame.shape[0], args.scale,
        )

        # 图像与内参必须用【完全相同】的时间戳逐帧配对。
        # 若只写一次 camera_info，下游的 ApproximateTimeSynchronizer 会一直等不到
        # 匹配的消息，表现为"节点订阅了但永远不触发回调"，且没有任何报错。
        t_ns = int(round(stamp_s * 1e9))
        writer.write(args.image_topic, serialize_message(img), t_ns)
        writer.write(args.info_topic, serialize_message(info), t_ns)

        written += 1
        index += 1
        if written % 100 == 0:
            print(f"  已写入 {written} 帧 ...", end="\r")

    cap.release()
    del writer

    size_mb = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    print(f"\n完成：{written} 帧，{written / fps:.1f} 秒，{size_mb:.1f} MB")
    print(f"输出：{out}")
    print(f"回放：ros2 launch basket_perception replay.launch.py bag_path:={out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
