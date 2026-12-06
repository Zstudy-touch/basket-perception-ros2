#!/usr/bin/env python3
"""用一次实测距离反解焦距 fx（单点尺度标定）。

【为什么需要这个脚本】
  单目没有第二个尺度来源：图像上量到的是像素，要变成米必须知道 fx。
  标准做法是打印棋盘格做内参标定（scripts/calibrate_from_images.py），
  但如果你手头没有打印机或没有平整的棋盘格，还有一条退路：

    站在一个【用卷尺量过】的距离上，拍一张篮圈，用长轴长度反解 fx。

  推导：圆的外径 D 在距 z 处的投影像素长度为 L = fx * D / z，
        故 fx = L * z / D。这里 L 用椭圆长轴，因为长轴不受倾斜影响。

【必须如实记录的局限】
  1) 这样得到的 fx 与真实焦距的差别被"主点假设"吸收：本脚本假定主点在图像
     中心。若真实主点偏离中心，误差会随目标离轴角度增大，在画面边角处最明显。
  2) 只在一个距离上标定，无法分离焦距误差与直径误差。因此建议在 2 m 标定、
     在 1/3/4 m 验证（--verify 参数），看残差是否随距离单调变化：
     单调增大说明 fx 有偏，恒定偏差说明直径量错了。
  3) 提交报告时必须写明用的是"棋盘格标定"还是"单点尺度标定"，
     两者的可信度不同。本脚本会把方法写进输出 YAML 的 calibration_method 字段。

用法：
  # 第 0 步：确认视频里某一帧的篮圈清晰
  python3 calibrate_scale.py --video v.mp4 --frame 600 --distance 2.000 \\
      --model models/basket_yolov8_448.onnx --out ~/calib/phone_scale.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from basket_perception.geometry import normalize_ellipse  # noqa: E402
from basket_perception.onnx_detector import OnnxBasketDetector  # noqa: E402
from basket_perception.pipeline import DetectorParams, detect_candidates  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="用一次实测距离反解焦距")
    ap.add_argument("--video", required=True, help="含篮圈的测试视频")
    ap.add_argument("--frame", type=int, default=0, help="使用的帧号")
    ap.add_argument(
        "--distance",
        type=float,
        required=True,
        help="该帧拍摄时相机光心到篮圈中心的直线距离（米），用卷尺实测",
    )
    ap.add_argument("--diameter", type=float, default=0.495, help="篮圈外径（米）")
    ap.add_argument("--model", default="", help="ONNX 模型；留空则全图拟合")
    ap.add_argument("--out", default="calib_scale.yaml", help="输出内参 YAML")
    ap.add_argument(
        "--verify",
        default="",
        help="验证用，格式 frame:distance,frame:distance，例如 100:3.0,900:4.0",
    )
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"无法打开视频 {args.video}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"读不到第 {args.frame} 帧")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    onnx = OnnxBasketDetector(args.model, conf_thres=0.35) if args.model else None
    cands = detect_candidates(gray, onnx, DetectorParams())
    if not cands:
        raise SystemExit("该帧未检出篮圈，请换一帧或降低 --conf")

    # 取面积最大者：检测框内的主结构就是篮圈，见 pipeline.pick_best 的说明
    ell = max(cands, key=lambda e: normalize_ellipse(e)[2])
    _, _, a, b, _ = normalize_ellipse(ell)

    # fx = L * z / D，L 为长轴全长 2a，D 为外径
    fx = (2.0 * a) * args.distance / args.diameter
    fy = fx
    cx, cy = width / 2.0, height / 2.0

    print(f"帧 {args.frame}: 长轴 {2 * a:.2f} px, 短轴 {2 * b:.2f} px, 轴比 {a / max(b, 1e-6):.2f}")
    print(f"实测距离 {args.distance:.3f} m, 外径 {args.diameter:.3f} m")
    print(f"=> fx = fy = {fx:.2f} px  (水平视场角 {2 * np.degrees(np.arctan(width / 2 / fx)):.1f}°)")

    model = {
        "image_width": width,
        "image_height": height,
        "camera_matrix": [
            [round(fx, 4), 0.0, round(cx, 4)],
            [0.0, round(fy, 4), round(cy, 4)],
            [0.0, 0.0, 1.0],
        ],
        "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
        "calibration_method": "single_distance_scale",
        "calibration_note": (
            "由一次实测距离反解 fx，主点假定为图像中心，畸变未标定。"
            "该内参在画面中心附近可信，边角处误差会增大；"
            "提交时须在报告中注明方法。"
        ),
        "scale_reference_distance_m": args.distance,
        "scale_reference_diameter_m": args.diameter,
        "scale_reference_frame": args.frame,
    }

    # ---- 可选验证：在其它已知距离上看解算是否自洽 ----
    if args.verify:
        print("\n距离验证（预测值 vs 卷尺实测）：")
        pairs = []
        for item in args.verify.split(","):
            f_str, d_str = item.split(":")
            pairs.append((int(f_str), float(d_str)))
        for f_idx, d_true in pairs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, fr = cap.read()
            if not ok:
                continue
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            cs = detect_candidates(g, onnx, DetectorParams())
            if not cs:
                print(f"  帧 {f_idx:5d}: 未检出")
                continue
            e = max(cs, key=lambda x: normalize_ellipse(x)[2])
            _, _, a2, _, _ = normalize_ellipse(e)
            z_pred = fx * args.diameter / (2.0 * a2)
            err = z_pred - d_true
            print(
                f"  帧 {f_idx:5d}: 预测 {z_pred:.3f} m, 实测 {d_true:.3f} m, "
                f"误差 {err * 100:+.1f} cm ({err / d_true * 100:+.1f}%)"
            )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(model, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"\n内参已写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
