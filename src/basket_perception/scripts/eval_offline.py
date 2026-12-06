#!/usr/bin/env python3
"""离线评估：在手机上录制的视频上跑完整感知链路，逐帧输出指标。

【为什么需要这个脚本】
  任务书要求"可复现"和"有效/无效要分清"。这两条都不能靠肉眼看录屏来说明，
  必须给出一组可重算的数字：多少帧检到了、多少帧被判为有效、距离序列抖动多大、
  被判无效的帧分别因为哪一条判据。

  本脚本不依赖 ROS，因此可以在标定内参之前先在任意机器上跑通，
  也可以作为 CI 的一部分验证改动没有破坏精度。

【与实时节点的一致性】
  检测与解算全部调用 basket_perception.pipeline，与 detector_node 共用同一份实现。
  唯一的差别是这里不做 TF 变换，直接输出相机坐标系下的位置，
  并在 CSV 里额外保留椭圆轴长等中间量，便于事后归因。

用法：
  python3 scripts/eval_offline.py --video ~/v.mp4 \\
      --model models/basket_yolov8_448.onnx --calib ~/calib/mono.yaml \\
      --out results/eval.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np

# 允许直接以脚本方式运行（无需 colcon build）
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from basket_perception.onnx_detector import OnnxBasketDetector  # noqa: E402
from basket_perception.pipeline import (  # noqa: E402
    DetectorParams,
    TemporalSmoother,
    build_observation,
    detect_candidates,
    estimate_pose,
    observation_from_box,
    pose_from_box,
    pick_best,
)
from basket_perception.status import (  # noqa: E402
    STATUS_MEASURED,
    Thresholds,
    evaluate,
    status_name,
)


def load_camera(path: str | None, width: int, height: int, fx: float) -> tuple[np.ndarray, np.ndarray]:
    """读取内参。没有标定文件时用 fx 构造一个"主点在图像中心"的近似内参。

    为什么要允许近似内参：主点偏差主要造成方位角偏差，对距离的影响是二阶的；
    而 fx 直接决定尺度，一阶影响距离。因此"fx 必须实测，主点可以先用中心"是一个
    有物理依据的折中，但必须在校准记录里写明用了哪种。
    """
    if path:
        # 统一走 intrinsics 模块：两种标定工具写出的 YAML 格式不同，
        # 在这里各写一份解析逻辑的话，迟早会出现"标定能用、评估报错"
        from basket_perception.intrinsics import load_camera_yaml

        K, D, raw = load_camera_yaml(path)
        if str(raw.get("calibration_method", "")).startswith("nominal"):
            unc = float(raw.get("fx_uncertainty_rel", 0.05)) * 100
            print(f"内参为标称值（±{unc:.0f}%），距离为系统性偏差", file=sys.stderr)
        return K, D

    if fx <= 0.0:
        raise SystemExit(
            "必须提供 --calib 标定文件或 --fx 焦距像素值。\n"
            "  标定：python3 scripts/calibrate_from_images.py --images ~/calib_photos --out ~/calib/mono.yaml\n"
            "  或已知焦距时：--fx 950"
        )
    K = np.array(
        [[fx, 0.0, width / 2.0], [0.0, fx, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return K, np.zeros((5, 1), dtype=np.float64)


def main() -> int:
    ap = argparse.ArgumentParser(description="离线评估篮筐三维定位链路")
    ap.add_argument("--video", required=True, help="输入视频")
    ap.add_argument("--model", default="", help="ONNX 模型；留空则走全图几何基线")
    ap.add_argument("--calib", default="", help="内参 YAML（camera_matrix / dist_coeffs）")
    ap.add_argument("--fx", type=float, default=0.0, help="无标定文件时的焦距（像素）")
    ap.add_argument("--diameter", type=float, default=0.495, help="篮圈外径（米），拟合的是外轮廓")
    ap.add_argument("--conf", type=float, default=0.35, help="检测置信度阈值")
    ap.add_argument("--out", default="", help="输出 CSV 路径；留空只打印汇总")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 帧（0=全部）")
    ap.add_argument("--stride", type=int, default=1, help="抽帧步长，用于快速试验")
    # 侧视是手机手持场景的常态：实测长短轴比 3~6，阈值必须按实际数据给，
    # 用相机正对场景的默认值（3.2）会把九成帧判为失效，那是阈值错而不是数据差
    ap.add_argument("--max-aspect", type=float, default=12.0, help="长短轴比上限")
    ap.add_argument("--min-range", type=float, default=0.8, help="有效距离下限（米）")
    ap.add_argument("--max-range", type=float, default=8.0, help="有效距离上限（米）")
    ap.add_argument("--max-residual", type=float, default=4.0, help="椭圆一致性残差上限（像素）")
    # 默认值必须与 config/params_phone.yaml 一致，否则文档里的数字描述的不是实际节点行为
    ap.add_argument("--min-area-ratio", type=float, default=0.0006, help="椭圆面积占比下限")
    ap.add_argument("--max-area-ratio", type=float, default=0.45, help="椭圆面积占比上限")
    ap.add_argument("--bbox-tol", type=float, default=0.50, help="椭圆长轴与检测框宽的允许相对偏差")
    ap.add_argument(
        "--geom",
        choices=["box", "fit"],
        default="box",
        help="几何来源：box=检测框构造椭圆（默认），fit=椭圆拟合",
    )
    ap.add_argument("--window", type=int, default=5, help="时间中值窗口，1=关闭平滑")
    ap.add_argument("--max-hold", type=int, default=5, help="无观测时最多沿用几帧（PREDICTED）")
    ap.add_argument(
        "--dump-video",
        default="",
        help="把拟合结果画在画面上输出为新视频，用于人工核对拟合的是不是篮圈",
    )
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"无法打开视频：{args.video}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    K, D = load_camera(args.calib, width, height, args.fx)
    radius = 0.5 * args.diameter

    onnx = None
    if args.model:
        onnx = OnnxBasketDetector(
            args.model, conf_thres=args.conf, output_format="auto"
        )
        print(onnx.describe())

    params = DetectorParams(bbox_axis_tolerance=args.bbox_tol)
    smoother = TemporalSmoother(window=args.window, max_hold=args.max_hold)
    th = Thresholds(
        max_aspect=args.max_aspect,
        min_area_ratio=args.min_area_ratio,
        max_area_ratio=args.max_area_ratio,
        min_range_m=args.min_range,
        max_range_m=args.max_range,
        max_residual_px=args.max_residual,
    )

    rows: list[dict] = []
    writer = None
    if args.dump_video:
        Path(args.dump_video).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            args.dump_video,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps / max(args.stride, 1),
            (width, height),
        )
    frame_idx = 0
    processed = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % args.stride != 0:
            frame_idx += 1
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        dets = onnx.detect(frame) if onnx is not None else []
        if args.geom == "box" and dets:
            # 完全由检测框构造椭圆：中心=框中心，半轴=(w/2, h/2)，长轴水平
            det = max(dets, key=lambda d: d.conf)
            best_pose = pose_from_box(det, K, radius)
            best_ell = (
                ((0.5 * (det.x1 + det.x2), 0.5 * (det.y1 + det.y2)),
                 (det.width, det.height), 0.0)
            )
            from basket_perception.status import Observation

            obs = observation_from_box(det, gray.shape[:2], best_pose.range_m)
            obs.tf_ok = True
            verdict = evaluate(obs, th)
            tv = best_pose.tvec.ravel()
            row = dict(
                frame=frame_idx,
                t=frame_idx / fps,
                status=status_name(verdict.status),
                reason=verdict.reason,
                confidence=verdict.confidence,
                method=best_pose.reason,
                u=0.5 * (det.x1 + det.x2),
                v=0.5 * (det.y1 + det.y2),
                x=float(tv[0]),
                y=float(tv[1]),
                z=float(tv[2]),
                axis_major=float(det.width),
                axis_minor=float(det.height),
                aspect=obs.aspect,
                area_ratio=obs.area_ratio,
                residual=float(obs.residual_px),
                truncated=int(obs.truncated),
            )
        else:
            candidates = detect_candidates(gray, onnx, params)
            poses = [
                estimate_pose(c.ellipse, K, D, radius, None, params, scale_axis_px=c.bbox_width)
                for c in candidates
            ]
            best_cand, best_pose = pick_best(candidates, poses)
            best_ell = best_cand.ellipse if best_cand is not None else None

        if args.geom == "box" and dets:
            pass  # row 已在上面的框几何分支构造完毕
        elif best_pose is None:
            from basket_perception.status import Observation

            # 离线评估不存在 TF 问题，必须显式置 True，
            # 否则无候选会被误报成 tf_unavailable，掩盖真正的原因
            obs = Observation(has_candidate=False, tf_ok=True)
            verdict = evaluate(obs, th)
            row = dict(
                frame=frame_idx,
                t=frame_idx / fps,
                status=status_name(verdict.status),
                reason=verdict.reason,
                confidence=verdict.confidence,
                method="none",
                u=math.nan,
                v=math.nan,
                x=math.nan,
                y=math.nan,
                z=math.nan,
                axis_major=math.nan,
                axis_minor=math.nan,
                aspect=math.nan,
                area_ratio=math.nan,
                residual=math.nan,
                truncated=0,
            )
        else:
            from basket_perception.geometry import normalize_ellipse

            obs = build_observation(best_ell, best_pose, gray.shape[:2])
            cx, cy, a, b, _ = normalize_ellipse(best_ell)
            obs.tf_ok = True  # 离线评估不涉及 TF，视为可用
            verdict = evaluate(obs, th)
            tv = best_pose.tvec.ravel()
            row = dict(
                frame=frame_idx,
                t=frame_idx / fps,
                status=status_name(verdict.status),
                reason=verdict.reason,
                confidence=verdict.confidence,
                method=best_pose.reason,
                u=cx,
                v=cy,
                x=float(tv[0]),
                y=float(tv[1]),
                z=float(tv[2]),
                axis_major=2 * a,
                axis_minor=2 * b,
                aspect=obs.aspect,
                area_ratio=obs.area_ratio,
                residual=obs.residual_px,
                truncated=int(obs.truncated),
            )

        # ---- 时间域平滑与状态保持：与 detector_node 同一套语义 ----
        accepted = row["status"] == "MEASURED"
        pos = np.array([row["x"], row["y"], row["z"]]) if accepted else None
        smoothed, gap = smoother.update(pos)
        if accepted and smoothed is not None:
            row["x"], row["y"], row["z"] = (float(v) for v in smoothed)
        elif smoothed is not None:
            row["status"] = "PREDICTED"
            row["reason"] = f"hold_last_measurement: 连续 {gap} 帧无有效观测"
            row["confidence"] = max(0.0, 0.5 - 0.1 * gap)
            row["x"], row["y"], row["z"] = (float(v) for v in smoothed)

        rows.append(row)

        if writer is not None:
            vis = frame.copy()
            # 三态配色：绿=实测，黄=短时保持（预测），红=不可信。
            # 颜色本身就是证据：评估者能一眼看出系统在哪些帧"承认自己不知道"。
            color = {
                "MEASURED": (0, 220, 0),
                "PREDICTED": (0, 200, 255),
                "INVALID": (0, 0, 230),
            }.get(row["status"], (0, 0, 230))
            if best_ell is not None:
                cv2.ellipse(vis, best_ell, color, 2)
                cv2.drawMarker(
                    vis,
                    (int(row["u"]), int(row["v"])),
                    color,
                    cv2.MARKER_CROSS,
                    18,
                    2,
                )
            label = f'{row["status"]}  z={row["z"]:.2f}m' if not math.isnan(row["z"]) else row["status"]
            cv2.putText(vis, label, (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4)
            cv2.putText(vis, label, (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color if best_ell is not None else (0, 0, 230), 2)
            if not math.isnan(row["aspect"]):
                res_txt = "n/a" if row["residual"] < 0 else f'{row["residual"]:.2f}px'
                sub = f'aspect={row["aspect"]:.2f} res={res_txt}'
                cv2.putText(vis, sub, (16, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)
                cv2.putText(vis, sub, (16, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
            writer.write(vis)
        processed += 1
        if args.limit and processed >= args.limit:
            break
        frame_idx += 1

    cap.release()
    if writer is not None:
        writer.release()
        print(f"可视化视频已写入 {args.dump_video}")

    # ---------------- 汇总 ----------------
    total = len(rows)
    predicted = [r for r in rows if r["status"] == "PREDICTED"]
    measured = [r for r in rows if r["status"] == "MEASURED"]
    usable = measured + predicted
    reasons: dict[str, int] = {}
    for r in rows:
        # 只统计真正不可信的帧。PREDICTED 属于"有界保持"，不是失效，
        # 混进 INVALID 统计会让人误以为系统大面积失灵
        if r["status"] == "INVALID":
            key = r["reason"].split(":")[0]
            reasons[key] = reasons.get(key, 0) + 1

    print(f"\n总帧数 {total}")
    print(
        f"MEASURED {len(measured)} 帧 ({len(measured) / max(total, 1) * 100:.1f}%)"
        f"  PREDICTED {len(predicted)} 帧 ({len(predicted) / max(total, 1) * 100:.1f}%)"
        f"  可用合计 {(len(usable)) / max(total, 1) * 100:.1f}%"
    )
    methods: dict[str, int] = {}
    for r in usable:
        methods[r["method"]] = methods.get(r["method"], 0) + 1
    if methods:
        print("解算方式分布: " + ", ".join(f"{k}={v}" for k, v in sorted(methods.items())))
    if reasons:
        print("INVALID 原因分布:")
        for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
            print(f"  {k:24s} {v:5d} 帧 ({v / total * 100:.1f}%)")

    if len(usable) >= 3:
        z = np.array([r["z"] for r in usable], dtype=np.float64)
        # 抖动用中位绝对偏差：对个别跳变帧不敏感，比标准差更能反映"常态抖动"
        med = float(np.median(z))
        mad = float(np.median(np.abs(z - med)))
        print(
            f"\n距离 z: 中位 {med:.3f} m, 范围 [{z.min():.3f}, {z.max():.3f}] m, "
            f"MAD {mad * 1000:.1f} mm ({mad / med * 100:.2f}%)"
        )
        # 相邻帧变化量：反映输出是否平滑，异常增大会在录屏里表现为坐标轴跳动
        dz = np.abs(np.diff(z))
        if dz.size:
            print(f"相邻帧 |Δz|: 中位 {np.median(dz) * 1000:.1f} mm, 95分位 {np.percentile(dz, 95) * 1000:.1f} mm")

        # 只统计"连续两帧都是实测"的相邻对。
        # 为什么要单独看：保持帧的位置不变，会把相邻差压成 0，
        # 一个大量依赖保持的系统会因此显得"非常平滑"，指标失真。
        only_meas: list[float] = []
        prev_m = None
        for r in rows:
            if r["status"] != "MEASURED":
                prev_m = None
                continue
            zz = float(r["z"])
            if prev_m is not None and abs(zz - prev_m[0]) >= 0.0:
                only_meas.append(abs(zz - prev_m[0]))
            prev_m = (zz, r["frame"])
        if only_meas:
            om = np.array(only_meas)
            print(
                f"仅连续实测对: n={om.size} 中位 {np.median(om) * 1000:.1f} mm, "
                f"95分位 {np.percentile(om, 95) * 1000:.1f} mm"
            )

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\n逐帧结果已写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
