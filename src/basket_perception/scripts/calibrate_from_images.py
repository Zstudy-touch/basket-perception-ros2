#!/usr/bin/env python3
"""用一组棋盘格照片标定相机内参，输出 ROS camera_info 格式的 yaml。

为什么不用 ROS 的 cameracalibrator：
  它需要相机以 ROS 话题实时输出图像。手机做不到这一点——
  拍的是一堆照片，不是话题流。因此标定必须在离线完成，
  再把结果喂给 video_to_bag.py 嵌进 bag 的 CameraInfo 里。

【为什么必须先在缩略图上检测】
  手机直出照片是 4096x3072。屏幕显示的棋盘格在这个分辨率下，屏幕像素栅格与
  传感器阵列的干涉（摩尔纹）频率很高，`findChessboardCorners` 会成片失败——
  实测 20 张全部检不出。把图缩到约 1000 px 宽后，摩尔纹被平均掉，
  同一批照片的检出率立刻上来。
  但缩略图上直接标定会损失精度，所以流程是：
    缩略图检测 -> 角点坐标放大回原分辨率 -> 原分辨率上做亚像素细化 -> 标定。

【为什么还要换算到视频分辨率】
  手机拍照是 4:3（4096x3072），录像常是 16:9（1280x720）。
  两者不是简单缩放：16:9 通常是"全宽 + 垂直居中裁剪"，焦距像素值要同步缩放。
  本脚本用 --video-size 显式做这一步，并把换算依据写进输出的 yaml。

用法：
  python3 calibrate_from_images.py --images ~/calib_photos \\
      --pattern 8x6 --square 33.20 --video-size 1280x720 --out ~/calib/mono.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

IMG_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_SUFFIXES)


def detect(gray: np.ndarray, cols: int, rows: int, detect_width: int):
    """返回原分辨率下的角点坐标（N,1,2），失败返回 None。

    先缩到 detect_width 宽再检测，是为了让摩尔纹在降采样中被平均掉；
    检出后把坐标按比例放大回原图，再在原图上做亚像素细化，兼顾鲁棒与精度。
    """
    h, w = gray.shape[:2]
    if w > detect_width:
        scale = detect_width / float(w)
        small = cv2.resize(gray, (detect_width, int(round(h * scale))),
                           interpolation=cv2.INTER_AREA)
    else:
        scale = 1.0
        small = gray

    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(small, (cols, rows), flags=flags)

    if not found:
        # 兜底：sector-based 检测器对噪声更宽容，代价是慢
        try:
            res = cv2.findChessboardCornersSB(
                small, (cols, rows),
                flags=cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE,
            )
            if res[0]:
                corners = res[1]
                found = True
        except Exception:
            pass

    if not found:
        return None

    corners = corners.astype(np.float32) / scale
    if scale != 1.0:
        corners = corners.reshape(-1, 1, 2)
    return corners


def to_video_resolution(k: np.ndarray, still_wh: tuple[int, int],
                        video_wh: tuple[int, int]) -> tuple[np.ndarray, tuple[float, float]]:
    """把"静态照片分辨率"的内参换算到视频分辨率。

    模型：视频是"全画幅等比放大到恰好覆盖视频画幅，再居中裁剪"（cover + center crop）。
    这符合手机从 4:3 传感器出 16:9 视频的常见做法。
    返回 (K_video, (left_crop_px, top_crop_px))。
    """
    ws, hs = still_wh
    wv, hv = video_wh
    s = max(wv / ws, hv / hs)          # 覆盖式缩放
    crop_w, crop_h = wv / s, hv / s    # 在该缩放下需要保留的原始像素区域
    left = (ws - crop_w) / 2.0
    top = (hs - crop_h) / 2.0

    fx, fy = k[0, 0] * s, k[1, 1] * s
    cx, cy = (k[0, 2] - left) * s, (k[1, 2] - top) * s
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64), (left, top)


def main() -> int:
    ap = argparse.ArgumentParser(description="离线标定相机内参")
    ap.add_argument("--images", required=True, help="棋盘格照片目录")
    ap.add_argument("--pattern", default="8x6", help="内角点数，如 8x6")
    ap.add_argument("--square", type=float, default=25.0, help="方格边长 mm")
    ap.add_argument("--out", default="mono.yaml", help="输出 yaml")
    ap.add_argument("--min-images", type=int, default=12, help="最少有效图片数")
    ap.add_argument(
        "--detect-width", type=int, default=1000,
        help="检测时把图缩到多宽；摩尔纹严重时调小，噪声小时调大",
    )
    ap.add_argument(
        "--video-size", default="",
        help="同时换算到该分辨率，如 1280x720；留空则只输出照片分辨率的内参",
    )
    args = ap.parse_args()

    try:
        cols, rows = (int(v) for v in args.pattern.lower().split("x"))
    except ValueError:
        print("--pattern 格式应为 8x6", file=sys.stderr)
        return 1

    video_wh = None
    if args.video_size:
        try:
            video_wh = tuple(int(v) for v in args.video_size.lower().split("x"))
            assert len(video_wh) == 2
        except Exception:
            print("--video-size 格式应为 1280x720", file=sys.stderr)
            return 1

    folder = Path(args.images)
    if not folder.is_dir():
        print(f"目录不存在：{folder}", file=sys.stderr)
        return 1

    images = find_images(folder)
    if not images:
        print(f"{folder} 下没有找到图片", file=sys.stderr)
        return 1

    # 棋盘格内角点的 3D 坐标（z=0 平面）
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * (args.square / 1000.0)

    obj_points: list[np.ndarray] = []
    img_points: list[np.ndarray] = []
    used: list[str] = []
    skipped: list[str] = []
    size: tuple[int, int] | None = None

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)

    for path in images:
        img = cv2.imread(str(path))
        if img is None:
            skipped.append(f"{path.name} (读取失败)")
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        if size is None:
            size = (gray.shape[1], gray.shape[0])
        elif (gray.shape[1], gray.shape[0]) != size:
            # 同一组标定必须分辨率一致，混入不同尺寸会让内参无从定义
            skipped.append(f"{path.name} (尺寸与其他图片不一致)")
            continue

        corners = detect(gray, cols, rows, args.detect_width)
        if corners is None:
            skipped.append(f"{path.name} (未检出棋盘格)")
            continue

        # 亚像素细化必须在【原分辨率】上做：缩略图上做等于把精度丢掉一半
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        obj_points.append(objp.copy())
        img_points.append(corners)
        used.append(path.name)

    print(f"共 {len(images)} 张，可用 {len(used)} 张，跳过 {len(skipped)} 张")
    for s in skipped[:8]:
        print(f"  跳过：{s}")
    if len(skipped) > 8:
        print(f"  ...另有 {len(skipped) - 8} 张被跳过")

    if len(used) < args.min_images:
        print(
            f"有效图片 {len(used)} 张，少于要求的 {args.min_images} 张。\n"
            "标定需要覆盖画面四角与不同倾角，请补拍后重试。",
            file=sys.stderr,
        )
        return 2

    assert size is not None
    rms, k, dist, _, _ = cv2.calibrateCamera(obj_points, img_points, size, None, None)

    print(f"\n重投影 RMS = {rms:.4f} px（照片分辨率 {size[0]}x{size[1]}）")
    if rms > 1.0:
        print("警告：RMS > 1.0 px，通常是图案不平、运动模糊或摩尔纹残留，建议重拍")
    elif rms > 0.5:
        print("提示：RMS 在 0.5~1.0 之间，可用但精度一般")
    else:
        print("标定质量良好")

    out_k, out_size = k, size
    meta = {
        "calibration_method": "monitor_checkerboard",
        "source_resolution": [int(size[0]), int(size[1])],
    }

    if video_wh is not None:
        k_v, (left, top) = to_video_resolution(k, size, video_wh)
        out_k, out_size = k_v, video_wh
        meta.update(
            {
                "crop_model": "cover_then_center_crop",
                "crop_left_px": round(float(left), 3),
                "crop_top_px": round(float(top), 3),
            }
        )
        print(
            f"已按 cover+center-crop 换算到 {video_wh[0]}x{video_wh[1]}"
            f"（在原图上裁掉左侧 {left:.1f} px、上方 {top:.1f} px）"
        )

    fx, fy = out_k[0, 0], out_k[1, 1]
    hfov = 2 * np.degrees(np.arctan(out_size[0] / (2 * fx)))
    vfov = 2 * np.degrees(np.arctan(out_size[1] / (2 * fy)))

    data = {
        "image_width": int(out_size[0]),
        "image_height": int(out_size[1]),
        "camera_name": "phone",
        "camera_matrix": [[float(v) for v in row] for row in out_k],
        "dist_coeffs": [float(v) for v in dist.reshape(-1)],
        "distortion_model": "plumb_bob",
        "reprojection_rms_px": round(float(rms), 4),
        **meta,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")

    print(f"\nfx={fx:.2f}  fy={fy:.2f}  cx={out_k[0, 2]:.2f}  cy={out_k[1, 2]:.2f}")
    print(f"水平视场角 {hfov:.1f}°  垂直视场角 {vfov:.1f}°")
    print(f"畸变系数 {np.array2string(dist.reshape(-1), precision=4)}")
    print(f"已写入 {out.resolve()}")

    # 合理性自检：把"参数明显不合理"的情况直接指出来，避免带着错参数往下跑
    if abs(fx - fy) / fx > 0.01:
        print("\n警告：fx 与 fy 相差超过 1%，通常是显示被非等比拉伸，或方格不是正方形")
    if hfov < 55 or hfov > 85:
        print(f"\n提示：水平视场角 {hfov:.1f}° 超出常见手机主摄范围（55~85°），"
              "请检查 --square 是否按毫米填写")
    print(
        "\n注意：此内参只对【同一台手机、同一焦段、同一分辨率】有效。\n"
        "换手机、换镜头（超广角/长焦）、改分辨率都必须重新标定。"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
