#!/usr/bin/env python3
"""用一组棋盘格照片标定相机内参，输出 ROS camera_info 格式的 yaml。

为什么不用 ROS 的 cameracalibrator：
  它需要相机以 ROS 话题实时输出图像。手机做不到这一点——
  拍的是一堆照片，不是话题流。因此标定必须在离线完成，
  再把结果喂给 video_to_bag.py 嵌进 bag 的 CameraInfo 里。

为什么标定质量决定一切（单目场景）：
  单目没有深度，距离完全由"焦距 + 实测内径"推出。焦距错 1%，
  4 m 处就错 4 cm，且这个误差对所有帧是同向的，看起来像"系统整体偏近/偏远"，
  很容易被误认为"内径量错了"而反复改错参数。

用法：
  python3 calibrate_from_images.py --images ~/calib_photos \\
      --pattern 8x6 --square 25 --out ~/calib/mono.yaml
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
    return sorted(
        p for p in folder.iterdir() if p.suffix.lower() in IMG_SUFFIXES
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="离线标定相机内参")
    ap.add_argument("--images", required=True, help="棋盘格照片目录")
    ap.add_argument("--pattern", default="8x6", help="内角点数，如 8x6")
    ap.add_argument("--square", type=float, default=25.0, help="方格边长 mm")
    ap.add_argument("--out", default="mono.yaml", help="输出 yaml")
    ap.add_argument("--min-images", type=int, default=12, help="最少有效图片数")
    args = ap.parse_args()

    try:
        cols, rows = (int(v) for v in args.pattern.lower().split("x"))
    except ValueError:
        print("--pattern 格式应为 8x6", file=sys.stderr)
        return 1

    folder = Path(args.images)
    if not folder.is_dir():
        print(f"目录不存在：{folder}", file=sys.stderr)
        return 1

    images = find_images(folder)
    if not images:
        print(f"{folder} 下没有找到图片", file=sys.stderr)
        return 1

    # 棋盘格内角点的 3D 坐标（z=0 平面，单位米）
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

        found, corners = cv2.findChessboardCorners(
            gray,
            (cols, rows),
            flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
        )
        if not found:
            skipped.append(f"{path.name} (未检出棋盘格)")
            continue

        # 亚像素细化：这一步不做，角点精度只有整像素级，内参会明显变差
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
    rms, k, dist, _, _ = cv2.calibrateCamera(
        obj_points, img_points, size, None, None
    )

    print(f"\n重投影 RMS = {rms:.4f} px")
    if rms > 1.0:
        print("警告：RMS > 1.0 px，通常是棋盘格不平（纸张起皱）或存在运动模糊，建议重拍")
    elif rms > 0.5:
        print("提示：RMS 在 0.5~1.0 之间，可用但精度一般")
    else:
        print("标定质量良好")

    data = {
        "image_width": int(size[0]),
        "image_height": int(size[1]),
        "camera_name": "phone",
        "camera_matrix": {
            "rows": 3,
            "cols": 3,
            "data": [float(v) for v in k.reshape(-1)],
        },
        "distortion_model": "plumb_bob",
        "distortion_coefficients": {
            "rows": 1,
            "cols": int(dist.size),
            "data": [float(v) for v in dist.reshape(-1)],
        },
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    print(f"\nfx={k[0, 0]:.2f}  fy={k[1, 1]:.2f}  cx={k[0, 2]:.2f}  cy={k[1, 2]:.2f}")
    print(f"已写入 {out.resolve()}")
    print(
        "\n注意：此内参只对【同一台手机、同一焦段、同一分辨率】有效。\n"
        "换手机、换镜头（超广角/长焦）、改分辨率都必须重新标定。"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
