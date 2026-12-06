#!/usr/bin/env python3
"""生成标定棋盘格：SVG（打印用）或 PNG（屏幕显示用）。

【两种介质的关键差异】
  SVG 以毫米为单位，打印时选"实际大小"即可精确；风险是打印机缩放。
  PNG 以像素为单位，屏幕显示时只要 1:1 不缩放就精确；风险是显示器被系统缩放、
  以及屏幕像素栅格与手机传感器干涉产生摩尔纹。

【为什么 PNG 必须"每格整数像素"】
  若每格 99.7 px，图像生成时就要插值，黑白边界出现灰度过渡，角点定位精度下降，
  而标定报告的 RMS 可能仍然很好看。这里强制每格取整数像素，边界只有 0 和 255。

【关键：物理尺寸不来自"多少寸屏幕"，而来自实测】
  24 寸显示器可能是 1920x1080（像素节距 0.277 mm）、2560x1440（0.216 mm）
  或 3840x2160（0.137 mm），相差一倍。因此必须：
    1) 全屏 1:1 显示本图
    2) 用直尺量整幅图案的宽度 W_mm（左边缘黑格到右边缘黑格）
    3) 方格边长 = W_mm / 方格列数
  高度方向同样量一次，用于检查显示是否被非等比拉伸。

用法：
  # 打印路径
  python3 make_checkerboard.py --corners 8x6 --square 25 --out checkerboard.svg

  # 屏幕路径（每格 120 px，9x7 格 -> 1080x840 px）
  python3 make_checkerboard.py --corners 8x6 --px-per-square 120 \
      --out checkerboard_8x6_120px.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

A4_W_MM = 297.0
A4_H_MM = 210.0


def build_svg(cols: int, rows: int, square_mm: float) -> str:
    """cols/rows 是【方格数】，内角点数等于 (cols-1) x (rows-1)。"""
    board_w = cols * square_mm
    board_h = rows * square_mm
    if board_w > A4_W_MM - 10 or board_h > A4_H_MM - 10:
        raise ValueError(
            f"棋盘格 {board_w:.0f}x{board_h:.0f} mm 超出 A4 可打印区域，"
            "请减小方格尺寸或方格数量"
        )

    off_x = (A4_W_MM - board_w) / 2.0
    off_y = (A4_H_MM - board_h) / 2.0

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{A4_W_MM}mm" '
        f'height="{A4_H_MM}mm" viewBox="0 0 {A4_W_MM} {A4_H_MM}">',
        f'<rect x="0" y="0" width="{A4_W_MM}" height="{A4_H_MM}" fill="#ffffff"/>',
        '<g fill="#000000">',
    ]
    # (i+j) 为偶数的格子涂黑，保证外圈四角是黑格，利于检测器定位
    for j in range(rows):
        for i in range(cols):
            if (i + j) % 2 == 0:
                x = off_x + i * square_mm
                y = off_y + j * square_mm
                parts.append(
                    f'<rect x="{x:.3f}" y="{y:.3f}" '
                    f'width="{square_mm:.3f}" height="{square_mm:.3f}"/>'
                )
    parts.append("</g>")
    parts.append(
        f'<text x="{A4_W_MM / 2:.1f}" y="{A4_H_MM - 4:.1f}" font-size="3" '
        f'fill="#000000" text-anchor="middle" font-family="sans-serif">'
        f"{cols - 1}x{rows - 1} inner corners, {square_mm:g} mm squares, "
        f"print at 100% (actual size)</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts)


def build_png(cols: int, rows: int, px: int):
    """生成每格恰好 px 像素的棋盘格，返回单通道数组（0/255）。

    用 numpy 直接填块而不是画图后缩放：任何缩放都会引入抗锯齿灰度，
    黑白边界变成斜坡，角点亚像素定位会被这个斜坡带偏。
    """
    import numpy as np

    img = np.full((rows * px, cols * px), 255, dtype=np.uint8)
    for j in range(rows):
        for i in range(cols):
            if (i + j) % 2 == 0:
                img[j * px : (j + 1) * px, i * px : (i + 1) * px] = 0
    return img


def main() -> int:
    ap = argparse.ArgumentParser(description="生成标定棋盘格（SVG 打印 / PNG 屏幕）")
    ap.add_argument("--corners", default="8x6", help="内角点数，默认 8x6")
    ap.add_argument("--square", type=float, default=25.0, help="打印用：方格边长 mm，默认 25")
    ap.add_argument(
        "--px-per-square",
        type=int,
        default=0,
        help="屏幕用：每格像素数（如 120）。给出即输出 PNG",
    )
    ap.add_argument("--out", default="", help="输出路径；留空则按格式给默认名")
    args = ap.parse_args()

    try:
        cw, ch = (int(v) for v in args.corners.lower().split("x"))
    except ValueError:
        ap.error("--corners 格式应为 8x6")

    cols, rows = cw + 1, ch + 1
    use_png = args.px_per_square > 0

    if use_png:
        out = Path(args.out or f"checkerboard_{cw}x{ch}_{args.px_per_square}px.png")
        img = build_png(cols, rows, args.px_per_square)
        import cv2

        if not cv2.imwrite(str(out), img):
            raise SystemExit(f"写入失败：{out}")
        h_px, w_px = img.shape
        print(f"已生成 {out.resolve()}")
        print(f"图像尺寸 {w_px} x {h_px} px；内角点 {cw}x{ch}；每格 {args.px_per_square} px")
        print()
        print("下一步（必须做，否则尺度和标称值对不上）：")
        print("  1) 用图片查看器以【原始大小 / 100%】打开，或浏览器全屏（F11）后按 100% 缩放")
        print("     注意：系统显示缩放（125%/150%）与查看器\"适应窗口\"都会破坏 1:1")
        print(f"  2) 用直尺量整幅图案宽度 W（从左边缘黑格到右边缘黑格），应约为 {w_px} 像素对应的实际长度")
        print(f"     方格边长 = W / {cols}    ；再量一次高度 H，方格边长应等于 H / {rows}")
        print(
            f"  3) 若 W/{cols} 与 H/{rows} 相差超过 0.5%，说明显示被非等比拉伸，换显示方式"
        )
        print(f"  4) 标定时用：--size {cw}x{ch} --square <上一步算出的毫米数>")
        print()
        print("拍摄注意：不要正对屏幕（偏 10~20 度），暗环境、低 ISO；")
        print("若照片上出现彩色波纹（摩尔纹），换角度或拉远重拍——摩尔纹会直接毁掉角点检测。")
        return 0

    out = Path(args.out or "checkerboard_A4.svg")
    svg = build_svg(cols, rows, args.square)
    out.write_text(svg, encoding="utf-8")
    print(f"已生成 {out.resolve()}")
    print(f"内角点 {cw}x{ch}，方格 {args.square:g} mm")
    print(f"标定命令中应使用：--size {cw}x{ch} --square {args.square:g}")
    print("打印时选 A4 横向、\"实际大小\"/100%、关闭\"适应页面\"；打印后用卡尺量相邻格边长")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
