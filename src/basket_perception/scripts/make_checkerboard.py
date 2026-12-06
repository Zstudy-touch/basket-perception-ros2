#!/usr/bin/env python3
"""生成用于相机内参标定的棋盘格（A4 横向 SVG）。

为什么用 SVG 而不是 PNG：
  PNG 打印时会被"适应页面"缩放，导致方格实际尺寸不是标称值。
  而标定算法拿到的 square 参数是标称值，两者不一致会让内参按比例错误，
  且这种错误在标定报告中看不出来（RMS 依然很小），只在测距时才暴露。
  SVG 用毫米作为物理单位，浏览器打印时可选"实际大小"，尺寸精确。

生成后：
  1. 用浏览器打开 checkerboard.svg
  2. 打印设置选 A4 横向、"实际大小"/100%、关闭"适应页面"
  3. 打印完用游标卡尺量任意两个相邻内角点的距离，必须等于 25.0 mm
     若不等，按实测值反算：--square 参数填实测毫米数 / 1000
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


def main() -> int:
    ap = argparse.ArgumentParser(description="生成标定棋盘格 SVG")
    ap.add_argument("--corners", default="8x6", help="内角点数，默认 8x6")
    ap.add_argument("--square", type=float, default=25.0, help="方格边长 mm，默认 25")
    ap.add_argument("--out", default="checkerboard.svg", help="输出路径")
    args = ap.parse_args()

    try:
        cw, ch = (int(v) for v in args.corners.lower().split("x"))
    except ValueError:
        ap.error("--corners 格式应为 8x6")

    # 内角点数 -> 方格数
    svg = build_svg(cw + 1, ch + 1, args.square)
    out = Path(args.out)
    out.write_text(svg, encoding="utf-8")

    print(f"已生成 {out.resolve()}")
    print(f"内角点 {cw}x{ch}，方格 {args.square:g} mm")
    print(f"标定命令中应使用：--size {cw}x{ch} --square {args.square / 1000.0}")
    print("打印后务必实测两个相邻内角点的间距，不等于标称值时按实测值改 --square")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
