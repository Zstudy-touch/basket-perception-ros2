#!/usr/bin/env python3
"""诊断 ONNX 检测模型的输入输出规格，并给出参数建议。

为什么需要这一步：
  不同 YOLO 版本导出的 ONNX，输出布局完全不同（通道在前还是在后、
  有没有 objectness）。猜错不会报错，只会得到一堆乱框，然后误以为是模型训坏了。
  本脚本把真实形状打印出来，并给出对应的 onnx_format 取值。

用法：
  python3 probe_onnx.py basket.onnx
  python3 probe_onnx.py basket.onnx --image frame.jpg    # 顺带跑一次推理看真实输出
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# 允许直接以脚本方式运行（不经 colcon 安装）时也能找到包
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from basket_perception.onnx_detector import guess_output_format  # noqa: E402

try:
    import onnxruntime as ort
except ImportError:
    print(
        "未安装 onnxruntime。安装命令：\n"
        "  pip install -i https://pypi.tuna.tsinghua.edu.cn/simple onnxruntime",
        file=sys.stderr,
    )
    raise SystemExit(1)


def guess_format(shape: tuple) -> tuple[str, str]:
    """兼容旧调用名；实际实现位于解码器内，保证与后处理共用同一份定义。"""
    return guess_output_format(shape)


def main() -> int:
    ap = argparse.ArgumentParser(description="诊断 ONNX 模型")
    ap.add_argument("model", help="onnx 文件路径")
    ap.add_argument("--image", default="", help="可选：用一张图跑一次推理")
    args = ap.parse_args()

    path = Path(args.model)
    if not path.is_file():
        print(f"模型不存在：{path}", file=sys.stderr)
        return 1

    providers = ort.get_available_providers()
    sess = ort.InferenceSession(str(path), providers=providers)

    print("=" * 60)
    print(f"模型：{path.resolve()}")
    print(f"可用 provider：{', '.join(providers)}")
    print(f"实际使用：{', '.join(sess.get_providers())}")
    print("-" * 60)

    inp = sess.get_inputs()[0]
    print(f"输入名：{inp.name}")
    print(f"输入形状：{inp.shape}    类型：{inp.type}")

    shape = inp.shape
    if len(shape) == 4:
        h = shape[2] if isinstance(shape[2], int) else "动态"
        w = shape[3] if isinstance(shape[3], int) else "动态"
        print(f"输入分辨率：{h} x {w}")
        if h == "动态":
            print("  提示：动态尺寸，需用 onnx_input_size 参数显式指定（建议 640）")
        layout = "NCHW" if isinstance(shape[1], int) and shape[1] in (1, 3) else "NHWC"
        print(f"布局推测：{layout}")
    else:
        print(f"警告：输入不是 4 维（{shape}），需要手工适配")

    print("-" * 60)
    for i, out in enumerate(sess.get_outputs()):
        print(f"输出[{i}] 名：{out.name}")
        print(f"输出[{i}] 形状：{out.shape}    类型：{out.type}")
        fmt, hint = guess_format(out.shape)
        print(f"  推测格式：{fmt}")
        print(f"  说明：{hint}")

    if args.image:
        print("-" * 60)
        import cv2

        img = cv2.imread(args.image)
        if img is None:
            print(f"无法读取图片：{args.image}", file=sys.stderr)
            return 1
        h = shape[2] if len(shape) == 4 and isinstance(shape[2], int) else 640
        w = shape[3] if len(shape) == 4 and isinstance(shape[3], int) else 640
        blob = cv2.resize(img, (w, h))
        blob = cv2.cvtColor(blob, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None]
        out = sess.run(None, {inp.name: np.ascontiguousarray(blob)})[0]
        print(f"实测输出形状：{out.shape}   dtype={out.dtype}")
        print(f"取值范围：[{float(out.min()):.4f}, {float(out.max()):.4f}]")
        flat = out.reshape(-1)
        print(f"前 10 个数值：{np.round(flat[:10], 4).tolist()}")
        print(
            "\n若数值范围在 0~1 之外（例如出现几百的坐标值），"
            "说明模型未做归一化输出，需要改用后处理方式，请把本段输出发回分析。"
        )

    print("=" * 60)
    print("把上面的【输入形状】与【推测格式】填进 params 文件：")
    print("  onnx_input_size: <输入宽高，如 640>")
    print("  onnx_format: <推测格式，如 yolov8>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
