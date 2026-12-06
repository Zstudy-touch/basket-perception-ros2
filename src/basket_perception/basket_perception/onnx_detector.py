"""ONNX 检测模型封装，用于给篮筐提供候选区域（ROI）。

【为什么不是让 ONNX 直接输出三维位置】
  检测模型输出的是图像平面上的矩形框，而任务要的是三维位置。
  从矩形框到三维位置至少有三种做法，各有致命问题：
    (a) 用框宽反推距离 —— 框是外接矩形，随透视和姿态剧烈变化，误差 20% 以上；
    (b) 用框中心当圆心   —— 框中心不等于圆心，斜视时偏差可达几十像素；
    (c) 训练网络回归椭圆参数或直接回归 xyz —— 可以，但需要重训且失去可解释性。
  因此本项目的分工是：检测模型负责【在哪里】，椭圆拟合 + PnP 负责【有多准】。
  这样既有深度模型的抗干扰能力，又保留了亚像素级的几何精度和可解释的残差。

【输出格式兼容性】
  不同 YOLO 版本导出的 ONNX 输出布局不同，本模块做了自适应：
    - (1, N, 6)    xyxy 或 cxcywh + conf + cls（部分自训练/导出脚本）
    - (1, 4+C, N)  YOLOv8/v11 anchor-free（前 4 个是 cxcywh，其余是类别分数）
    - (1, 5+C, N)  YOLOv5（多一个 objectness）
  无法自动判断时会打印实际形状并提示用 --format 显式指定，而不是静默给出错误结果。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

try:
    import onnxruntime as ort
except ImportError:  # 允许在未安装 onnxruntime 的环境中导入本模块
    ort = None


@dataclass
class Detection:
    """图像坐标系下的检测框，单位：像素。"""

    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls: int

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    def clamp(self, w: int, h: int) -> "Detection":
        return Detection(
            max(0.0, min(self.x1, w - 1)),
            max(0.0, min(self.y1, h - 1)),
            max(0.0, min(self.x2, w - 1)),
            max(0.0, min(self.y2, h - 1)),
            self.conf,
            self.cls,
        )


def letterbox(
    img: np.ndarray, new_shape: tuple[int, int], color: tuple[int, int, int] = (114, 114, 114)
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """等比缩放并补边到目标尺寸，返回缩放比与左上角填充量。

    必须用 letterbox 而不是直接 resize：直接拉伸会改变圆的轴比，
    使一个正圆变成椭圆，后面所有基于椭圆形状的判据全部失效。
    """
    h, w = img.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    new_w, new_h = int(round(w * r)), int(round(h * r))
    if (new_w, new_h) != (w, h):
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    dw = (new_shape[1] - new_w) / 2.0
    dh = (new_shape[0] - new_h) / 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(
        img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return img, r, (left, top)


def guess_output_format(shape) -> tuple[str, str]:
    """根据 ONNX 输出形状推测后处理格式，返回 (format, 人类可读说明)。

    放在解码器而不是诊断脚本里，是为了让"推测"与"解码"共用同一份定义，
    避免两边名字不一致导致用户照抄参数却跑不通。
    """
    dims = [d for d in shape if isinstance(d, int)]
    if len(dims) != 3:
        return "unknown", f"输出不是 3 维（{shape}），需要手工确认"

    a, b = dims[1], dims[2]
    ch = min(a, b)
    anchors = max(a, b)

    if ch == 5:
        # 单类别 anchor-free 最简形态：4 框 + 1 类。本项目实际使用的模型即此形状
        # （输入 448x448，输出 [1,5,4116]，4116 = 56²+28²+14² 三个尺度）。
        # 必须单列这一支：若落到下面的 ch>6 分支会直接报"无法判断格式"。
        return "yolov8", f"每锚 5 个数 = 4 框 + 1 类（单类 anchor-free）；锚点 {anchors} 个"
    if ch == 6:
        return "xyxy6", f"每锚 6 个数，应为 xyxy+conf+cls；锚点 {anchors} 个"
    if ch > 6:
        n8 = ch - 4
        n5 = ch - 5
        common = (1, 2, 3, 5, 10, 20, 80, 90)
        if n8 in common:
            return "yolov8", f"每锚 {ch} 个数 = 4 框 + {n8} 类（YOLOv8/v11 风格）"
        if n5 in common:
            return "yolov5", f"每锚 {ch} 个数 = 4 框 + 1 obj + {n5} 类（YOLOv5 风格）"
        return "yolov8", (
            f"每锚 {ch} 个数，推测为 4 框 + {n8} 类；若结果全错，改试 yolov5"
        )
    return "unknown", f"每锚只有 {ch} 个数，无法解析"


class OnnxBasketDetector:
    """对 ONNX 检测模型的薄封装，只暴露 detect()。"""

    def __init__(
        self,
        model_path: str,
        conf_thres: float = 0.35,
        iou_thres: float = 0.45,
        input_size: int = 0,
        output_format: str = "auto",
        class_ids: list[int] | None = None,
        providers: list[str] | None = None,
    ) -> None:
        if ort is None:
            raise RuntimeError(
                "未安装 onnxruntime。安装："
                "pip install -i https://pypi.tuna.tsinghua.edu.cn/simple onnxruntime"
            )

        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.output_format = output_format
        self.class_ids = class_ids

        if providers is None:
            # CUDA 优先，但回落到 CPU 而不是报错——任务跑通比快 10 ms 重要
            available = ort.get_available_providers()
            providers = [
                p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                if p in available
            ] or ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(model_path, providers=providers)
        self.providers = self.session.get_providers()

        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        # 动态维度（None 或字符串）无法直接使用，回退到 640
        h = shape[2] if isinstance(shape[2], int) else 640
        w = shape[3] if isinstance(shape[3], int) else 640
        if input_size > 0:
            h = w = input_size
        self.input_hw = (h, w)

        self.is_nchw = len(shape) == 4 and shape[1] in (1, 3)

    # ------------------------------------------------------------------ 推理
    def _preprocess(self, bgr: np.ndarray):
        img, ratio, pad = letterbox(bgr, self.input_hw)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if self.is_nchw:
            img = np.transpose(img, (2, 0, 1))
        img = np.expand_dims(img, 0)
        return np.ascontiguousarray(img), ratio, pad

    def detect(self, bgr: np.ndarray) -> list[Detection]:
        """返回按置信度降序排列的检测框（已还原到原图坐标）。"""
        h0, w0 = bgr.shape[:2]
        blob, ratio, (pad_x, pad_y) = self._preprocess(bgr)
        outputs = self.session.run(None, {self.input_name: blob})
        out = np.asarray(outputs[0])

        # 统一成 (N, C)
        if out.ndim == 3:
            out = out[0]
        if out.ndim != 2:
            raise RuntimeError(f"无法解析的输出形状 {out.shape}")

        # 判断哪个维度是锚点数：通常锚点数远大于每锚的通道数
        if out.shape[0] < out.shape[1]:
            out = out.T
        n_ch, anchors = out.shape[1], out.shape[0]

        dets = self._decode(out, ratio, pad_x, pad_y, n_ch)
        if not dets:
            return []

        dets.sort(key=lambda d: d.conf, reverse=True)
        boxes = [[d.x1, d.y1, d.width, d.height] for d in dets]
        scores = [d.conf for d in dets]
        idx = cv2.dnn.NMSBoxes(boxes, scores, self.conf_thres, self.iou_thres)
        if len(idx) == 0:
            return []
        flat = np.array(idx).reshape(-1).tolist()
        return [dets[i].clamp(w0, h0) for i in flat]

    def _decode(self, out, ratio, pad_x, pad_y, n_ch) -> list[Detection]:
        """把不同布局的输出解码成统一 Detection 列表。"""
        fmt = self.output_format
        if fmt == "auto":
            if n_ch == 5:
                # 4 框 + 1 类：单类 anchor-free。与 guess_output_format 保持同一判定，
                # 否则自检脚本报 yolov8、解码器却抛异常，用户会以为是模型坏了。
                fmt = "yolov8"
            elif n_ch == 6:
                fmt = "xyxy6"
            elif n_ch >= 7:
                fmt = "yolov8" if n_ch < 90 else "yolov8"
            else:
                raise RuntimeError(
                    f"输出通道数 {n_ch} 无法自动判断格式。\n"
                    f"实际形状 {out.shape}，请用 output_format 参数显式指定：\n"
                    f"  xyxy6（6 通道，xyxy+conf+cls） / yolov5（5+C） / yolov8（4+C）"
                )

        dets: list[Detection] = []
        if fmt == "xyxy6":
            # 自训练导出的常见格式：[x1,y1,x2,y2,conf,cls]
            for row in out:
                conf = float(row[4])
                if conf < self.conf_thres:
                    continue
                cls = int(row[5])
                if self.class_ids and cls not in self.class_ids:
                    continue
                dets.append(
                    Detection(
                        (float(row[0]) - pad_x) / ratio,
                        (float(row[1]) - pad_y) / ratio,
                        (float(row[2]) - pad_x) / ratio,
                        (float(row[3]) - pad_y) / ratio,
                        conf,
                        cls,
                    )
                )
            return dets

        if fmt == "yolov5":
            # [cx,cy,w,h,obj, cls...]
            cls_scores = out[:, 5:]
            cls_idx = cls_scores.argmax(axis=1)
            cls_conf = cls_scores.max(axis=1)
            confs = out[:, 4] * cls_conf
        elif fmt == "yolov8":
            # [cx,cy,w,h, cls...] 无 objectness
            cls_scores = out[:, 4:]
            cls_idx = cls_scores.argmax(axis=1)
            confs = cls_scores.max(axis=1)
        else:
            raise RuntimeError(f"未知的输出格式 {fmt}")

        for i in range(out.shape[0]):
            conf = float(confs[i])
            if conf < self.conf_thres:
                continue
            cls = int(cls_idx[i])
            if self.class_ids and cls not in self.class_ids:
                continue
            cx, cy, bw, bh = (float(v) for v in out[i, :4])
            dets.append(
                Detection(
                    (cx - bw / 2.0 - pad_x) / ratio,
                    (cy - bh / 2.0 - pad_y) / ratio,
                    (cx + bw / 2.0 - pad_x) / ratio,
                    (cy + bh / 2.0 - pad_y) / ratio,
                    conf,
                    cls,
                )
            )
        return dets

    def describe(self) -> str:
        """给启动日志用的一行摘要，便于回放时确认加载的是哪个模型。"""
        inp = self.session.get_inputs()[0]
        outs = ", ".join(str(o.shape) for o in self.session.get_outputs())
        return (
            f"ONNX 已加载 | 输入 {inp.name}{inp.shape} | "
            f"输出 {outs} | provider={self.providers[0]}"
        )
