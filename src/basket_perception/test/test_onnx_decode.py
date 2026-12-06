"""ONNX 后处理逻辑的单元测试。

为什么单独测这一段：
  检测模型本身是否训好无法在这里验证，但"输出张量如何解码成框"是完全确定的逻辑。
  这段代码出错不会抛异常，只会给出错位的框——表现为"模型明明很准，位置却偏了"，
  排查成本极高。因此用构造张量把三种常见输出布局全部覆盖。

本测试不依赖 onnxruntime：通过 __new__ 绕过构造函数，只验证纯解析逻辑。
"""

import numpy as np
import pytest

from basket_perception.onnx_detector import Detection, OnnxBasketDetector, letterbox


def _bare_detector(fmt: str, conf: float = 0.35) -> OnnxBasketDetector:
    """构造一个只带解析所需属性的实例，跳过模型加载。"""
    det = OnnxBasketDetector.__new__(OnnxBasketDetector)
    det.conf_thres = conf
    det.output_format = fmt
    det.class_ids = None
    return det


def test_letterbox_preserves_aspect_ratio():
    """letterbox 不能改变宽高比，否则正圆会变成椭圆，所有形状判据失效。"""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    out, ratio, (pad_x, pad_y) = letterbox(img, (640, 640))
    assert out.shape[:2] == (640, 640)
    assert ratio == pytest.approx(1.0), "640x480 放到 640x640 时缩放比应为 1"
    assert pad_y == pytest.approx(80, abs=1), "上下应各补 80 像素"
    assert pad_x == pytest.approx(0, abs=1)


def test_yolov8_decode_maps_back_to_original():
    """YOLOv8 风格：(4 + 类别数) x 锚点，坐标需按 letterbox 逆变换还原。"""
    det = _bare_detector("yolov8")
    # 单个目标：中心 (320, 400)，尺寸 100x80，类别 0 分数 0.9，类别 1 分数 0.1
    row = np.zeros((1, 6), dtype=np.float32)
    row[0, :4] = [320.0, 400.0, 100.0, 80.0]
    row[0, 4] = 0.9
    row[0, 5] = 0.1

    ratio, pad_x, pad_y = 1.0, 0.0, 80.0
    dets = det._decode(row, ratio, pad_x, pad_y, n_ch=6)

    assert len(dets) == 1
    d = dets[0]
    assert d.conf == pytest.approx(0.9)
    assert d.cls == 0
    # 还原后：中心 y = (400 - 80) / 1 = 320
    assert d.x1 == pytest.approx(270.0)
    assert d.y1 == pytest.approx(280.0)
    assert d.x2 == pytest.approx(370.0)
    assert d.y2 == pytest.approx(360.0)


def test_yolov5_decode_uses_objectness():
    """YOLOv5 多一个 objectness，最终分数是 obj x cls，不能只用 cls 分数。"""
    det = _bare_detector("yolov5")
    row = np.zeros((1, 6), dtype=np.float32)
    row[0, :4] = [100.0, 100.0, 40.0, 40.0]
    row[0, 4] = 0.5   # objectness
    row[0, 5] = 0.8   # 类别分数

    dets = det._decode(row, 1.0, 0.0, 0.0, n_ch=6)

    assert len(dets) == 1
    assert dets[0].conf == pytest.approx(0.4), "应为 obj*cls = 0.4，而非 0.8 或 0.5"


def test_low_confidence_is_filtered():
    det = _bare_detector("yolov8", conf=0.5)
    row = np.zeros((1, 5), dtype=np.float32)
    row[0, :4] = [320.0, 240.0, 50.0, 50.0]
    row[0, 4] = 0.3
    dets = det._decode(row, 1.0, 0.0, 0.0, n_ch=5)
    assert dets == []


def test_unknown_channel_count_raises_with_guidance():
    """无法判断格式时必须报错并给出可操作提示，而不是静默产出乱框。"""
    det = _bare_detector("auto")
    row = np.zeros((1, 3), dtype=np.float32)
    with pytest.raises(RuntimeError) as exc:
        det._decode(row, 1.0, 0.0, 0.0, n_ch=3)
    assert "output_format" in str(exc.value)


def test_detection_clamp_keeps_box_inside_image():
    """框超出图像边界时必须裁剪，否则后续 ROI 切片会得到空数组。"""
    d = Detection(-10.0, -5.0, 700.0, 500.0, 0.9, 0)
    c = d.clamp(640, 480)
    assert c.x1 == 0.0 and c.y1 == 0.0
    assert c.x2 == 639.0 and c.y2 == 479.0
    assert c.conf == 0.9


def test_format_guess_matches_decoder_names():
    """格式推测返回的名字必须与解码器分支一致，否则用户照抄参数会跑不通。

    这两个名字来自同一处定义（onnx_detector.guess_output_format），
    测试在此锁死它们，避免日后改了一边忘了另一边。
    """
    from basket_perception.onnx_detector import guess_output_format

    assert guess_output_format((1, 6, 100))[0] == "xyxy6"
    assert guess_output_format((1, 84, 8400))[0] == "yolov8"
    assert guess_output_format((1, 25200, 85))[0] == "yolov5"
    # 锚点维为动态（None 或符号名）时无法判断，应如实返回 unknown 而不是猜错
    assert guess_output_format((1, "num_boxes", 85))[0] == "unknown"
