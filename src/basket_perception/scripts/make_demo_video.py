#!/usr/bin/env python3
"""生成 1~2 分钟的演示视频：在回放画面上实时显示篮筐三维位置与结果状态。

【为什么单独写这个脚本，而不复用 eval_offline.py 的 --dump-video】
  eval_offline 的画面是给"调试"看的：只写了状态和一个距离，字体小、没有位置、
  中文也画不出来。演示录屏的要求是"展示三维位置与结果状态，并说明何时可用、
  何时停用"——需要中文标注、面板式布局、以及失效原因的字幕说明。
  但两者必须共用同一份解算与判据代码，否则"演示"与"指标"会对不上，
  所以这里只重写渲染，不重写算法：检测、解算、判据、平滑全部导入自 basket_perception。

【坐标系】
  屏幕上显示的坐标按 base_link 口径（与 ROS 节点发布的一致）：
      x 向前（机身朝向，即相机光轴方向）
      y 向左
      z 向上
  而 pipeline 内部的 tvec 是相机光学系（x 右 / y 下 / z 前），
  因此需要一次固定换轴：x_b = z_c，y_b = -x_c，z_b = -y_c。
  这一步不做的话，屏幕上"z"会变成深度，评审一眼就能看出与文档不符。

【两遍处理】
  第一遍只跑算法、收集每帧结果（不渲染），第二遍重新解码视频、按结果画图。
  这样"首次出现某类失效原因"的字幕可以在渲染前就确定，不必边画边猜。

用法：
  python3 scripts/make_demo_video.py \
      --video <视频> --model models/basket_yolov8_448.onnx \
      --calib config/camera_phone_1280x720.yaml \
      --out results/demo.mp4 --csv results/demo.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from basket_perception.intrinsics import load_camera_yaml  # noqa: E402
from basket_perception.onnx_detector import OnnxBasketDetector  # noqa: E402
from basket_perception.pipeline import (  # noqa: E402
    DetectorParams,
    TemporalSmoother,
    observation_from_box,
    pose_from_box,
)
from basket_perception.status import (  # noqa: E402
    Observation,
    Thresholds,
    evaluate,
    status_name,
)

# ---------------- 配色 ----------------
# 三态配色与 eval_offline / RViz 一致：绿=实测，黄=短时保持，红=不可用。
# 颜色在整段视频里保持稳定，观众才能靠颜色本身读出"系统承认自己不知道"的时刻。
COLORS = {
    "MEASURED": (0, 200, 90),
    "PREDICTED": (240, 170, 20),
    "INVALID": (230, 55, 55),
}

# 失效原因 -> (短标签, 字幕说明)。字幕只在该原因首次出现时弹出一次，
# 避免整段视频被重复文字堆满
REASON_TEXT = {
    "no_candidate": ("篮圈不在视野", "视野内无有效检测：本帧不输出位置，判为不可用"),
    "truncated_at_border": ("篮圈出画", "篮圈被画面边界截断，可见弧段不足一圈：中心不可信，判为不可用"),
    "range_out_of_spec": ("距离越界", "解算距离超出 [0.80, 8.00] m：模型外推不可信，判为不可用"),
    "aspect_degenerate": ("侧视过强", "长短轴比超过 12（约 85°）：透视信息退化，判为不可用"),
    "area_out_of_band": ("目标尺寸越界", "目标过小（噪声主导）或过大（出画风险）：判为不可用"),
    "residual_high": ("椭圆不自洽", "投影椭圆与观测椭圆差异过大：拟合可能锁到别的轮廓，判为不可用"),
    "temporal_jump": ("输出跳变", "相邻帧位移超过 6 m/s 的物理上限：视为选错目标，判为不可用"),
    "tf_unavailable": ("坐标变换缺失", "查不到 base_link 变换：位置无法表达，判为不可用"),
}


def reason_key(reason: str) -> str:
    """把 'range_out_of_spec: 0.75 m 超出 ...' 压成 'range_out_of_spec'。"""
    return reason.split(":")[0].strip()


def to_base_link(xc: float, yc: float, zc: float) -> tuple[float, float, float]:
    """相机光学系 (x 右 / y 下 / z 前) -> base_link (x 前 / y 左 / z 上)。

    这是一个固定的换轴关系，不涉及三角函数：
      向前  = 相机 z
      向左  = -相机 x（相机 x 向右）
      向上  = -相机 y（相机 y 向下）
    """
    return zc, -xc, -yc


@dataclass
class FrameResult:
    frame: int
    t: float
    status: str
    reason: str
    confidence: float
    pos_cam: tuple[float, float, float] | None
    box: tuple[float, float, float, float] | None
    aspect: float
    residual: float


@dataclass
class DemoRun:
    results: list[FrameResult] = field(default_factory=list)
    first_seen: dict[str, int] = field(default_factory=dict)


def load_thresholds(path: str) -> Thresholds:
    """从节点参数文件读取判据阈值。

    不能直接用 Thresholds() 的默认值：那是"相机正对 + 结构光"场景的初始猜测
    （max_aspect=3.2、min_range=0.6），套到手手机侧视数据上会把绝大多数帧判为
    失效。本项目的阈值是实测标定后写进 params_phone.yaml 的（max_aspect=12 等），
    演示片必须与节点用同一份，否则"演示"和"指标"会各说一套。
    """
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    prm = cfg["basket_detector"]["ros__parameters"]
    return Thresholds(
        max_aspect=float(prm.get("max_aspect", 12.0)),
        min_area_ratio=float(prm.get("min_area_ratio", 0.0006)),
        max_area_ratio=float(prm.get("max_area_ratio", 0.45)),
        max_residual_px=float(prm.get("max_residual_px", 4.0)),
        min_range_m=float(prm.get("min_range_m", 0.8)),
        max_range_m=float(prm.get("max_range_m", 8.0)),
        max_depth_deviation=float(prm.get("max_depth_deviation", 0.25)),
        enable_jump_check=bool(prm.get("enable_jump_check", True)),
        max_jump_speed_mps=float(prm.get("max_jump_speed_mps", 6.0)),
    )


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """优先用微软雅黑；找不到就退到黑体；再不行用 PIL 内置位图字体。

    演示视频里必须能写中文，用 PIL 而不是 cv2.putText 的唯一原因就在这里：
    cv2 的 Hershey 字体只支持 ASCII，中文会变成一串问号。
    """
    candidates = [
        "C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def rounded_panel(
    img: Image.Image, xy: tuple[int, int, int, int], alpha: int = 170, radius: int = 14
) -> None:
    """在 RGB 图上叠一块半透明圆角底板。

    半透明而不是纯黑：保留画面内容，评审能同时看到"检测框在哪儿"和"数字是多少"。
    """
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    d.rounded_rectangle(xy, radius=radius, fill=(12, 14, 18, alpha))
    img.paste(Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB"), (0, 0))


def run_algorithm(args) -> DemoRun:
    """第一遍：把整段视频跑一遍算法，返回逐帧结果。"""
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"无法打开视频：{args.video}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    K, D, _ = load_camera_yaml(args.calib)
    radius = 0.5 * args.diameter

    onnx = OnnxBasketDetector(args.model, conf_thres=args.conf, output_format="auto")
    print(onnx.describe())

    params = DetectorParams(bbox_axis_tolerance=0.50)
    smoother = TemporalSmoother(window=5, max_hold=5)
    th = load_thresholds(args.params)  # 与节点同一份阈值，避免两套口径

    run = DemoRun()
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        dets = onnx.detect(frame)
        if dets:
            det = max(dets, key=lambda d: d.conf)
            pose = pose_from_box(det, K, radius)
            obs = observation_from_box(det, frame.shape[:2], pose.range_m)
            obs.tf_ok = True
            verdict = evaluate(obs, th)
            tv = pose.tvec.ravel()
            box = (det.x1, det.y1, det.x2, det.y2)
        else:
            pose = None
            # 无检测：显式声明"没有候选"，并置 tf_ok=True。
            # 离线脚本不涉及 TF，若不置 True 会被误判成 tf_unavailable，
            # 把真正的原因（视野里没有篮圈）盖掉
            verdict = evaluate(Observation(has_candidate=False, tf_ok=True), th)
            tv = None
            box = None

        status = status_name(verdict.status)
        reason = verdict.reason
        pos = None

        # 时间域语义与节点/离线评估完全一致：只有 MEASURED 的观测才进平滑器，
        # 无观测时由平滑器决定"沿用"（PREDICTED）还是"放弃"（INVALID）
        accepted = status == "MEASURED"
        smoothed, gap = smoother.update(np.array(tv) if accepted and tv is not None else None)
        if smooth_ok := (smoothed is not None):
            pos = (float(smoothed[0]), float(smoothed[1]), float(smoothed[2]))
            if not accepted:
                status = "PREDICTED"
                reason = f"hold_last_measurement: 连续 {gap} 帧无有效观测"

        key = reason_key(reason)
        if status != "MEASURED" and key in REASON_TEXT and key not in run.first_seen:
            run.first_seen[key] = idx

        run.results.append(
            FrameResult(
                frame=idx,
                t=idx / fps,
                status=status,
                reason=reason,
                confidence=float(verdict.confidence),
                pos_cam=pos if smooth_ok else None,
                box=box,
                aspect=float(obs.aspect) if pose is not None else math.nan,
                residual=float(obs.residual_px) if pose is not None else math.nan,
            )
        )
        idx += 1
        if args.limit and idx >= args.limit:
            break
        if idx % 200 == 0:
            print(f"  已处理 {idx} 帧", flush=True)

    cap.release()
    return run


def card(text_lines: list[tuple[str, int, tuple[int, int, int]]], size: tuple[int, int]) -> np.ndarray:
    """生成一张纯色信息卡（片头/片尾）。返回 BGR 图像。"""
    w, h = size
    img = Image.new("RGB", (w, h), (16, 19, 24))
    d = ImageDraw.Draw(img)
    y = int(h * 0.22)
    for text, fsize, color in text_lines:
        font = load_font(fsize, bold=fsize >= 36)
        d.text((int(w * 0.08), y), text, font=font, fill=color)
        y += int(fsize * 1.55)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def render(run: DemoRun, args, size: tuple[int, int], fps: float) -> None:
    """第二遍：重新解码原视频，把结果画上去，输出演示片。"""
    w, h = size
    cap = cv2.VideoCapture(args.video)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    total = len(run.results)
    meas = sum(1 for r in run.results if r.status == "MEASURED")
    pred = sum(1 for r in run.results if r.status == "PREDICTED")
    invalid = sum(1 for r in run.results if r.status == "INVALID")

    # ---- 片头（2 秒）：说明这段片子要看什么 ----
    head = card(
        [
            ("篮筐三维定位 · 回放演示", 46, (235, 238, 242)),
            ("单目 + 实测外径 0.495 m   1280×720 / 30 fps", 26, (150, 158, 168)),
            ("左上：base_link 下的三维位置（x 前 / y 左 / z 上）与结果状态", 26, (150, 158, 168)),
            ("画面中蓝色框为模型原始预测；绿色框/十字为系统输出", 26, (150, 158, 168)),
            ("颜色：绿=实测可用   黄=短时保持   红=判为不可用", 26, (150, 158, 168)),
        ],
        size,
    )
    for _ in range(int(fps * 2)):
        vw.write(head)

    font_status = load_font(38, bold=True)
    font_body = load_font(25)
    font_small = load_font(20)
    font_chip = load_font(18)

    idx = 0
    while True:
        ok, frame_bgr = cap.read()
        if not ok or idx >= total:
            break
        r = run.results[idx]

        # ---- 几何标注：框 + 圆心十字（颜色随状态变） ----
        color = COLORS.get(r.status, COLORS["INVALID"])
        # COLORS 是按 PIL（RGB）定义的，cv2 要 BGR，必须换序。
        # 不换的后果很具体：INVALID 的 (230,55,55) 会被当成 B=230 画成蓝色，
        # 而图例里写的是"红=停用"，一眼就穿帮
        color_bgr = (color[2], color[1], color[0])
        if r.box is not None:
            x1, y1, x2, y2 = (int(v) for v in r.box)
            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color_bgr, 2)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            cv2.drawMarker(frame_bgr, (cx, cy), color_bgr, cv2.MARKER_CROSS, 22, 2)

        img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

        # ---- 左上信息面板 ----
        # 不透明度取 210：输入视频里已经烧了模型的预测框与标签，
        # 用 175 会让底下的"篮筐 0.76"透上来，与本面板的原因行叠字
        panel_w, panel_h = 520, 158
        rounded_panel(img, (18, 16, 18 + panel_w, 16 + panel_h), alpha=210)
        d = ImageDraw.Draw(img)
        # PREDICTED 必须写明"不是本帧观测"，否则录屏里会被误读成"系统一直有数"
        label = {"MEASURED": "MEASURED · 实测可用",
                 "PREDICTED": "PREDICTED · 沿用上次观测",
                 "INVALID": "INVALID · 判为不可用"}[r.status]
        d.text((34, 26), label, font=font_status, fill=color)

        if r.pos_cam is not None:
            xb, yb, zb = to_base_link(*r.pos_cam)
            rng = math.sqrt(sum(v * v for v in r.pos_cam))
            d.text(
                (34, 78),
                f"位置  x {xb:+.2f}  y {yb:+.2f}  z {zb:+.2f}  m",
                font=font_body,
                fill=(232, 236, 240),
            )
            # 这里刻意不显示 confidence：本项目把它定义为"各判据余量的最小值"，
            # 面积占比一项天生落在量程带的一侧，数值常在 0.02~0.06，写在屏幕上
            # 会让人误以为"只有 5% 可信"。改为直接给出可解释的中间量。
            res_txt = "n/a" if r.residual < 0 else f"{r.residual:.1f}px"
            d.text(
                (34, 112),
                f"距离 {rng:.2f} m   aspect {r.aspect:.1f}   残差 {res_txt}",
                font=font_body,
                fill=(178, 186, 196),
            )
        else:
            # 不可用时不给数字：这一条与 README 的约定一致——宁可不显示，
            # 也不要把上一次的值当成本次观测
            d.text((34, 78), "位置  未输出（本帧判定不可用）", font=font_body, fill=(240, 150, 150))
            short, _ = REASON_TEXT.get(reason_key(r.reason), ("", ""))
            d.text(
                (34, 112),
                f"原因  {short or reason_key(r.reason)}",
                font=font_body,
                fill=(178, 186, 196),
            )

        # ---- 右上：帧号 + 时间（便于对齐文档里的帧号） ----
        prog = f"{r.frame + 1} / {total}   t={r.t:.1f}s"
        tw = d.textlength(prog, font=font_small)
        rounded_panel(img, (w - int(tw) - 44, 16, w - 12, 56), alpha=170, radius=8)
        d = ImageDraw.Draw(img)
        d.text((w - 26 - int(tw), 24), prog, font=font_small, fill=(210, 216, 224))

        # ---- 底部图例（常驻） ----
        # 先铺半透明底板：地面是浅蓝色时，纯文字几乎看不见
        rounded_panel(img, (16, h - 58, 336, h - 14), alpha=150, radius=10)
        d = ImageDraw.Draw(img)
        legend = [("绿 实测", COLORS["MEASURED"]), ("黄 保持", COLORS["PREDICTED"]),
                  ("红 停用", COLORS["INVALID"])]
        lx = 26
        for text, col in legend:
            d.ellipse((lx, h - 36, lx + 12, h - 24), fill=col)
            d.text((lx + 18, h - 40), text, font=font_chip, fill=(210, 216, 224))
            lx += 105

        # ---- 失效原因字幕（该原因首次出现后的 2.5 秒内） ----
        # 必须用"当前帧的原因"去查窗口：不同原因可能前后脚出现，
        # 若遍历所有原因，会出现面板写"距离越界"、字幕却解释"篮圈出画"的张冠李戴
        cur = reason_key(r.reason)
        f0 = run.first_seen.get(cur)
        if r.status != "MEASURED" and f0 is not None and f0 <= r.frame < f0 + int(fps * 2.5) and cur in REASON_TEXT:
            text = REASON_TEXT[cur][1]
            tw = d.textlength(text, font=font_body)
            bx0 = int((w - tw) / 2) - 22
            rounded_panel(img, (bx0, h - 118, bx0 + int(tw) + 44, h - 66), alpha=210)
            d.text((bx0 + 22, h - 108), text, font=font_body, fill=(248, 226, 180))

        vw.write(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
        idx += 1
        if args.limit and idx >= args.limit:
            break

    cap.release()

    # ---- 片尾（4 秒）：统计结论 ----
    reasons: dict[str, int] = {}
    for r in run.results:
        if r.status == "INVALID":
            reasons[reason_key(r.reason)] = reasons.get(reason_key(r.reason), 0) + 1
    top = sorted(reasons.items(), key=lambda kv: -kv[1])[:3]
    lines = [
        ("本段结论", 42, (235, 238, 242)),
        (f"总帧 {total}   MEASURED {meas / total * 100:.1f}%   "
         f"PREDICTED {pred / total * 100:.1f}%   INVALID {invalid / total * 100:.1f}%", 28, (150, 210, 170)),
    ]
    for key, n in top:
        short = REASON_TEXT.get(key, (key, ""))[0]
        pct = n / total * 100
        pct_txt = "<0.1%" if pct < 0.05 else f"{pct:.1f}%"
        lines.append((f"停用原因  {short}：{n} 帧（{pct_txt}）", 26, (200, 150, 150)))
    lines.append(("判据为短路式：任何一条不通过即停止输出，不做加权平均", 22, (140, 148, 158)))
    tail = card(lines, size)
    for _ in range(int(fps * 4)):
        vw.write(tail)
    vw.release()

    print(f"\n演示片已写入 {args.out}（约 {(total + fps * 6) / fps:.0f} 秒）")
    print(f"MEASURED {meas / total * 100:.1f}%  PREDICTED {pred / total * 100:.1f}%  "
          f"INVALID {invalid / total * 100:.1f}%")
    for key, n in top:
        print(f"  {key:22s} {n:5d} 帧")


def write_csv(run: DemoRun, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        # base_link 口径与前缀一致，便于人工核对时不用再换算
        w.writerow(["frame", "t", "status", "reason", "confidence", "x_fwd", "y_left", "z_up", "range_m"])
        for r in run.results:
            if r.pos_cam is None:
                w.writerow([r.frame, f"{r.t:.3f}", r.status, r.reason, f"{r.confidence:.3f}",
                            "", "", "", ""])
            else:
                xb, yb, zb = to_base_link(*r.pos_cam)
                rng = math.sqrt(sum(v * v for v in r.pos_cam))
                w.writerow([r.frame, f"{r.t:.3f}", r.status, r.reason, f"{r.confidence:.3f}",
                            f"{xb:.4f}", f"{yb:.4f}", f"{zb:.4f}", f"{rng:.4f}"])
    print(f"逐帧结果已写入 {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description="生成篮筐定位演示片（三维位置 + 结果状态）")
    ap.add_argument("--video", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument(
        "--params",
        default="src/basket_perception/config/params_phone.yaml",
        help="节点参数文件，判据阈值从这里读，保证与节点一致",
    )
    ap.add_argument("--out", required=True, help="输出 mp4")
    ap.add_argument("--csv", default="", help="逐帧结果 CSV（可选）")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--diameter", type=float, default=0.495)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    print("第一遍：跑算法…", flush=True)
    run = run_algorithm(args)
    print(f"共 {len(run.results)} 帧，开始渲染…", flush=True)
    render(run, args, size, fps)
    if args.csv:
        write_csv(run, args.csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
