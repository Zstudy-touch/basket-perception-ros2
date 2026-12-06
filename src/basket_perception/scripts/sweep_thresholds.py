#!/usr/bin/env python3
"""阈值扫参：用逐帧指标 CSV 反推最合适的判据工作点。

为什么不在节点里直接扫：
  重新跑一遍图像处理来试一组阈值，640x480 的 60 s 数据约需 1-2 分钟；
  十组阈值就是二十分钟，且每次结果受浮点噪声影响。把指标先落成 CSV，
  扫参退化为纯数值计算，毫秒级完成且完全可复现。

输入：
  --metrics  detector_node 的 metrics_csv 输出（可给多个，横向拼接）
  --labels   可选，人工标注文件，两列：stamp_sec,is_valid(0/1)

没有 labels 时输出"判定通过率随阈值变化"的曲线；
有 labels 时输出真正的 TPR / FPR / F1，并给出推荐工作点。

用法：
  python3 sweep_thresholds.py --metrics run_normal.csv run_hard.csv
  python3 sweep_thresholds.py --metrics run_hard.csv --labels hard_labels.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from basket_perception.status import (  # noqa: E402
    STATUS_MEASURED,
    Observation,
    Thresholds,
    evaluate,
)


def _num(value: str, default: float = 0.0) -> float:
    """空字符串与 'nan' 都视为缺失，避免 float('') 直接抛异常打断整轮扫参。"""
    if value is None:
        return default
    value = str(value).strip()
    if value == "" or value.lower() == "nan":
        return default
    return float(value)


def load_metrics(paths: list[Path]) -> list[dict]:
    rows: list[dict] = []
    for p in paths:
        with p.open(newline="", encoding="utf-8") as f:
            rows.extend(list(csv.DictReader(f)))
    return rows


def load_labels(path: Path) -> dict[str, int]:
    labels: dict[str, int] = {}
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        for rec in reader:
            if not rec or rec[0].startswith("#"):
                continue
            try:
                labels[str(rec[0]).strip()] = int(rec[1])
            except (IndexError, ValueError):
                continue
    return labels


def to_observation(row: dict) -> Observation:
    depth_raw = row.get("depth_range_m", "")
    jump_raw = row.get("jump_speed_mps", "")
    return Observation(
        has_candidate=bool(int(_num(row.get("has_candidate", "0")))),
        aspect=_num(row.get("aspect", "0")),
        area_ratio=_num(row.get("area_ratio", "0")),
        residual_px=_num(row.get("residual_px", "-1")),
        range_m=_num(row.get("range_m", "-1")),
        depth_range_m=None if str(depth_raw).strip() == "" else float(depth_raw),
        tf_ok=bool(int(_num(row.get("tf_ok", "0")))),
        jump_speed_mps=None if str(jump_raw).strip() == "" else float(jump_raw),
    )


SWEEP_SPACE: dict[str, list[float]] = {
    # 每一项的取值范围覆盖"明显过松"到"明显过紧"，推荐值应落在中间而非边界
    "max_aspect": [1.5, 1.8, 2.0, 2.2, 2.5, 2.8, 3.2, 3.6, 4.0],
    "max_residual_px": [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0],
    "min_area_ratio": [0.0005, 0.001, 0.002, 0.003, 0.005, 0.008],
    "max_area_ratio": [0.20, 0.30, 0.40, 0.45, 0.55, 0.70],
    "max_depth_deviation": [0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 1.00],
}


def sweep(
    rows: list[dict],
    base: Thresholds,
    key: str,
    values: list[float],
    labels: dict[str, int] | None,
) -> list[dict]:
    results = []
    for value in values:
        th = replace(base, **{key: value})
        measured = 0
        tp = fp = fn = tn = 0
        for row in rows:
            verdict = evaluate(to_observation(row), th)
            pred = verdict.status == STATUS_MEASURED
            measured += int(pred)

            if labels is None:
                continue
            stamp = str(row.get("stamp_sec", "")).strip()
            if stamp not in labels:
                continue
            truth = labels[stamp] == 1
            if pred and truth:
                tp += 1
            elif pred and not truth:
                fp += 1
            elif (not pred) and truth:
                fn += 1
            else:
                tn += 1

        item = {
            "key": key,
            "value": value,
            "measured_ratio": measured / max(len(rows), 1),
        }
        if labels is not None:
            tpr = tp / max(tp + fn, 1)
            fpr = fp / max(fp + tn, 1)
            precision = tp / max(tp + fp, 1)
            f1 = 2 * precision * tpr / max(precision + tpr, 1e-9)
            item.update(tpr=tpr, fpr=fpr, precision=precision, f1=f1)
        results.append(item)
    return results


def pick_operating_point(results: list[dict], max_fpr: float = 0.02) -> dict | None:
    """在误报率约束下选漏检最少的点。

    为什么优先压误报而不是追求 F1 最大：
      把 MEASURED 判成 INVALID，代价是丢一帧（下一帧还会来）；
      把 INVALID 判成 MEASURED，代价是下游拿到错误坐标并据此行动。
      两者的代价不对称，所以不能用等错误率点。
    """
    feasible = [r for r in results if r.get("fpr", 1.0) <= max_fpr]
    if not feasible:
        return None
    return max(feasible, key=lambda r: r.get("tpr", 0.0))


def main() -> int:
    ap = argparse.ArgumentParser(description="判据阈值扫参")
    ap.add_argument("--metrics", nargs="+", required=True, help="逐帧指标 CSV，可多个")
    ap.add_argument("--labels", default=None, help="人工标注 CSV：stamp_sec,is_valid")
    ap.add_argument("--max-fpr", type=float, default=0.02, help="允许的最大误报率")
    args = ap.parse_args()

    rows = load_metrics([Path(p) for p in args.metrics])
    if not rows:
        print("指标文件为空，先确认 metrics_csv 参数是否生效", file=sys.stderr)
        return 1

    labels = load_labels(Path(args.labels)) if args.labels else None
    base = Thresholds()

    print(f"样本帧数: {len(rows)}")
    if labels is not None:
        matched = sum(1 for r in rows if str(r.get("stamp_sec", "")).strip() in labels)
        print(f"标注匹配帧数: {matched} / {len(rows)}")
        if matched < 0.5 * len(rows):
            print("警告: 标注覆盖率不足 50%，结论不可靠", file=sys.stderr)

    recommended: dict[str, dict] = {}
    for key, values in SWEEP_SPACE.items():
        results = sweep(rows, base, key, values, labels)
        print(f"\n## {key}\n")
        if labels is None:
            print("| 阈值 | 判定通过率 |")
            print("|---|---|")
            for r in results:
                print(f"| {r['value']} | {r['measured_ratio'] * 100:.1f}% |")
        else:
            print("| 阈值 | TPR | FPR | Precision | F1 |")
            print("|---|---|---|---|---|")
            for r in results:
                print(
                    f"| {r['value']} | {r['tpr'] * 100:.1f}% | {r['fpr'] * 100:.2f}% "
                    f"| {r['precision'] * 100:.1f}% | {r['f1']:.3f} |"
                )
            best = pick_operating_point(results, args.max_fpr)
            if best:
                recommended[key] = best
                print(
                    f"\n推荐工作点: {key} = {best['value']} "
                    f"(TPR {best['tpr'] * 100:.1f}%, FPR {best['fpr'] * 100:.2f}%)"
                )

    if recommended:
        print("\n## 写入 config/params_phone.yaml 的推荐值\n")
        for key, best in recommended.items():
            print(f"{key}: {best['value']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
