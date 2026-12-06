"""三态判定的边界值测试。

为什么单独为一个纯函数模块写测试：
  判据一旦写错，系统会在"看不见目标"时仍然输出 MEASURED，而这种缺陷
  在正常回放里几乎不会暴露——只有边界输入才触发。用测试锁住边界，
  比在演示前靠肉眼检查可靠得多。

运行：colcon test --packages-select basket_perception
   或：python -m pytest src/basket_perception/test/test_status.py -v
"""

import math

import pytest

from basket_perception.status import (
    STATUS_INVALID,
    STATUS_MEASURED,
    Observation,
    Thresholds,
    evaluate,
)


@pytest.fixture()
def th() -> Thresholds:
    return Thresholds()


def _good_obs(**overrides) -> Observation:
    """一份各项指标都健康的观测，供各用例在此基础上做单点破坏。"""
    base = dict(
        has_candidate=True,
        aspect=1.25,
        area_ratio=0.03,
        residual_px=1.2,
        range_m=2.5,
        depth_range_m=2.55,
        tf_ok=True,
    )
    base.update(overrides)
    return Observation(**base)


def test_healthy_observation_is_measured(th):
    verdict = evaluate(_good_obs(), th)
    assert verdict.status == STATUS_MEASURED
    assert verdict.reason == "ok"
    assert 0.0 < verdict.confidence <= 1.0


def test_missing_tf_forces_invalid(th):
    """TF 查不到时必须判无效，而不是照常输出相机系下的坐标。

    这是最容易被忽略的失效模式：位置数值看起来完全正常，但它表达在
    相机坐标系里，一旦相机姿态变化就完全错误。
    """
    verdict = evaluate(_good_obs(tf_ok=False), th)
    assert verdict.status == STATUS_INVALID
    assert "tf_unavailable" in verdict.reason


def test_no_candidate_forces_invalid(th):
    verdict = evaluate(_good_obs(has_candidate=False), th)
    assert verdict.status == STATUS_INVALID
    assert "no_candidate" in verdict.reason


def test_aspect_above_limit_forces_invalid(th):
    verdict = evaluate(_good_obs(aspect=th.max_aspect + 0.1), th)
    assert verdict.status == STATUS_INVALID
    assert "aspect_degenerate" in verdict.reason


def test_range_below_spec_forces_invalid(th):
    verdict = evaluate(_good_obs(range_m=th.min_range_m - 0.05, depth_range_m=None), th)
    assert verdict.status == STATUS_INVALID
    assert "range_out_of_spec" in verdict.reason


def test_range_above_spec_forces_invalid(th):
    verdict = evaluate(_good_obs(range_m=th.max_range_m + 0.5, depth_range_m=None), th)
    assert verdict.status == STATUS_INVALID
    assert "range_out_of_spec" in verdict.reason


def test_area_too_small_forces_invalid(th):
    verdict = evaluate(_good_obs(area_ratio=th.min_area_ratio * 0.5), th)
    assert verdict.status == STATUS_INVALID
    assert "area_out_of_band" in verdict.reason


def test_residual_above_limit_forces_invalid(th):
    verdict = evaluate(_good_obs(residual_px=th.max_residual_px + 1.0), th)
    assert verdict.status == STATUS_INVALID
    assert "residual_high" in verdict.reason


def test_depth_inconsistency_forces_invalid(th):
    verdict = evaluate(_good_obs(depth_range_m=5.0), th)  # PnP 3.0 m vs 深度 5.0 m
    assert verdict.status == STATUS_INVALID
    assert "depth_inconsistent" in verdict.reason


def test_missing_depth_is_not_penalized(th):
    """结构光在细圆管上常有空洞。缺深度不代表算错，不能因此判无效。"""
    verdict = evaluate(_good_obs(depth_range_m=None), th)
    assert verdict.status == STATUS_MEASURED


def test_confidence_degrades_monotonically_with_aspect(th):
    """置信度必须随指标恶化单调下降，否则"置信度"只是装饰。"""
    confidences = [
        evaluate(_good_obs(aspect=a), th).confidence
        for a in (1.0, 1.5, 2.0, 2.5, 3.0)
    ]
    assert all(
        later <= earlier + 1e-6
        for earlier, later in zip(confidences, confidences[1:])
    ), f"置信度未单调下降: {confidences}"


def test_jump_check_disabled_by_default(th):
    """默认关闭跳变判据：手持快速甩动会超过 4 m/s，属于正常运动而非失效。"""
    assert th.enable_jump_check is False
    verdict = evaluate(_good_obs(jump_speed_mps=10.0), th)
    assert verdict.status == STATUS_MEASURED


def test_jump_check_catches_teleport_when_enabled():
    th = Thresholds(enable_jump_check=True, max_jump_speed_mps=4.0)
    verdict = evaluate(_good_obs(jump_speed_mps=12.0), th)
    assert verdict.status == STATUS_INVALID
    assert "temporal_jump" in verdict.reason


def test_reason_has_no_nan_text(th):
    """reason 会直接显示在 RViz 与录屏里，出现 nan 会显得系统不可靠。"""
    for obs in (
        _good_obs(range_m=0.1, depth_range_m=None),
        _good_obs(aspect=9.0),
        _good_obs(tf_ok=False),
    ):
        reason = evaluate(obs, th).reason
        assert "nan" not in reason.lower()
        assert not math.isnan(len(reason))
