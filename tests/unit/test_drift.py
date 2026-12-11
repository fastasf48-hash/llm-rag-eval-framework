import pytest

from aijudge.config import Thresholds
from aijudge.drift import compare

pytestmark = pytest.mark.unit


def stats(mean=1.0, p95=100.0, higher=True, pass_rate=1.0):
    return {"mean": mean, "p95": p95, "pass_rate": pass_rate, "higher_is_better": higher}


def test_first_run_is_new():
    [d] = compare({"faithfulness": stats(0.9)}, [], Thresholds())
    assert d.status == "new" and d.baseline is None


def test_score_drop_beyond_tolerance_regresses():
    [d] = compare({"faithfulness": stats(0.80)}, [{"faithfulness": stats(0.92)}, {"faithfulness": stats(0.90)}], Thresholds())
    assert d.status == "regressed" and d.delta == pytest.approx(-0.11)


def test_small_score_wobble_is_stable():
    [d] = compare({"faithfulness": stats(0.88)}, [{"faithfulness": stats(0.90)}], Thresholds())
    assert d.status == "stable"


def test_baseline_uses_median_so_one_outlier_run_does_not_mask_regression():
    history = [{"m": stats(0.95)}, {"m": stats(0.94)}, {"m": stats(0.20)}]
    [d] = compare({"m": stats(0.85)}, history, Thresholds())
    assert d.baseline == 0.94 and d.status == "regressed"


def test_latency_regression_is_relative_and_uses_p95():
    [d] = compare({"latency_ms": stats(p95=2000, higher=False)}, [{"latency_ms": stats(p95=1200, higher=False)}], Thresholds())
    assert d.statistic == "p95" and d.status == "regressed"


def test_latency_noise_on_tiny_values_is_ignored():
    [d] = compare({"latency_ms": stats(p95=0.4, higher=False)}, [{"latency_ms": stats(p95=0.1, higher=False)}], Thresholds())
    assert d.status == "stable"


def test_latency_improvement():
    [d] = compare({"latency_ms": stats(p95=500, higher=False)}, [{"latency_ms": stats(p95=1500, higher=False)}], Thresholds())
    assert d.status == "improved"
