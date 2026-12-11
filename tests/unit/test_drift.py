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


def cost(total):
    return {"run_cost_usd": {"total": total, "pass_rate": 1.0, "higher_is_better": False}}


def test_cost_increase_over_25_percent_of_median_regresses():
    [d] = compare(cost(0.14), [cost(0.10), cost(0.11), cost(0.10), cost(0.50), cost(0.09)], Thresholds())
    assert d.statistic == "total" and d.baseline == 0.10 and d.status == "regressed"


def test_cost_within_tolerance_is_stable_and_large_drop_is_improvement():
    history = [cost(0.10)] * 5
    assert compare(cost(0.12), history, Thresholds())[0].status == "stable"
    assert compare(cost(0.05), history, Thresholds())[0].status == "improved"


def test_cost_without_history_is_new_and_old_runs_without_cost_are_ignored():
    assert compare(cost(0.10), [{}], Thresholds())[0].status == "new"


def test_detect_drift_flags_cost_regression_end_to_end(tmp_path):
    from aijudge.drift import detect_drift
    from aijudge.report import render_markdown
    from aijudge.storage import ResultStore

    store = ResultStore(f"sqlite:///{tmp_path / 'r.db'}")
    for bot_cost in (0.10, 0.10, 0.10, 0.10, 0.10, 0.20):
        run = store.start_run(mode="offline", git_sha="a", branch="main", bot_model="b", judge_model="j")
        cid = store.upsert_case(run.id, "c1", category="x", bot_cost_usd=bot_cost)
        store.record(run.id, case_id="c1", category="x", metric="faithfulness", score=1.0, threshold=0.75, passed=True, test_case_result_id=cid)
        store.finish_run(run.id, passed=1, failed=0)
    latest = store.latest_run()
    report = detect_drift(store, latest, Thresholds())
    assert [m.metric for m in report.regressions] == ["run_cost_usd"]
    markdown = render_markdown(store, latest, report)
    assert "**Total cost** $0.2000" in markdown and "| run_cost_usd | total | $0.2000 | $0.1000 | +$0.1000 |" in markdown
