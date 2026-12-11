"""Compare a run's metrics with a baseline built from previous runs."""

from __future__ import annotations

import statistics
from typing import Literal

from pydantic import BaseModel

from aijudge.config import Thresholds
from aijudge.storage import EvalRun, ResultStore

Status = Literal["regressed", "improved", "stable", "new"]

RUN_COST_METRIC = "run_cost_usd"


class MetricDrift(BaseModel):
    metric: str
    statistic: Literal["mean", "p95", "total"]
    current: float
    baseline: float | None
    delta: float | None
    status: Status
    pass_rate: float


class DriftReport(BaseModel):
    run_id: str
    baseline_run_ids: list[str]
    metrics: list[MetricDrift]

    @property
    def regressions(self) -> list[MetricDrift]:
        return [m for m in self.metrics if m.status == "regressed"]


def compare(current: dict[str, dict], baselines: list[dict[str, dict]], thresholds: Thresholds) -> list[MetricDrift]:
    """Pure comparison logic, separated from storage so it is easy to unit-test."""
    drifts = []
    for metric, stats in current.items():
        if "total" in stats:  # run-level totals such as cost: relative change vs. the baseline median
            drifts.append(_compare_total(metric, stats, baselines, thresholds.drift_cost_increase))
            continue
        higher_is_better = bool(stats["higher_is_better"])
        statistic = "mean" if higher_is_better else "p95"
        value = stats[statistic]
        history = [b[metric][statistic] for b in baselines if metric in b]
        if not history:
            drifts.append(MetricDrift(metric=metric, statistic=statistic, current=value, baseline=None, delta=None, status="new", pass_rate=stats["pass_rate"]))
            continue
        base = statistics.median(history)
        delta = value - base
        if higher_is_better:
            status = "regressed" if delta < -thresholds.drift_score_drop else "improved" if delta > thresholds.drift_score_drop else "stable"
        else:
            relative = delta / base if base else 0.0
            significant = abs(delta) >= thresholds.drift_latency_min_ms
            if significant and relative > thresholds.drift_latency_increase:
                status = "regressed"
            elif significant and relative < -thresholds.drift_latency_increase:
                status = "improved"
            else:
                status = "stable"
        drifts.append(MetricDrift(metric=metric, statistic=statistic, current=value, baseline=base, delta=delta, status=status, pass_rate=stats["pass_rate"]))
    return drifts


def _compare_total(metric: str, stats: dict, baselines: list[dict[str, dict]], max_increase: float) -> MetricDrift:
    value = stats["total"]
    history = [b[metric]["total"] for b in baselines if metric in b and b[metric].get("total") is not None]
    if not history:
        return MetricDrift(metric=metric, statistic="total", current=value, baseline=None, delta=None, status="new", pass_rate=stats["pass_rate"])
    base = statistics.median(history)
    delta = value - base
    relative = delta / base if base else (float("inf") if delta > 0 else 0.0)
    status: Status = "regressed" if relative > max_increase else "improved" if relative < -max_increase else "stable"
    return MetricDrift(metric=metric, statistic="total", current=value, baseline=base, delta=delta, status=status, pass_rate=stats["pass_rate"])


def run_summary(store: ResultStore, run: EvalRun) -> dict[str, dict]:
    """Per-metric aggregates plus run-level totals (cost) for one run."""
    summary = store.metric_summary(run.id)
    if run.total_cost_usd is not None:
        summary[RUN_COST_METRIC] = {"total": run.total_cost_usd, "pass_rate": 1.0, "higher_is_better": False}
    return summary


def detect_drift(store: ResultStore, run: EvalRun, thresholds: Thresholds, baseline_runs: int = 5, branch: str | None = None) -> DriftReport:
    previous = store.previous_runs(run, limit=baseline_runs, branch=branch)
    metrics = compare(run_summary(store, run), [run_summary(store, p) for p in previous], thresholds)
    return DriftReport(run_id=run.id, baseline_run_ids=[p.id for p in previous], metrics=metrics)
