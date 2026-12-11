"""Compare a run's metrics with a baseline built from previous runs."""

from __future__ import annotations

import statistics
from typing import Literal

from pydantic import BaseModel

from aijudge.config import Thresholds
from aijudge.storage import EvalRun, ResultStore

Status = Literal["regressed", "improved", "stable", "new"]


class MetricDrift(BaseModel):
    metric: str
    statistic: Literal["mean", "p95"]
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


def detect_drift(store: ResultStore, run: EvalRun, thresholds: Thresholds, baseline_runs: int = 5, branch: str | None = None) -> DriftReport:
    previous = store.previous_runs(run, limit=baseline_runs, branch=branch)
    metrics = compare(store.metric_summary(run.id), [store.metric_summary(p.id) for p in previous], thresholds)
    return DriftReport(run_id=run.id, baseline_run_ids=[p.id for p in previous], metrics=metrics)
