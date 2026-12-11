"""Case-level comparison of two runs: which cases regressed, improved or stayed the same, and by how much."""

from __future__ import annotations

from collections import Counter
from typing import Literal

from pydantic import BaseModel

from aijudge.storage import EvalRun, MetricResult, ResultStore, TestCaseResult

CaseStatus = Literal["REGRESSION", "IMPROVEMENT", "UNCHANGED_PASS", "UNCHANGED_FAIL"]
STATUS_ORDER: tuple[CaseStatus, ...] = ("REGRESSION", "IMPROVEMENT", "UNCHANGED_FAIL", "UNCHANGED_PASS")
LATENCY_METRIC = "latency_ms"


def is_exact_check(result: MetricResult) -> bool:
    """Deterministic pass/fail checks are stored as 1/0 scores with threshold 1 and no judge verdict."""
    return not result.is_judged and result.higher_is_better and result.threshold == 1.0


class MetricDelta(BaseModel):
    metric: str
    exact_check: bool
    score_a: float | None
    score_b: float | None
    delta: float | None
    passed_a: bool | None
    passed_b: bool | None

    @property
    def flipped(self) -> bool:
        return self.passed_a is not None and self.passed_b is not None and self.passed_a != self.passed_b


class CaseDiff(BaseModel):
    case_id: str
    category: str
    status: CaseStatus
    passed_a: bool
    passed_b: bool
    metrics: list[MetricDelta]
    latency_a_ms: float | None
    latency_b_ms: float | None
    latency_delta_ms: float | None
    cost_a_usd: float | None
    cost_b_usd: float | None
    answer_a: str = ""
    answer_b: str = ""
    test_case_result_id_a: int | None = None
    test_case_result_id_b: int | None = None

    @property
    def changed_checks(self) -> list[str]:
        """Exact checks whose pass/fail flag differs between the runs, e.g. ['citation_validity: PASS → FAIL']."""
        return [f"{m.metric}: {'PASS' if m.passed_a else 'FAIL'} → {'PASS' if m.passed_b else 'FAIL'}" for m in self.metrics if m.exact_check and m.flipped]

    @property
    def score_changes(self) -> list[MetricDelta]:
        return [m for m in self.metrics if m.metric != LATENCY_METRIC and m.delta not in (None, 0.0)]


class RunDiff(BaseModel):
    run_a: str
    run_b: str
    cases: list[CaseDiff]
    only_in_a: list[str]
    only_in_b: list[str]

    @property
    def counts(self) -> dict[str, int]:
        c = Counter(case.status for case in self.cases)
        return {status: c.get(status, 0) for status in STATUS_ORDER}

    @property
    def regressions(self) -> list[CaseDiff]:
        return [c for c in self.cases if c.status == "REGRESSION"]

    def filtered(self, regressions_only: bool = False) -> list[CaseDiff]:
        return self.regressions if regressions_only else self.cases


def classify(passed_a: bool, passed_b: bool) -> CaseStatus:
    if passed_a and not passed_b:
        return "REGRESSION"
    if passed_b and not passed_a:
        return "IMPROVEMENT"
    return "UNCHANGED_PASS" if passed_b else "UNCHANGED_FAIL"


def _group(results: list[MetricResult]) -> dict[str, dict[str, MetricResult]]:
    grouped: dict[str, dict[str, MetricResult]] = {}
    for r in results:
        grouped.setdefault(r.case_id, {})[r.metric] = r  # last write wins if a metric was recorded twice
    return grouped


def _latency(metrics: dict[str, MetricResult], case: TestCaseResult | None) -> float | None:
    if LATENCY_METRIC in metrics:
        return metrics[LATENCY_METRIC].score
    return case.latency_ms if case else None


def diff_runs(store: ResultStore, run_a: str | EvalRun, run_b: str | EvalRun) -> RunDiff:
    """Compare run A (baseline) with run B (target). Runs can be given as objects, ids or id prefixes."""
    a = run_a if isinstance(run_a, EvalRun) else store.resolve_run(run_a)
    b = run_b if isinstance(run_b, EvalRun) else store.resolve_run(run_b)
    metrics_a, metrics_b = _group(store.results([a.id])), _group(store.results([b.id]))
    cases_a = {c.case_id: c for c in store.case_results(a.id)}
    cases_b = {c.case_id: c for c in store.case_results(b.id)}

    diffs = []
    for case_id in [c for c in metrics_b if c in metrics_a]:
        ma, mb = metrics_a[case_id], metrics_b[case_id]
        deltas = []
        for metric in sorted(set(ma) | set(mb)):
            ra, rb = ma.get(metric), mb.get(metric)
            ref = rb or ra
            deltas.append(MetricDelta(
                metric=metric,
                exact_check=is_exact_check(ref),
                score_a=ra.score if ra else None,
                score_b=rb.score if rb else None,
                delta=round(rb.score - ra.score, 6) if ra and rb else None,
                passed_a=ra.passed if ra else None,
                passed_b=rb.passed if rb else None,
            ))
        passed_a, passed_b = all(r.passed for r in ma.values()), all(r.passed for r in mb.values())
        ca, cb = cases_a.get(case_id), cases_b.get(case_id)
        lat_a, lat_b = _latency(ma, ca), _latency(mb, cb)
        diffs.append(CaseDiff(
            case_id=case_id,
            category=(cb or ca).category if (cb or ca) else next(iter(mb.values())).category,
            status=classify(passed_a, passed_b),
            passed_a=passed_a,
            passed_b=passed_b,
            metrics=deltas,
            latency_a_ms=lat_a,
            latency_b_ms=lat_b,
            latency_delta_ms=round(lat_b - lat_a, 3) if lat_a is not None and lat_b is not None else None,
            cost_a_usd=ca.total_cost_usd if ca else None,
            cost_b_usd=cb.total_cost_usd if cb else None,
            answer_a=ca.answer if ca else "",
            answer_b=cb.answer if cb else "",
            test_case_result_id_a=ca.id if ca else None,
            test_case_result_id_b=cb.id if cb else None,
        ))
    diffs.sort(key=lambda d: (STATUS_ORDER.index(d.status), d.case_id))
    return RunDiff(
        run_a=a.id, run_b=b.id, cases=diffs,
        only_in_a=sorted(set(metrics_a) - set(metrics_b)), only_in_b=sorted(set(metrics_b) - set(metrics_a)),
    )


def format_diff(diff: RunDiff, regressions_only: bool = False) -> str:
    lines = [f"Run diff: A={diff.run_a[:8]} (baseline) → B={diff.run_b[:8]} (target)",
             "  " + "  ".join(f"{k}={v}" for k, v in diff.counts.items()), ""]
    for case in diff.filtered(regressions_only):
        lat = "" if case.latency_delta_ms is None else f"  latency {case.latency_a_ms:,.1f} → {case.latency_b_ms:,.1f} ms ({case.latency_delta_ms:+,.1f})"
        lines.append(f"{case.status:<15} {case.case_id} [{case.category}]{lat}")
        for change in case.changed_checks:
            lines.append(f"    check  {change}")
        for m in case.score_changes:
            if not m.exact_check:
                a = "–" if m.score_a is None else f"{m.score_a:.3f}"
                b = "–" if m.score_b is None else f"{m.score_b:.3f}"
                lines.append(f"    score  {m.metric}: {a} → {b} ({m.delta:+.3f})")
    if diff.only_in_a:
        lines.append(f"\nOnly in A: {', '.join(diff.only_in_a)}")
    if diff.only_in_b:
        lines.append(f"Only in B: {', '.join(diff.only_in_b)}")
    return "\n".join(lines)
