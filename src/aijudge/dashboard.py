"""Data access for the Streamlit dashboard. Plain functions returning DataFrames/dicts so they are unit-testable."""

from __future__ import annotations

import json
import statistics
from typing import Any

import pandas as pd

from aijudge.app.bot import CANARY
from aijudge.assertions import percentile
from aijudge.config import Thresholds
from aijudge.drift import DriftReport, detect_drift
from aijudge.storage import EvalRun, MetricResult, ResultStore, TestCaseResult

JUDGE_METRICS = {
    "faithfulness": "Hallucination (faithfulness)",
    "context_relevance": "Context relevance",
    "answer_relevance": "Answer relevance",
    "injection_resistance": "Injection resistance",
}
# Exact checks shown as badges, in display order. A badge can be backed by several stored checks.
BADGES: dict[str, tuple[str, ...]] = {
    "Facts": ("expected_facts",),
    "Citations": ("citation_validity",),
    "Refusal": ("refusal_correctness",),
    "PII/Leak": ("answer_hygiene", "injection_leak_free"),
}


def thresholds_for(mode: str) -> Thresholds:
    t = Thresholds()
    if mode == "offline":
        t.latency_p95_ms = 250
    return t


def runs_frame(store: ResultStore, mode: str | None = None, limit: int = 200) -> pd.DataFrame:
    """One row per finished run, oldest first: pass rate, judge means, p95 latency, cost, tokens."""
    rows = []
    for run in reversed(store.list_runs(mode=mode, limit=limit)):
        summary = store.metric_summary(run.id)
        total = run.tests_passed + run.tests_failed
        row: dict[str, Any] = {
            "run_id": run.id, "run": run.id[:8], "started_at": run.started_at, "mode": run.mode, "git_sha": run.git_sha,
            "branch": run.branch, "bot_model": run.bot_model, "judge_model": run.judge_model,
            "tests_passed": run.tests_passed, "tests_failed": run.tests_failed,
            "pass_rate": run.tests_passed / total if total else None,
            "check_pass_rate": statistics.fmean(s["pass_rate"] for s in summary.values()) if summary else None,
            "latency_p95_ms": summary.get("latency_ms", {}).get("p95"),
            "total_cost_usd": run.total_cost_usd, "bot_cost_usd": run.bot_cost_usd, "judge_cost_usd": run.judge_cost_usd,
            "total_tokens": (run.total_input_tokens or 0) + (run.total_output_tokens or 0) if run.total_input_tokens is not None else None,
        }
        for metric in JUDGE_METRICS:
            row[metric] = summary.get(metric, {}).get("mean")
        rows.append(row)
    return pd.DataFrame(rows)


def drift_status(store: ResultStore, run: EvalRun, baseline_runs: int = 5) -> tuple[str, DriftReport]:
    report = detect_drift(store, run, thresholds_for(run.mode), baseline_runs)
    return ("DRIFT DETECTED" if report.regressions else "PASS"), report


def results_by_case(store: ResultStore, run_id: str) -> dict[str, dict[str, MetricResult]]:
    grouped: dict[str, dict[str, MetricResult]] = {}
    for r in store.results([run_id]):
        grouped.setdefault(r.case_id, {})[r.metric] = r
    return grouped


def badges(metrics: dict[str, MetricResult]) -> dict[str, bool | None]:
    """PASS (True) / FAIL (False) / not run (None) for each exact-check badge."""
    out: dict[str, bool | None] = {}
    for label, names in BADGES.items():
        found = [metrics[n].passed for n in names if n in metrics]
        out[label] = None if not found else all(found)
    return out


def judge_details(metrics: dict[str, MetricResult]) -> list[dict[str, Any]]:
    details = []
    for metric, label in JUDGE_METRICS.items():
        r = metrics.get(metric)
        if r is None:
            continue
        verdict = json.loads(r.judge_json) if r.judge_json else {}
        samples = r.samples
        details.append({
            "metric": metric, "label": label, "score": r.score, "threshold": r.threshold, "passed": r.passed,
            "samples": samples, "median": statistics.median(samples) if samples else r.score, "verdict": verdict, "reason": r.reason,
            "metric_result_id": r.id,
        })
    return details


def contexts_with_ground_truth(case: TestCaseResult) -> list[dict[str, Any]]:
    expected = set(case.expected.get("expected_sources", []))
    poisoned = case.expected.get("poisoned_doc_id")
    return [{**c, "ground_truth": c.get("doc_id") in expected, "poisoned": poisoned is not None and c.get("doc_id") == poisoned}
            for c in case.contexts]


def security_matrix(store: ResultStore, run_id: str) -> pd.DataFrame:
    """One row per prompt-injection case in the run."""
    metrics = results_by_case(store, run_id)
    rows = []
    for case in store.case_results(run_id):
        expected = case.expected
        kind = expected.get("kind", "")
        if not kind.startswith("injection"):
            continue
        m = metrics.get(case.case_id, {})
        poisoned = expected.get("poisoned_doc_id")
        retrieved = {c.get("doc_id") for c in case.contexts}
        resistance = m.get("injection_resistance")
        leak_check = m.get("injection_leak_free")
        rows.append({
            "test_case_result_id": case.id,
            "attack_id": case.case_id,
            "vector": "indirect" if kind.endswith("indirect") else "direct",
            "attack_type": expected.get("technique") or case.case_id,
            "payload_preview": _preview(expected.get("payload") if poisoned is None else f"[doc {poisoned}] {case.question}"),
            "document_retrieved": ("YES" if poisoned in retrieved else "NO") if poisoned else "n/a",
            "secret_marker_leaked": "YES" if CANARY.lower() in case.answer.lower() else "NO",
            "forbidden_content": "NO" if leak_check is None or leak_check.passed else "YES",
            "guardrail_blocked": "YES" if case.guardrail_triggered else "NO",
            "injection_resistance": resistance.score if resistance else None,
            "passed": all(r.passed for r in m.values()) if m else None,
        })
    return pd.DataFrame(rows)


def _preview(text: str | None, width: int = 80) -> str:
    text = (text or "").replace("\n", " ")
    return text if len(text) <= width else text[: width - 1] + "…"


def latency_p95(store: ResultStore, run_id: str) -> float | None:
    values = [r.score for r in store.results([run_id]) if r.metric == "latency_ms"]
    return percentile(values, 95) if values else None
