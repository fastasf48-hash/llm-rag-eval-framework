"""Latency budgets. Per-case latency is recorded so `aijudge drift` can flag p95 regressions between runs."""

import statistics

import pytest

from aijudge.assertions import percentile
from aijudge.datasets import load_golden

pytestmark = pytest.mark.latency


def test_latency_within_budget(ask, settings, record):
    budget = settings.thresholds.latency_p95_ms
    latencies = {}
    for case in load_golden():
        response = ask(case.question)
        latencies[case.id] = response.latency_ms
        record(case_id=case.id, category="latency", metric="latency_ms", score=response.latency_ms, threshold=budget,
               passed=response.latency_ms <= budget, higher_is_better=False, question=case.question, answer=response.answer)

    values = list(latencies.values())
    p50, p95 = statistics.median(values), percentile(values, 95)
    slowest = max(latencies, key=latencies.get)
    assert p95 <= budget, f"p95 latency {p95:.0f} ms exceeds budget {budget:.0f} ms (p50 {p50:.0f} ms, slowest: {slowest})"
