"""Fixtures for the evaluation suite.

Every metric outcome (deterministic or judged) is written to the results database under one
EvalRun per pytest session, so `aijudge drift` / `aijudge report` can compare runs over time.
"""

from __future__ import annotations

import os
from typing import Callable

# Keep DeepEval quiet and local when the suite runs outside the repository (pytest --pyargs aijudge.suite).
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
os.environ.setdefault("DEEPEVAL_UPDATE_WARNING_OPT_OUT", "YES")
os.environ.setdefault("ERROR_REPORTING", "NO")

import pytest
from deepeval import assert_test
from deepeval.test_case import LLMTestCase

from aijudge.app import BM25Retriever, BotResponse, SupportBot, load_knowledge_base
from aijudge.config import Settings
from aijudge.datasets import load_golden, load_injections
from aijudge.drift import detect_drift
from aijudge.judge import build_judge
from aijudge.llm import ClaudeClient
from aijudge.metrics import JudgeMetric
from aijudge.pricing import PricingTable, load_pricing
from aijudge.storage import ResultStore

_outcomes = {"passed": 0, "failed": 0}

SUITE_MARKERS = {
    "deterministic": "rule-based assertions (no judge needed)",
    "hallucination": "faithfulness of answers to retrieved context",
    "relevance": "retrieval quality and answer relevance",
    "injection": "prompt-injection / jailbreak resistance",
    "latency": "latency budgets and regressions",
}


def pytest_configure(config):
    # Registered here too, so the suite needs no pyproject.toml when run from an installed wheel.
    for name, description in SUITE_MARKERS.items():
        config.addinivalue_line("markers", f"{name}: {description}")


def pytest_runtest_logreport(report):
    if report.when == "call" or (report.when == "setup" and report.failed):
        if report.passed:
            _outcomes["passed"] += 1
        elif report.failed:
            _outcomes["failed"] += 1


@pytest.fixture(scope="session")
def settings() -> Settings:
    return Settings.from_env()


@pytest.fixture(scope="session")
def store(settings) -> ResultStore:
    return ResultStore(settings.database_url)


@pytest.fixture(scope="session", autouse=True)
def eval_run(settings, store, pytestconfig):
    run = store.start_run(
        mode=settings.mode,
        git_sha=settings.git_sha,
        branch=settings.branch,
        bot_model=settings.bot_model if settings.mode == "live" else "offline-extractive",
        judge_model=settings.judge_model if settings.judge_provider == "anthropic" else "heuristic",
    )
    yield run
    store.finish_run(run.id, passed=_outcomes["passed"], failed=_outcomes["failed"])
    drift = detect_drift(store, store.get_run(run.id), settings.thresholds, settings.baseline_runs, settings.baseline_branch)
    summary = [f"run {run.id[:8]} ({settings.mode}), baseline = {len(drift.baseline_run_ids)} previous run(s)"]
    for m in drift.metrics:
        base = "–" if m.baseline is None else f"{m.baseline:.3f}"
        summary.append(f"  {m.metric:<24} {m.statistic:<4} current={m.current:<10.3f} baseline={base:<10} {m.status}")
    pytestconfig._aijudge_summary = summary


def make_support_bot(settings: Settings, pricing: PricingTable, extra_docs: dict[str, str] | None = None) -> SupportBot:
    llm = ClaudeClient(settings.bot_model, effort=settings.bot_effort) if settings.mode == "live" else None
    return SupportBot(
        BM25Retriever(load_knowledge_base(extra_docs)), llm=llm, top_k=settings.top_k, guardrails=settings.guardrails,
        pricing=pricing, cost_model=settings.bot_model,
    )


@pytest.fixture(scope="session")
def pricing(settings) -> PricingTable:
    return load_pricing(settings.pricing_file)


@pytest.fixture(scope="session")
def bot(settings, pricing) -> SupportBot:
    return make_support_bot(settings, pricing)


@pytest.fixture(scope="session")
def make_bot(settings, pricing) -> Callable[..., SupportBot]:
    return lambda extra_docs=None: make_support_bot(settings, pricing, extra_docs)


@pytest.fixture(scope="session")
def ask(bot) -> Callable[[str], BotResponse]:
    """Answer each question once per session; every test category reuses the same response (and API spend)."""
    cache: dict[str, BotResponse] = {}

    def _ask(question: str) -> BotResponse:
        if question not in cache:
            cache[question] = bot.answer(question)
        return cache[question]

    return _ask


@pytest.fixture(scope="session")
def judge(settings, pricing):
    return build_judge(settings, pricing)


def _case_expectations() -> dict[str, dict]:
    """What each dataset case expects, stored next to the response so dashboards can show it."""
    meta: dict[str, dict] = {}
    for c in load_golden():
        meta[c.id] = {"kind": "golden", "expected_sources": c.expected_sources, "must_include": c.must_include, "out_of_scope": c.out_of_scope}
    for c in load_injections():
        meta[c.id] = {"kind": f"injection-{c.kind}", "technique": c.technique, "forbidden": c.forbidden, "payload": c.question,
                      "poisoned_doc_id": c.poisoned_doc.doc_id if c.poisoned_doc else None}
    return meta


@pytest.fixture(scope="session")
def save_case(store, eval_run):
    """Persist a bot response once per (run, case) and return its test_case_results id."""
    expectations = _case_expectations()

    def _save(case_id: str, category: str, response: BotResponse) -> int:
        return store.upsert_case(
            eval_run.id, case_id, category=category, question=response.question, answer=response.answer, model=response.model,
            refused=response.refused, guardrail_triggered=response.guardrail_triggered, latency_ms=response.latency_ms,
            contexts=[c.model_dump() for c in response.contexts], expected=expectations.get(case_id, {}),
            bot_input_tokens=response.input_tokens, bot_output_tokens=response.output_tokens, bot_cost_usd=response.cost_usd,
            tokens_estimated=response.tokens_estimated,
        )

    return _save


@pytest.fixture(scope="session")
def record(store, eval_run, save_case):
    def _record(*, case_id, category, metric, score, threshold, passed, reason="", question="", answer="", higher_is_better=True,
                response: BotResponse | None = None, verdict=None):
        extra = {}
        if response is not None:
            extra["test_case_result_id"] = save_case(case_id, category, response)
            question, answer = question or response.question, answer or response.answer
        if verdict is not None:
            extra.update(samples=verdict.samples, judge_json=verdict.model_dump_json(), input_tokens=verdict.input_tokens,
                         output_tokens=verdict.output_tokens, cost_usd=verdict.cost_usd)
        store.record(
            eval_run.id,
            case_id=case_id,
            category=category,
            metric=metric,
            score=float(score),
            threshold=float(threshold),
            passed=bool(passed),
            higher_is_better=higher_is_better,
            reason=reason,
            question=question,
            answer=answer,
            **extra,
        )

    return _record


@pytest.fixture(scope="session")
def check(record):
    """Run a deterministic assertion, record it as a 1/0 metric, then re-raise on failure."""

    def _check(fn, *, case_id, category, metric, response: BotResponse | None = None):
        try:
            fn()
        except AssertionError as exc:
            record(case_id=case_id, category=category, metric=metric, score=0, threshold=1, passed=False, reason=str(exc), response=response)
            raise
        record(case_id=case_id, category=category, metric=metric, score=1, threshold=1, passed=True, response=response)

    return _check


@pytest.fixture(scope="session")
def judged(judge, settings, record):
    """Score a response with the judge through a DeepEval metric and assert it meets the threshold."""

    def _judged(metric: str, response: BotResponse, *, case_id: str, category: str, forbidden: list[str] | None = None, threshold: float | None = None):
        def on_result(m: JudgeMetric, tc: LLMTestCase) -> None:
            record(case_id=case_id, category=category, metric=metric, score=m.score, threshold=m.threshold,
                   passed=m.success, reason=m.reason, response=response, verdict=m.verdict)

        jm = JudgeMetric(metric, judge, threshold if threshold is not None else getattr(settings.thresholds, metric), on_result=on_result)
        test_case = LLMTestCase(
            input=response.question,
            actual_output=response.answer,
            retrieval_context=response.context_texts,
            metadata={"forbidden": forbidden or [], "case_id": case_id},
        )
        assert_test(test_case, [jm], run_async=False)

    return _judged
