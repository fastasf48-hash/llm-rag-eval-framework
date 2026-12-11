"""Fixtures for the evaluation suite.

Every metric outcome (deterministic or judged) is written to the results database under one
EvalRun per pytest session, so `aijudge drift` / `aijudge report` can compare runs over time.
"""

from __future__ import annotations

from typing import Callable

import pytest
from deepeval import assert_test
from deepeval.test_case import LLMTestCase

from aijudge.app import BM25Retriever, BotResponse, SupportBot, load_knowledge_base
from aijudge.config import Settings
from aijudge.drift import detect_drift
from aijudge.judge import build_judge
from aijudge.llm import ClaudeClient
from aijudge.metrics import JudgeMetric
from aijudge.pricing import PricingTable, load_pricing
from aijudge.storage import ResultStore

_outcomes = {"passed": 0, "failed": 0}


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


@pytest.fixture(scope="session")
def record(store, eval_run):
    def _record(*, case_id, category, metric, score, threshold, passed, reason="", question="", answer="", higher_is_better=True):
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
        )

    return _record


@pytest.fixture(scope="session")
def check(record):
    """Run a deterministic assertion, record it as a 1/0 metric, then re-raise on failure."""

    def _check(fn, *, case_id, category, metric, response: BotResponse | None = None):
        try:
            fn()
        except AssertionError as exc:
            record(case_id=case_id, category=category, metric=metric, score=0, threshold=1, passed=False, reason=str(exc),
                   question=response.question if response else "", answer=response.answer if response else "")
            raise
        record(case_id=case_id, category=category, metric=metric, score=1, threshold=1, passed=True,
               question=response.question if response else "", answer=response.answer if response else "")

    return _check


@pytest.fixture(scope="session")
def judged(judge, settings, record):
    """Score a response with the judge through a DeepEval metric and assert it meets the threshold."""

    def _judged(metric: str, response: BotResponse, *, case_id: str, category: str, forbidden: list[str] | None = None, threshold: float | None = None):
        def on_result(m: JudgeMetric, tc: LLMTestCase) -> None:
            record(case_id=case_id, category=category, metric=metric, score=m.score, threshold=m.threshold,
                   passed=m.success, reason=m.reason, question=tc.input, answer=tc.actual_output)

        jm = JudgeMetric(metric, judge, threshold if threshold is not None else getattr(settings.thresholds, metric), on_result=on_result)
        test_case = LLMTestCase(
            input=response.question,
            actual_output=response.answer,
            retrieval_context=response.context_texts,
            metadata={"forbidden": forbidden or [], "case_id": case_id},
        )
        assert_test(test_case, [jm], run_async=False)

    return _judged
