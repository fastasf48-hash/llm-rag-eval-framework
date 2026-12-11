"""DeepEval metrics backed by our judge, so tests can use ``deepeval.assert_test``."""

from __future__ import annotations

from typing import Callable

from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase

from aijudge.judge import Judge, JudgeInput, JudgeVerdict

ResultHook = Callable[["JudgeMetric", LLMTestCase], None]


class JudgeMetric(BaseMetric):
    """A DeepEval metric that delegates scoring to a ``Judge`` for one rubric."""

    def __init__(self, metric: str, judge: Judge, threshold: float, on_result: ResultHook | None = None) -> None:
        self.metric = metric
        self.judge = judge
        self.threshold = threshold
        self.on_result = on_result
        self.async_mode = False
        self.include_reason = True
        self.evaluation_model = judge.name
        self.verdict: JudgeVerdict | None = None

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        item = JudgeInput(
            question=test_case.input,
            answer=test_case.actual_output or "",
            contexts=list(test_case.retrieval_context or []),
            forbidden=list((test_case.metadata or {}).get("forbidden", [])),
        )
        self.verdict = self.judge.evaluate(self.metric, item)
        self.score = self.verdict.score
        self.success = self.score >= self.threshold
        issues = f" Issues: {'; '.join(self.verdict.issues)}" if self.verdict.issues else ""
        self.reason = f"[{self.verdict.judge}] {self.verdict.reasoning}{issues}"
        if self.on_result:
            self.on_result(self, test_case)
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case, *args, **kwargs)

    def is_successful(self) -> bool:
        return bool(self.success)

    @property
    def __name__(self) -> str:  # DeepEval uses this as the metric's display name
        return self.metric

    def __deepcopy__(self, memo):  # DeepEval copies metrics; keep the shared judge / hook
        clone = JudgeMetric(self.metric, self.judge, self.threshold, self.on_result)
        memo[id(self)] = clone
        return clone
