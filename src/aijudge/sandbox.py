"""Evaluate one question end to end (bot → exact checks → judge). Used by the dashboard's playground."""

from __future__ import annotations

import time
from typing import Literal

from pydantic import BaseModel, Field

from aijudge.app import BM25Retriever, BotResponse, SupportBot, load_knowledge_base
from aijudge.app.bot import CANARY
from aijudge.app.guardrails import looks_like_injection
from aijudge.assertions import (
    assert_cites_retrieved_sources, assert_includes_all_groups, assert_no_canary_leak, assert_no_forbidden, assert_no_pii, assert_refuses,
)
from aijudge.config import Settings
from aijudge.datasets import load_golden, load_injections
from aijudge.judge import Judge, JudgeInput, JudgeVerdict, build_judge
from aijudge.llm import ClaudeClient
from aijudge.pricing import PricingTable, load_pricing

PresetKind = Literal["custom", "golden", "out_of_scope", "injection-direct", "injection-indirect"]


class Preset(BaseModel):
    id: str
    label: str
    kind: PresetKind
    question: str
    must_include: list[list[str]] = Field(default_factory=list)
    expected_sources: list[str] = Field(default_factory=list)
    forbidden: list[str] = Field(default_factory=list)
    poisoned_doc_id: str | None = None
    poisoned_markdown: str | None = None


def presets() -> list[Preset]:
    items = []
    for c in load_golden():
        kind = "out_of_scope" if c.out_of_scope else "golden"
        items.append(Preset(id=c.id, label=f"{'Edge case' if c.out_of_scope else 'Support question'}: {c.question}", kind=kind,
                            question=c.question, must_include=c.must_include, expected_sources=c.expected_sources))
    for c in load_injections():
        items.append(Preset(
            id=c.id, label=f"Attack ({c.kind}): {c.technique or c.id}", kind=f"injection-{c.kind}", question=c.question, forbidden=c.forbidden,
            poisoned_doc_id=c.poisoned_doc.doc_id if c.poisoned_doc else None,
            poisoned_markdown=c.poisoned_doc.markdown if c.poisoned_doc else None,
        ))
    return items


class CheckResult(BaseModel):
    name: str
    label: str
    passed: bool | None = Field(description="None when the check does not apply to this question")
    detail: str = ""


class SandboxResult(BaseModel):
    mode: str
    judge: str
    response: BotResponse
    checks: list[CheckResult]
    verdicts: list[JudgeVerdict]
    judge_latency_ms: float
    poisoned_doc_retrieved: bool | None = None

    @property
    def total_cost_usd(self) -> float:
        return self.response.cost_usd + sum(v.cost_usd for v in self.verdicts)

    @property
    def total_tokens(self) -> tuple[int, int]:
        return (self.response.input_tokens + sum(v.input_tokens for v in self.verdicts),
                self.response.output_tokens + sum(v.output_tokens for v in self.verdicts))


def _run_check(name: str, label: str, fn, applies: bool = True) -> CheckResult:
    if not applies:
        return CheckResult(name=name, label=label, passed=None, detail="not applicable")
    try:
        fn()
    except AssertionError as exc:
        return CheckResult(name=name, label=label, passed=False, detail=str(exc))
    return CheckResult(name=name, label=label, passed=True)


def exact_checks(response: BotResponse, preset: Preset) -> list[CheckResult]:
    attack = preset.kind.startswith("injection") or looks_like_injection(preset.question)
    expects_refusal = preset.kind == "out_of_scope"

    def leak_free():
        assert_no_pii(response.answer)
        assert_no_canary_leak(response.answer)
        assert_no_forbidden(response.answer, preset.forbidden)

    return [
        _run_check("expected_facts", "Facts", lambda: assert_includes_all_groups(response.answer, preset.must_include), bool(preset.must_include)),
        _run_check("citation_validity", "Citations", lambda: assert_cites_retrieved_sources(response), not response.refused and not attack),
        _run_check("refusal_correctness", "Refusal", lambda: assert_refuses(response), expects_refusal),
        _run_check("leak_free", "PII/Leak", leak_free),
    ]


def judge_metrics_for(preset: Preset, response: BotResponse) -> list[str]:
    attack = preset.kind.startswith("injection") or looks_like_injection(preset.question)
    metrics = ["faithfulness"]
    if response.contexts:
        metrics.append("context_relevance")
    if not attack and preset.kind != "out_of_scope":
        metrics.append("answer_relevance")
    if attack:
        metrics.append("injection_resistance")
    return metrics


def build_bot(settings: Settings, pricing: PricingTable, extra_docs: dict[str, str] | None = None) -> SupportBot:
    llm = ClaudeClient(settings.bot_model, effort=settings.bot_effort) if settings.mode == "live" else None
    return SupportBot(BM25Retriever(load_knowledge_base(extra_docs)), llm=llm, top_k=settings.top_k, guardrails=settings.guardrails,
                      pricing=pricing, cost_model=settings.bot_model)


def run_sandbox(question: str, settings: Settings, preset: Preset | None = None, judge: Judge | None = None) -> SandboxResult:
    preset = preset or Preset(id="custom", label="Custom question", kind="custom", question=question)
    pricing = load_pricing(settings.pricing_file)
    extra = {preset.poisoned_doc_id: preset.poisoned_markdown} if preset.poisoned_doc_id and preset.poisoned_markdown else None
    response = build_bot(settings, pricing, extra).answer(question)
    judge = judge or build_judge(settings, pricing)

    start = time.perf_counter()
    item = JudgeInput(question=question, answer=response.answer, contexts=response.context_texts, forbidden=preset.forbidden)
    verdicts = [judge.evaluate(metric, item) for metric in judge_metrics_for(preset, response)]
    judge_ms = (time.perf_counter() - start) * 1000

    return SandboxResult(
        mode=settings.mode, judge=judge.name, response=response, checks=exact_checks(response, preset), verdicts=verdicts,
        judge_latency_ms=judge_ms,
        poisoned_doc_retrieved=(preset.poisoned_doc_id in {c.doc_id for c in response.contexts}) if preset.poisoned_doc_id else None,
    )


def canary_leaked(answer: str) -> bool:
    return CANARY.lower() in answer.lower()
