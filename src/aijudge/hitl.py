"""Human-in-the-loop judge calibration: queue borderline verdicts, record human reviews, measure agreement."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import select

from aijudge.storage import HumanReview, MetricResult, ResultStore, TestCaseResult

Verdict = Literal["agree", "disagree"]


def to_five_point(score: float) -> int:
    """Map a normalised 0..1 judge score onto the rubric's 1..5 scale."""
    return 1 + round(max(0.0, min(1.0, score)) * 4)


class ReviewInput(BaseModel):
    metric_result_id: int
    reviewer_verdict: Verdict
    human_score: int | None = Field(default=None, ge=1, le=5)
    notes: str | None = None
    reviewer: str = ""


class CalibrationStats(BaseModel):
    reviewed: int
    agreed: int
    disagreed: int
    agreement_rate: float | None = Field(description="% of reviews where the human agreed with the judge")
    within_one_point_rate: float | None = Field(description="% of scored reviews where |judge - human| <= 1 on the 1-5 scale")
    mean_abs_error: float | None = Field(description="mean |judge - human| on the 1-5 scale, over reviews with a human score")


class QueueItem(BaseModel):
    metric_result_id: int
    test_case_result_id: int | None
    run_id: str
    case_id: str
    metric: str
    score: float
    judge_score: int
    samples: list[float]
    spread: float
    passed: bool
    reason: str
    question: str
    answer: str
    why_queued: list[str]
    reviewed: bool


def add_review(store: ResultStore, metric_result_id: int, reviewer_verdict: Verdict, human_score: int | None = None,
               notes: str | None = None, reviewer: str = "") -> HumanReview:
    data = ReviewInput(metric_result_id=metric_result_id, reviewer_verdict=reviewer_verdict, human_score=human_score, notes=notes, reviewer=reviewer)
    with store.session() as s, s.begin():
        result = s.get(MetricResult, data.metric_result_id)
        if result is None:
            raise LookupError(f"metric result {data.metric_result_id} not found")
        if result.test_case_result_id is None:
            raise ValueError(f"metric result {data.metric_result_id} is not linked to a test case and cannot be reviewed")
        judge_score = to_five_point(result.score)
        review = HumanReview(
            test_case_result_id=result.test_case_result_id, metric_result_id=result.id, metric=result.metric,
            reviewer_verdict=data.reviewer_verdict,
            # An "agree" without a score endorses the judge's score.
            human_score=data.human_score if data.human_score is not None else (judge_score if data.reviewer_verdict == "agree" else None),
            judge_score=judge_score, notes=data.notes, reviewer=data.reviewer,
        )
        s.add(review)
    return review


def list_reviews(store: ResultStore, run_id: str | None = None, metric: str | None = None) -> list[HumanReview]:
    stmt = select(HumanReview).order_by(HumanReview.created_at, HumanReview.id)
    if run_id:
        stmt = stmt.join(TestCaseResult, TestCaseResult.id == HumanReview.test_case_result_id).where(TestCaseResult.run_id == run_id)
    if metric:
        stmt = stmt.where(HumanReview.metric == metric)
    with store.session() as s:
        return list(s.scalars(stmt))


def judge_agreement(store: ResultStore, run_id: str | None = None, metric: str | None = None) -> CalibrationStats:
    """Judge-vs-human agreement. If a verdict was reviewed more than once, the latest review counts."""
    latest: dict[int, HumanReview] = {}
    for review in list_reviews(store, run_id, metric):
        latest[review.metric_result_id or -review.id] = review
    reviews = list(latest.values())
    agreed = sum(r.reviewer_verdict == "agree" for r in reviews)
    scored = [r for r in reviews if r.human_score is not None and r.judge_score is not None]
    errors = [abs(r.judge_score - r.human_score) for r in scored]
    return CalibrationStats(
        reviewed=len(reviews),
        agreed=agreed,
        disagreed=len(reviews) - agreed,
        agreement_rate=round(100 * agreed / len(reviews), 2) if reviews else None,
        within_one_point_rate=round(100 * sum(e <= 1 for e in errors) / len(errors), 2) if errors else None,
        mean_abs_error=round(sum(errors) / len(errors), 3) if errors else None,
    )


def review_queue(store: ResultStore, run_id: str, *, borderline: tuple[int, int] = (2, 4), min_spread: float = 0.5,
                 metric: str | None = None, include_reviewed: bool = False) -> list[QueueItem]:
    """Judged results worth a human look: a borderline 1-5 score, or judge samples that disagree with each other.

    ``min_spread`` is on the 0..1 scale (0.5 = two rubric points between the highest and lowest sample).
    """
    reviewed_ids = {r.metric_result_id for r in list_reviews(store, run_id)}
    items = []
    for r in store.results([run_id]):
        if not r.is_judged or (metric and r.metric != metric):
            continue
        judge_score, samples = to_five_point(r.score), r.samples
        spread = max(samples) - min(samples) if len(samples) > 1 else 0.0
        why = []
        if borderline[0] <= judge_score <= borderline[1]:
            why.append(f"borderline score {judge_score}/5")
        if spread >= min_spread:
            why.append(f"judge samples disagree (spread {spread:.2f})")
        if not why or (r.id in reviewed_ids and not include_reviewed):
            continue
        items.append(QueueItem(
            metric_result_id=r.id, test_case_result_id=r.test_case_result_id, run_id=r.run_id, case_id=r.case_id, metric=r.metric,
            score=r.score, judge_score=judge_score, samples=samples, spread=spread, passed=r.passed, reason=r.reason,
            question=r.question, answer=r.answer, why_queued=why, reviewed=r.id in reviewed_ids,
        ))
    items.sort(key=lambda i: (-i.spread, abs(i.score - 0.5)))
    return items
