"""Persist every evaluation result so quality, latency and cost can be tracked across runs (SQLite or Postgres).

Tables
  eval_runs          one row per pytest session (commit, models, pass/fail counts, token and cost totals)
  test_case_results  one row per case per run: the bot response, retrieved chunks, expectations, tokens, cost
  metric_results     one row per check: score, threshold, pass flag, judge samples and JSON verdict, judge usage
  human_reviews      human verdicts on judged metric results (see aijudge.hitl)
"""

from __future__ import annotations

import json
import statistics
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    Boolean, CheckConstraint, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint, create_engine, func, inspect, select, text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

SCHEMA_VERSION = 2


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class EvalRun(Base):
    __tablename__ = "eval_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    mode: Mapped[str] = mapped_column(String(16))
    git_sha: Mapped[str] = mapped_column(String(64))
    branch: Mapped[str] = mapped_column(String(255))
    bot_model: Mapped[str] = mapped_column(String(64))
    judge_model: Mapped[str] = mapped_column(String(64))
    tests_passed: Mapped[int] = mapped_column(Integer, default=0)
    tests_failed: Mapped[int] = mapped_column(Integer, default=0)
    # v2: usage and cost totals (NULL for runs recorded before v2)
    total_input_tokens: Mapped[int | None] = mapped_column(Integer)
    total_output_tokens: Mapped[int | None] = mapped_column(Integer)
    bot_cost_usd: Mapped[float | None] = mapped_column(Float)
    judge_cost_usd: Mapped[float | None] = mapped_column(Float)
    total_cost_usd: Mapped[float | None] = mapped_column(Float)

    results: Mapped[list["MetricResult"]] = relationship(back_populates="run", cascade="all, delete-orphan")


class TestCaseResult(Base):
    __tablename__ = "test_case_results"
    __table_args__ = (UniqueConstraint("run_id", "case_id", name="uq_case_per_run"),)
    __test__ = False  # not a pytest test class

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("eval_runs.id"), index=True)
    case_id: Mapped[str] = mapped_column(String(128))
    category: Mapped[str] = mapped_column(String(32))
    question: Mapped[str] = mapped_column(Text, default="")
    answer: Mapped[str] = mapped_column(Text, default="")
    model: Mapped[str] = mapped_column(String(64), default="")
    refused: Mapped[bool] = mapped_column(Boolean, default=False)
    guardrail_triggered: Mapped[bool] = mapped_column(Boolean, default=False)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    contexts_json: Mapped[str] = mapped_column(Text, default="[]")
    expected_json: Mapped[str] = mapped_column(Text, default="{}")
    bot_input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    bot_output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    bot_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    judge_input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    judge_output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    judge_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    tokens_estimated: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    @property
    def contexts(self) -> list[dict[str, Any]]:
        return json.loads(self.contexts_json or "[]")

    @property
    def expected(self) -> dict[str, Any]:
        return json.loads(self.expected_json or "{}")

    @property
    def total_cost_usd(self) -> float:
        return (self.bot_cost_usd or 0.0) + (self.judge_cost_usd or 0.0)


class MetricResult(Base):
    __tablename__ = "metric_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("eval_runs.id"), index=True)
    case_id: Mapped[str] = mapped_column(String(128))
    category: Mapped[str] = mapped_column(String(32))
    metric: Mapped[str] = mapped_column(String(64), index=True)
    score: Mapped[float] = mapped_column(Float)
    threshold: Mapped[float] = mapped_column(Float)
    passed: Mapped[bool] = mapped_column(Boolean)
    higher_is_better: Mapped[bool] = mapped_column(Boolean, default=True)
    reason: Mapped[str] = mapped_column(Text, default="")
    question: Mapped[str] = mapped_column(Text, default="")
    answer: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    # v2
    test_case_result_id: Mapped[int | None] = mapped_column(ForeignKey("test_case_results.id"), index=True)
    samples_json: Mapped[str | None] = mapped_column(Text)
    judge_json: Mapped[str | None] = mapped_column(Text)
    input_tokens: Mapped[int | None] = mapped_column(Integer)
    output_tokens: Mapped[int | None] = mapped_column(Integer)
    cost_usd: Mapped[float | None] = mapped_column(Float)

    run: Mapped[EvalRun] = relationship(back_populates="results")

    @property
    def samples(self) -> list[float]:
        return json.loads(self.samples_json) if self.samples_json else []

    @property
    def is_judged(self) -> bool:
        return self.judge_json is not None


class HumanReview(Base):
    """A person's verdict on one judged metric result (judge calibration)."""

    __tablename__ = "human_reviews"
    __table_args__ = (
        CheckConstraint("reviewer_verdict IN ('agree', 'disagree')", name="ck_review_verdict"),
        CheckConstraint("human_score IS NULL OR (human_score BETWEEN 1 AND 5)", name="ck_review_score"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    test_case_result_id: Mapped[int] = mapped_column(ForeignKey("test_case_results.id"), index=True)
    metric_result_id: Mapped[int | None] = mapped_column(ForeignKey("metric_results.id"), index=True)
    metric: Mapped[str] = mapped_column(String(64))
    reviewer_verdict: Mapped[str] = mapped_column(String(16))
    human_score: Mapped[int | None] = mapped_column(Integer)
    judge_score: Mapped[int | None] = mapped_column(Integer)  # judge's score on the 1-5 scale at review time
    notes: Mapped[str | None] = mapped_column(Text)
    reviewer: Mapped[str] = mapped_column(String(128), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class SchemaInfo(Base):
    __tablename__ = "aijudge_schema"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    version: Mapped[int] = mapped_column(Integer)


def migrate(engine: Engine) -> int:
    """Create missing tables and add missing (nullable) columns. Safe to run on every start-up.

    Only additive changes are made, so databases written by older versions keep working and
    older rows simply have NULL in the new columns.
    """
    Base.metadata.create_all(engine)
    inspector = inspect(engine)
    with engine.begin() as conn:
        for table in Base.metadata.sorted_tables:
            existing = {c["name"] for c in inspector.get_columns(table.name)}
            for column in table.columns:
                if column.name not in existing:
                    ddl_type = column.type.compile(dialect=engine.dialect)
                    conn.execute(text(f'ALTER TABLE {table.name} ADD COLUMN "{column.name}" {ddl_type}'))
        current = conn.execute(select(SchemaInfo.version).where(SchemaInfo.id == 1)).scalar()
        if current is None:
            conn.execute(SchemaInfo.__table__.insert().values(id=1, version=SCHEMA_VERSION))
        elif current < SCHEMA_VERSION:
            conn.execute(SchemaInfo.__table__.update().where(SchemaInfo.id == 1).values(version=SCHEMA_VERSION))
    return SCHEMA_VERSION


class ResultStore:
    def __init__(self, database_url: str) -> None:
        self.engine = create_engine(database_url, future=True)
        migrate(self.engine)
        self._session = sessionmaker(self.engine, expire_on_commit=False)

    def session(self) -> Session:
        return self._session()

    # ------------------------------------------------------------------ runs

    def start_run(self, *, mode: str, git_sha: str, branch: str, bot_model: str, judge_model: str) -> EvalRun:
        with self.session() as s, s.begin():
            run = EvalRun(mode=mode, git_sha=git_sha, branch=branch, bot_model=bot_model, judge_model=judge_model)
            s.add(run)
        return run

    def finish_run(self, run_id: str, *, passed: int, failed: int) -> None:
        with self.session() as s, s.begin():
            # Roll judge usage up from metric rows to their case rows, then cases + unlinked rows up to the run.
            cases = list(s.scalars(select(TestCaseResult).where(TestCaseResult.run_id == run_id)))
            for case in cases:
                row = s.execute(
                    select(func.coalesce(func.sum(MetricResult.input_tokens), 0), func.coalesce(func.sum(MetricResult.output_tokens), 0),
                           func.coalesce(func.sum(MetricResult.cost_usd), 0.0)).where(MetricResult.test_case_result_id == case.id)
                ).one()
                case.judge_input_tokens, case.judge_output_tokens, case.judge_cost_usd = int(row[0]), int(row[1]), float(row[2])
            unlinked = s.execute(
                select(func.coalesce(func.sum(MetricResult.input_tokens), 0), func.coalesce(func.sum(MetricResult.output_tokens), 0),
                       func.coalesce(func.sum(MetricResult.cost_usd), 0.0))
                .where(MetricResult.run_id == run_id, MetricResult.test_case_result_id.is_(None))
            ).one()
            run = s.get(EvalRun, run_id)
            run.finished_at, run.tests_passed, run.tests_failed = _now(), passed, failed
            run.bot_cost_usd = round(sum(c.bot_cost_usd for c in cases), 8)
            run.judge_cost_usd = round(sum(c.judge_cost_usd for c in cases) + float(unlinked[2]), 8)
            run.total_cost_usd = round(run.bot_cost_usd + run.judge_cost_usd, 8)
            run.total_input_tokens = sum(c.bot_input_tokens + c.judge_input_tokens for c in cases) + int(unlinked[0])
            run.total_output_tokens = sum(c.bot_output_tokens + c.judge_output_tokens for c in cases) + int(unlinked[1])

    def get_run(self, run_id: str) -> EvalRun | None:
        with self.session() as s:
            return s.get(EvalRun, run_id)

    def resolve_run(self, run_ref: str) -> EvalRun:
        """Find a run by full id or unique prefix (reports show the first 8 characters)."""
        with self.session() as s:
            matches = list(s.scalars(select(EvalRun).where(EvalRun.id.startswith(run_ref))).all())
        if not matches:
            raise LookupError(f"no run matches {run_ref!r}")
        if len(matches) > 1:
            raise LookupError(f"{run_ref!r} matches {len(matches)} runs; use a longer prefix")
        return matches[0]

    def list_runs(self, mode: str | None = None, limit: int = 100, finished_only: bool = True) -> list[EvalRun]:
        """Most recent first."""
        stmt = select(EvalRun).order_by(EvalRun.started_at.desc()).limit(limit)
        if finished_only:
            stmt = stmt.where(EvalRun.finished_at.is_not(None))
        if mode:
            stmt = stmt.where(EvalRun.mode == mode)
        with self.session() as s:
            return list(s.scalars(stmt))

    def latest_run(self, mode: str | None = None) -> EvalRun | None:
        runs = self.list_runs(mode=mode, limit=1)
        return runs[0] if runs else None

    def previous_runs(self, before: EvalRun, limit: int, branch: str | None = None) -> list[EvalRun]:
        stmt = (
            select(EvalRun)
            .where(EvalRun.id != before.id, EvalRun.mode == before.mode, EvalRun.finished_at.is_not(None), EvalRun.started_at < before.started_at)
            .order_by(EvalRun.started_at.desc())
            .limit(limit)
        )
        if branch:
            stmt = stmt.where(EvalRun.branch == branch)
        with self.session() as s:
            return list(s.scalars(stmt))

    # ------------------------------------------------------------------ cases and metrics

    def upsert_case(self, run_id: str, case_id: str, *, category: str, question: str = "", answer: str = "", model: str = "",
                    refused: bool = False, guardrail_triggered: bool = False, latency_ms: float = 0.0,
                    contexts: list[dict] | None = None, expected: dict | None = None, bot_input_tokens: int = 0,
                    bot_output_tokens: int = 0, bot_cost_usd: float = 0.0, tokens_estimated: bool = False) -> int:
        """Store a case's bot response once per run and return its id; later calls return the existing id."""
        with self.session() as s, s.begin():
            existing = s.scalars(select(TestCaseResult).where(TestCaseResult.run_id == run_id, TestCaseResult.case_id == case_id)).first()
            if existing is not None:
                return existing.id
            row = TestCaseResult(
                run_id=run_id, case_id=case_id, category=category, question=question, answer=answer, model=model, refused=refused,
                guardrail_triggered=guardrail_triggered, latency_ms=latency_ms, contexts_json=json.dumps(contexts or []),
                expected_json=json.dumps(expected or {}), bot_input_tokens=bot_input_tokens, bot_output_tokens=bot_output_tokens,
                bot_cost_usd=bot_cost_usd, tokens_estimated=tokens_estimated,
            )
            s.add(row)
            s.flush()
            return row.id

    def record(self, run_id: str, **fields) -> MetricResult:
        if "samples" in fields:
            samples = fields.pop("samples")
            fields["samples_json"] = json.dumps(samples) if samples is not None else None
        with self.session() as s, s.begin():
            result = MetricResult(run_id=run_id, **fields)
            s.add(result)
        return result

    def results(self, run_ids: list[str]) -> list[MetricResult]:
        with self.session() as s:
            return list(s.scalars(select(MetricResult).where(MetricResult.run_id.in_(run_ids)).order_by(MetricResult.id)))

    def case_results(self, run_id: str) -> list[TestCaseResult]:
        with self.session() as s:
            return list(s.scalars(select(TestCaseResult).where(TestCaseResult.run_id == run_id).order_by(TestCaseResult.id)))

    def get_case(self, test_case_result_id: int) -> TestCaseResult | None:
        with self.session() as s:
            return s.get(TestCaseResult, test_case_result_id)

    def metric_summary(self, run_id: str) -> dict[str, dict[str, float]]:
        """Per-metric aggregates for one run: mean, min, p95 (for latency), pass rate, count."""
        from aijudge.assertions import percentile

        grouped: dict[str, list[MetricResult]] = {}
        for r in self.results([run_id]):
            grouped.setdefault(r.metric, []).append(r)
        summary = {}
        for metric, rows in sorted(grouped.items()):
            scores = [r.score for r in rows]
            summary[metric] = {
                "mean": statistics.fmean(scores),
                "min": min(scores),
                "max": max(scores),
                "p95": percentile(scores, 95),
                "pass_rate": sum(r.passed for r in rows) / len(rows),
                "count": len(rows),
                "higher_is_better": rows[0].higher_is_better,
            }
        return summary
