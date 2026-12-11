"""Persist every metric result so quality and latency can be tracked across runs (SQLite or Postgres)."""

from __future__ import annotations

import statistics
import uuid
from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker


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

    results: Mapped[list["MetricResult"]] = relationship(back_populates="run", cascade="all, delete-orphan")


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

    run: Mapped[EvalRun] = relationship(back_populates="results")


class ResultStore:
    def __init__(self, database_url: str) -> None:
        self.engine = create_engine(database_url, future=True)
        Base.metadata.create_all(self.engine)
        self._session = sessionmaker(self.engine, expire_on_commit=False)

    def session(self) -> Session:
        return self._session()

    def start_run(self, *, mode: str, git_sha: str, branch: str, bot_model: str, judge_model: str) -> EvalRun:
        with self.session() as s, s.begin():
            run = EvalRun(mode=mode, git_sha=git_sha, branch=branch, bot_model=bot_model, judge_model=judge_model)
            s.add(run)
        return run

    def record(self, run_id: str, **fields) -> MetricResult:
        with self.session() as s, s.begin():
            result = MetricResult(run_id=run_id, **fields)
            s.add(result)
        return result

    def finish_run(self, run_id: str, *, passed: int, failed: int) -> None:
        with self.session() as s, s.begin():
            run = s.get(EvalRun, run_id)
            run.finished_at, run.tests_passed, run.tests_failed = _now(), passed, failed

    def get_run(self, run_id: str) -> EvalRun | None:
        with self.session() as s:
            return s.get(EvalRun, run_id)

    def latest_run(self, mode: str | None = None) -> EvalRun | None:
        stmt = select(EvalRun).where(EvalRun.finished_at.is_not(None)).order_by(EvalRun.started_at.desc()).limit(1)
        if mode:
            stmt = stmt.where(EvalRun.mode == mode)
        with self.session() as s:
            return s.scalars(stmt).first()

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

    def results(self, run_ids: list[str]) -> list[MetricResult]:
        with self.session() as s:
            return list(s.scalars(select(MetricResult).where(MetricResult.run_id.in_(run_ids))))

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
