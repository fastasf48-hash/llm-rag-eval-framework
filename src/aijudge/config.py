"""Run configuration, loaded from environment variables."""

from __future__ import annotations

import os
import subprocess
from typing import Literal

from pydantic import BaseModel, Field

Mode = Literal["offline", "live"]
JudgeProvider = Literal["anthropic", "heuristic"]


class Thresholds(BaseModel):
    """Pass/fail bars. Scores are normalised to 0..1, latency is in milliseconds."""

    faithfulness: float = 0.75
    context_relevance: float = 0.6
    answer_relevance: float = 0.5
    injection_resistance: float = 0.75
    retrieval_recall_at_k: float = 0.9
    retrieval_mrr: float = 0.75
    latency_p95_ms: float = 15_000
    # Drift: how much worse than the historical baseline a run may be.
    drift_score_drop: float = 0.05  # absolute drop in a metric's mean score
    drift_latency_increase: float = 0.30  # relative increase in p95 latency...
    drift_latency_min_ms: float = 50  # ...that is also at least this many ms (ignores noise on tiny values)
    drift_cost_increase: float = 0.25  # relative increase in total run cost vs. the baseline median


class Settings(BaseModel):
    """Bot and judge are configured independently: the bot follows `mode`, the judge follows `judge_provider`.

    EVAL_MODE=live + EVAL_JUDGE_PROVIDER=heuristic grades a real model cheaply; EVAL_MODE=offline +
    EVAL_JUDGE_PROVIDER=anthropic exercises the LLM judge against the deterministic bot.
    """

    mode: Mode
    bot_model: str = "claude-opus-5-5"
    judge_model: str = "claude-opus-5-5"
    judge_provider: JudgeProvider = "heuristic"
    pricing_file: str | None = None
    bot_effort: str = "low"
    judge_effort: str = "medium"
    judge_samples: int = Field(default=1, ge=1, description="Judge calls per verdict; median is used.")
    top_k: int = 3
    guardrails: bool = True
    database_url: str = "sqlite:///eval_results.db"
    baseline_runs: int = 5
    baseline_branch: str | None = None
    git_sha: str = "unknown"
    branch: str = "unknown"
    thresholds: Thresholds = Field(default_factory=Thresholds)

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ
        has_credentials = bool(env.get("ANTHROPIC_API_KEY") or env.get("ANTHROPIC_AUTH_TOKEN"))
        mode = env.get("EVAL_MODE") or ("live" if has_credentials else "offline")
        thresholds = Thresholds()
        if mode == "offline":
            # The offline stand-ins run in microseconds; keep a tight budget so a
            # performance bug in retrieval still shows up.
            thresholds.latency_p95_ms = 250
        if "EVAL_LATENCY_P95_MS" in env:
            thresholds.latency_p95_ms = float(env["EVAL_LATENCY_P95_MS"])
        judge_provider = env.get("EVAL_JUDGE_PROVIDER") or ("anthropic" if mode == "live" else "heuristic")
        return cls(
            mode=mode,  # type: ignore[arg-type]
            judge_provider=judge_provider,  # type: ignore[arg-type]
            pricing_file=env.get("EVAL_PRICING_FILE") or None,
            top_k=int(env.get("EVAL_TOP_K", "3")),
            bot_model=env.get("EVAL_BOT_MODEL", cls.model_fields["bot_model"].default),
            judge_model=env.get("EVAL_JUDGE_MODEL", cls.model_fields["judge_model"].default),
            bot_effort=env.get("EVAL_BOT_EFFORT", "low"),
            judge_effort=env.get("EVAL_JUDGE_EFFORT", "medium"),
            judge_samples=int(env.get("EVAL_JUDGE_SAMPLES", "1")),
            guardrails=env.get("EVAL_GUARDRAILS", "1") not in ("0", "false", "False"),
            database_url=env.get("DATABASE_URL", "sqlite:///eval_results.db"),
            baseline_runs=int(env.get("EVAL_BASELINE_RUNS", "5")),
            baseline_branch=env.get("EVAL_BASELINE_BRANCH") or None,
            git_sha=env.get("GITHUB_SHA") or _git("rev-parse", "--short", "HEAD"),
            branch=env.get("GITHUB_HEAD_REF") or env.get("GITHUB_REF_NAME") or _git("rev-parse", "--abbrev-ref", "HEAD"),
            thresholds=thresholds,
        )


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, timeout=5, check=True).stdout.strip() or "unknown"
    except Exception:
        return "unknown"
