"""Render a run as Markdown (for the GitHub Actions job summary and PR comments)."""

from __future__ import annotations

from aijudge.drift import DriftReport
from aijudge.storage import EvalRun, ResultStore

_ICON = {"regressed": "🔴 regressed", "improved": "🟢 improved", "stable": "⚪ stable", "new": "🆕 new"}


def _fmt(value: float | None, statistic: str) -> str:
    if value is None:
        return "–"
    return f"{value:,.1f} ms" if statistic == "p95" else f"{value:.3f}"


def render_markdown(store: ResultStore, run: EvalRun, drift: DriftReport, max_failures: int = 15) -> str:
    lines = [
        "## LLM evaluation report",
        "",
        f"**Run** `{run.id[:8]}` · mode **{run.mode}** · commit `{run.git_sha[:10]}` on `{run.branch}`  ",
        f"**Bot** `{run.bot_model}` · **Judge** `{run.judge_model}` · "
        f"**Tests** {run.tests_passed} passed, {run.tests_failed} failed · "
        f"**Baseline** {len(drift.baseline_run_ids)} previous run(s)",
        "",
        "| Metric | Stat | Current | Baseline | Δ | Pass rate | Drift |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for m in drift.metrics:
        delta = "–" if m.delta is None else (f"{m.delta:+,.1f} ms" if m.statistic == "p95" else f"{m.delta:+.3f}")
        lines.append(
            f"| {m.metric} | {m.statistic} | {_fmt(m.current, m.statistic)} | {_fmt(m.baseline, m.statistic)} | {delta} | {m.pass_rate:.0%} | {_ICON[m.status]} |"
        )

    failures = [r for r in store.results([run.id]) if not r.passed]
    if failures:
        lines += ["", f"### Failing checks ({len(failures)})", "", "| Case | Metric | Score | Threshold | Reason |", "|---|---|---:|---:|---|"]
        for r in failures[:max_failures]:
            reason = r.reason.replace("|", "\\|").replace("\n", " ")[:220]
            lines.append(f"| `{r.case_id}` | {r.metric} | {r.score:.3f} | {r.threshold:.3f} | {reason} |")
        if len(failures) > max_failures:
            lines.append(f"\n…and {len(failures) - max_failures} more.")
    if drift.regressions:
        lines += ["", f"> **{len(drift.regressions)} metric(s) regressed against the baseline:** " + ", ".join(m.metric for m in drift.regressions)]
    return "\n".join(lines) + "\n"
