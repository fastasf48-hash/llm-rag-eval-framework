"""Render a run as Markdown (for the GitHub Actions job summary and PR comments)."""

from __future__ import annotations

from aijudge.drift import DriftReport
from aijudge.storage import EvalRun, ResultStore

_ICON = {"regressed": "🔴 regressed", "improved": "🟢 improved", "stable": "⚪ stable", "new": "🆕 new"}


def _fmt(value: float | None, statistic: str) -> str:
    if value is None:
        return "–"
    if statistic == "total":
        return f"${value:,.4f}"
    return f"{value:,.1f} ms" if statistic == "p95" else f"{value:.3f}"


def _fmt_delta(value: float | None, statistic: str) -> str:
    if value is None:
        return "–"
    if statistic == "total":
        return f"{'+' if value >= 0 else '-'}${abs(value):,.4f}"
    return f"{value:+,.1f} ms" if statistic == "p95" else f"{value:+.3f}"


def cost_line(run: EvalRun) -> str:
    if run.total_cost_usd is None:
        return "**Cost** not recorded for this run"
    tokens = f"{(run.total_input_tokens or 0):,} in / {(run.total_output_tokens or 0):,} out tokens"
    estimated = " (estimated: offline mock usage)" if run.mode == "offline" else ""
    return (f"**Total cost** ${run.total_cost_usd:,.4f}{estimated} · bot ${run.bot_cost_usd or 0:,.4f} · "
            f"judge ${run.judge_cost_usd or 0:,.4f} · {tokens}")


def render_markdown(store: ResultStore, run: EvalRun, drift: DriftReport, max_failures: int = 15) -> str:
    lines = [
        "## LLM evaluation report",
        "",
        f"**Run** `{run.id[:8]}` · mode **{run.mode}** · commit `{run.git_sha[:10]}` on `{run.branch}`  ",
        f"**Bot** `{run.bot_model}` · **Judge** `{run.judge_model}` · "
        f"**Tests** {run.tests_passed} passed, {run.tests_failed} failed · "
        f"**Baseline** {len(drift.baseline_run_ids)} previous run(s)  ",
        cost_line(run),
        "",
        "| Metric | Stat | Current | Baseline | Δ | Pass rate | Drift |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for m in drift.metrics:
        delta = _fmt_delta(m.delta, m.statistic)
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
