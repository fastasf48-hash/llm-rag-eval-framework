"""Command line: `aijudge report`, `aijudge drift`, `aijudge history`."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from aijudge.config import Settings
from aijudge.drift import RUN_COST_METRIC, detect_drift
from aijudge.report import render_markdown
from aijudge.storage import ResultStore


def _load(args) -> tuple[Settings, ResultStore, object]:
    settings = Settings.from_env()
    store = ResultStore(args.database_url or settings.database_url)
    run = store.get_run(args.run_id) if args.run_id else store.latest_run(mode=args.mode)
    if run is None:
        sys.exit("No finished evaluation run found. Run `pytest` first.")
    return settings, store, run


def cmd_report(args) -> int:
    settings, store, run = _load(args)
    drift = detect_drift(store, run, settings.thresholds, settings.baseline_runs, settings.baseline_branch)
    markdown = render_markdown(store, run, drift)
    print(markdown)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(markdown, encoding="utf-8")
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(markdown)
    return 0


def cmd_drift(args) -> int:
    settings, store, run = _load(args)
    drift = detect_drift(store, run, settings.thresholds, settings.baseline_runs, settings.baseline_branch)
    print(drift.model_dump_json(indent=2))
    if drift.regressions:
        print(f"\n{len(drift.regressions)} metric(s) regressed: {', '.join(m.metric for m in drift.regressions)}", file=sys.stderr)
        return 1 if args.fail_on_regression else 0
    return 0


def cmd_history(args) -> int:
    settings = Settings.from_env()
    store = ResultStore(args.database_url or settings.database_url)
    latest = store.latest_run(mode=args.mode)
    if latest is None:
        sys.exit("No runs recorded yet.")
    runs = [latest, *store.previous_runs(latest, limit=args.limit - 1)]
    print(f"{'started (UTC)':<20} {'commit':<10} {'mode':<8} {args.metric:>14}")
    for run in reversed(runs):
        if args.metric == RUN_COST_METRIC:
            value = "–" if run.total_cost_usd is None else f"${run.total_cost_usd:,.4f}"
            print(f"{run.started_at:%Y-%m-%d %H:%M:%S}  {run.git_sha[:10]:<10} {run.mode:<8} {value:>14}")
            continue
        stats = store.metric_summary(run.id).get(args.metric)
        value = "–" if stats is None else (f"{stats['p95']:.0f} ms p95" if not stats["higher_is_better"] else f"{stats['mean']:.3f}")
        print(f"{run.started_at:%Y-%m-%d %H:%M:%S}  {run.git_sha[:10]:<10} {run.mode:<8} {value:>14}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="aijudge", description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--database-url", help="defaults to $DATABASE_URL or sqlite:///eval_results.db")
    common.add_argument("--run-id", help="defaults to the latest finished run")
    common.add_argument("--mode", choices=["offline", "live"], help="restrict --run-id lookup to a mode")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("report", parents=[common], help="print a Markdown report (also appended to $GITHUB_STEP_SUMMARY)")
    p.add_argument("--output", help="also write the report to this file")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("drift", parents=[common], help="compare the run with the baseline")
    p.add_argument("--fail-on-regression", action="store_true", help="exit 1 if any metric regressed")
    p.set_defaults(func=cmd_drift)

    p = sub.add_parser("history", parents=[common], help="show one metric across recent runs")
    p.add_argument("--metric", default="faithfulness", help=f"a metric name, or {RUN_COST_METRIC} for total run cost")
    p.add_argument("--limit", type=int, default=10)
    p.set_defaults(func=cmd_history)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
