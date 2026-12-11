"""Command line: `aijudge report | drift | history | diff | seed | ui`."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from aijudge.config import Settings
from aijudge.diff import diff_runs, format_diff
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


def cmd_diff(args) -> int:
    settings = Settings.from_env()
    store = ResultStore(args.database_url or settings.database_url)
    recent = store.list_runs(mode=args.mode, limit=2)
    named = {"latest": recent[0].id if recent else None, "previous": recent[1].id if len(recent) > 1 else None}
    run_a, run_b = (named.get(ref, ref) for ref in (args.run_a, args.run_b))
    if run_a is None or run_b is None:
        print("Not enough finished runs to diff yet.")
        return 0
    try:
        diff = diff_runs(store, run_a, run_b)
    except LookupError as exc:
        sys.exit(str(exc))
    if args.json:
        payload = diff.model_dump()
        if args.regressions_only:
            payload["cases"] = [c.model_dump() for c in diff.regressions]
        print(json.dumps(payload, indent=2, default=str))
    else:
        print(format_diff(diff, regressions_only=args.regressions_only))
    return 1 if args.fail_on_regression and diff.regressions else 0


def cmd_seed(args) -> int:
    from aijudge.seed import DEMO_DATABASE_URL, SeedTargetNotEmpty, absolute_database_url, seed_runs

    url = absolute_database_url(args.database_url or DEMO_DATABASE_URL)
    if not args.database_url and os.environ.get("DATABASE_URL"):
        print("Note: ignoring $DATABASE_URL; seeding writes to the demo database unless --database-url is given.")
    print(f"Seeding {args.runs} offline run(s) into {url} …")
    try:
        codes = seed_runs(url, runs=args.runs, judge_samples=args.judge_samples, quiet=False, force=args.force)
    except SeedTargetNotEmpty as exc:
        print(f"Refusing to seed: {exc}", file=sys.stderr)
        return 2
    print(f"Done: {sum(c == 0 for c in codes)} green run(s), {sum(c != 0 for c in codes)} with failing checks (expected for the regression steps).")
    if not args.database_url:
        print("View them with: aijudge ui --demo")
    return 0


def cmd_ui(args) -> int:
    import subprocess

    from aijudge.ui import app_path

    try:
        import streamlit  # noqa: F401
    except ImportError:
        sys.exit("Streamlit is not installed. Install the dashboard extras: pip install 'aijudge[ui]' (or pip install -e '.[ui]' in a clone)")
    try:
        app = app_path()
    except FileNotFoundError as exc:
        sys.exit(str(exc))
    env = dict(os.environ)
    if args.database_url:
        env["DATABASE_URL"] = args.database_url
    elif args.demo:
        from aijudge.seed import DEMO_DATABASE_URL, absolute_database_url

        env["DATABASE_URL"] = absolute_database_url(DEMO_DATABASE_URL)
    cmd = [sys.executable, "-m", "streamlit", "run", str(app), "--server.port", str(args.port), "--server.headless", str(args.headless).lower(),
           "--browser.gatherUsageStats", "false"]
    return subprocess.call(cmd, env=env)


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

    p = sub.add_parser("diff", help="compare two runs case by case (ids, unique id prefixes, 'latest' or 'previous')")
    p.add_argument("run_a", help="baseline run")
    p.add_argument("run_b", help="target run")
    p.add_argument("--mode", choices=["offline", "live"], help="which runs 'latest' and 'previous' refer to")
    p.add_argument("--database-url", help="defaults to $DATABASE_URL or sqlite:///eval_results.db")
    p.add_argument("--regressions-only", action="store_true")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.add_argument("--fail-on-regression", action="store_true", help="exit 1 if any case regressed")
    p.set_defaults(func=cmd_diff)

    p = sub.add_parser("seed", help="run the offline suite several times to build a demo history for the dashboard",
                       description="Run the packaged offline suite several times to build a demo run history. Writes to a dedicated "
                                   "demo database (sqlite:///aijudge_demo.db in the current directory) unless --database-url is given; "
                                   "$DATABASE_URL is deliberately ignored so CI or production results are never polluted.")
    p.add_argument("--runs", type=int, default=6)
    p.add_argument("--judge-samples", type=int, default=3, help="judge samples per verdict (shown in the dashboard)")
    p.add_argument("--database-url", help="where to write the seeded runs (default: sqlite:///aijudge_demo.db; $DATABASE_URL is not used)")
    p.add_argument("--force", action="store_true", help="seed even if the database already holds runs not created by `aijudge seed`")
    p.set_defaults(func=cmd_seed)

    p = sub.add_parser("ui", help="launch the Streamlit dashboard")
    target = p.add_mutually_exclusive_group()
    target.add_argument("--database-url", help="defaults to $DATABASE_URL or sqlite:///eval_results.db")
    target.add_argument("--demo", action="store_true", help="open the demo database written by `aijudge seed` (sqlite:///aijudge_demo.db)")
    p.add_argument("--port", type=int, default=8501)
    p.add_argument("--headless", action="store_true", help="don't open a browser")
    p.set_defaults(func=cmd_ui)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
