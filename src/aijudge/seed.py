"""Build a local run history by running the real offline evaluation suite several times.

Runs differ through real configuration changes (retrieval top-k), not invented numbers, so the
dashboard has trends, regressions and borderline judge verdicts to show without an API key.

The suite ships inside the package (`aijudge.suite`), so seeding works from a git clone and from an
installed wheel alike. Seeding writes to a dedicated demo database by default and refuses to mix its
synthetic runs into a database that already holds real ones unless forced.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import make_url

DEMO_DATABASE_URL = "sqlite:///aijudge_demo.db"
SEED_BRANCH = "seed"

# (top_k, label): a stable history, one retrieval regression, a recovery, and a costlier configuration.
SEED_PLAN: list[tuple[int, str]] = [(3, "baseline"), (3, "baseline"), (3, "baseline"), (2, "top_k=2"), (1, "top_k=1 (regression)"),
                                    (3, "fix"), (4, "top_k=4 (cost up)"), (3, "baseline")]

# The suite runs in a scratch directory with this config, so the caller's pytest.ini / pyproject / conftest.py
# never leak into the seed runs and nothing (DeepEval caches, .pytest_cache) is written into the caller's cwd.
_PYTEST_INI = "[pytest]\naddopts = -p no:cacheprovider\n"


class SeedTargetNotEmpty(RuntimeError):
    """The target database already holds runs that `aijudge seed` did not create."""

    def __init__(self, url: str, count: int) -> None:
        self.url, self.count = url, count
        super().__init__(f"{url} already holds {count} evaluation run(s) not created by `aijudge seed`; "
                         "seeding would mix synthetic demo runs into its history and drift baselines. "
                         "Seed a separate database (omit --database-url to use the demo database) or pass --force.")


def absolute_database_url(database_url: str) -> str:
    """Pin a relative SQLite path to the current directory (the seed subprocesses run elsewhere)."""
    url = make_url(database_url)
    if url.get_backend_name() == "sqlite" and url.database and url.database != ":memory:" and not url.database.startswith("file:"):
        path = Path(url.database).expanduser()
        if not path.is_absolute():
            url = url.set(database=str(Path.cwd() / path))
    return url.render_as_string(hide_password=False)


def foreign_run_count(database_url: str) -> int:
    """How many runs in the database were not created by `aijudge seed` (0 for a missing or empty database)."""
    url = make_url(database_url)
    if url.get_backend_name() == "sqlite" and url.database and url.database != ":memory:" and not Path(url.database).exists():
        return 0  # don't create the file just to look inside it
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            if not inspect(conn).has_table("eval_runs"):
                return 0
            query = text("SELECT COUNT(*) FROM eval_runs WHERE branch IS NULL OR branch <> :seed")
            return int(conn.execute(query, {"seed": SEED_BRANCH}).scalar_one())
    finally:
        engine.dispose()


def check_seed_target(database_url: str, force: bool = False) -> None:
    """Raise SeedTargetNotEmpty if the database holds real runs and `force` is not set."""
    count = foreign_run_count(database_url)
    if count and not force:
        raise SeedTargetNotEmpty(database_url, count)


def seed_runs(database_url: str = DEMO_DATABASE_URL, runs: int = 6, judge_samples: int = 3, quiet: bool = True,
              force: bool = False) -> list[int]:
    """Run the packaged offline suite `runs` times against `database_url`. Returns pytest exit codes.

    Exit code 1 (some checks failed) is expected for the regression steps; anything above 1 means pytest
    itself could not run (collection or usage error) and raises. Raises SeedTargetNotEmpty, before running
    anything, if the database already holds runs that seeding did not create and `force` is False.
    """
    database_url = absolute_database_url(database_url)
    check_seed_target(database_url, force=force)
    codes = []
    with tempfile.TemporaryDirectory(prefix="aijudge-seed-") as workdir:
        Path(workdir, "pytest.ini").write_text(_PYTEST_INI, encoding="utf-8")
        for i in range(runs):
            top_k, label = SEED_PLAN[i % len(SEED_PLAN)]
            env = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC_", "PYTEST_"))}
            env.update(EVAL_MODE="offline", EVAL_JUDGE_PROVIDER="heuristic", DATABASE_URL=database_url, EVAL_TOP_K=str(top_k),
                       EVAL_JUDGE_SAMPLES=str(judge_samples), GITHUB_SHA=f"seed{i + 1:02d}", GITHUB_REF_NAME=SEED_BRANCH, GITHUB_HEAD_REF="")
            cmd = [sys.executable, "-m", "pytest", "--pyargs", "aijudge.suite", "-q", "--rootdir", workdir, "-c", str(Path(workdir, "pytest.ini"))]
            result = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True)
            if result.returncode > 1:
                tail = "\n".join((result.stdout + result.stderr).strip().splitlines()[-15:])
                raise RuntimeError(f"seed run {i + 1} could not run pytest (exit {result.returncode}):\n{tail}")
            codes.append(result.returncode)
            if not quiet:
                summary = next((line for line in reversed(result.stdout.splitlines()) if " passed" in line or " failed" in line), "")
                print(f"seed run {i + 1}/{runs} [{label}]: {summary.strip('= ')}")
    return codes
