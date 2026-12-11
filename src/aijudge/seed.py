"""Build a local run history by running the real offline evaluation suite several times.

Runs differ through real configuration changes (retrieval top-k), not invented numbers, so the
dashboard has trends, regressions and borderline judge verdicts to show without an API key.

The suite ships inside the package (`aijudge.suite`), so seeding works from a git clone and from an
installed wheel alike.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from sqlalchemy.engine import make_url

SEED_BRANCH = "seed"

# (top_k, label): a stable history, one retrieval regression, a recovery, and a costlier configuration.
SEED_PLAN: list[tuple[int, str]] = [(3, "baseline"), (3, "baseline"), (3, "baseline"), (2, "top_k=2"), (1, "top_k=1 (regression)"),
                                    (3, "fix"), (4, "top_k=4 (cost up)"), (3, "baseline")]

# The suite runs in a scratch directory with this config, so the caller's pytest.ini / pyproject / conftest.py
# never leak into the seed runs and nothing (DeepEval caches, .pytest_cache) is written into the caller's cwd.
_PYTEST_INI = "[pytest]\naddopts = -p no:cacheprovider\n"


def absolute_database_url(database_url: str) -> str:
    """Pin a relative SQLite path to the current directory (the seed subprocesses run elsewhere)."""
    url = make_url(database_url)
    if url.get_backend_name() == "sqlite" and url.database and url.database != ":memory:" and not url.database.startswith("file:"):
        path = Path(url.database).expanduser()
        if not path.is_absolute():
            url = url.set(database=str(Path.cwd() / path))
    return url.render_as_string(hide_password=False)


def seed_runs(database_url: str, runs: int = 6, judge_samples: int = 3, quiet: bool = True) -> list[int]:
    """Run the packaged offline suite `runs` times against `database_url`. Returns pytest exit codes.

    Exit code 1 (some checks failed) is expected for the regression steps; anything above 1 means pytest
    itself could not run (collection or usage error) and raises.
    """
    database_url = absolute_database_url(database_url)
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
