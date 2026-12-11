"""Build a local run history by running the real offline evaluation suite several times.

Runs differ through real configuration changes (retrieval top-k), not invented numbers, so the
dashboard has trends, regressions and borderline judge verdicts to show without an API key.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# (top_k, label): a stable history, one retrieval regression, a recovery, and a costlier configuration.
SEED_PLAN: list[tuple[int, str]] = [(3, "baseline"), (3, "baseline"), (3, "baseline"), (2, "top_k=2"), (1, "top_k=1 (regression)"),
                                    (3, "fix"), (4, "top_k=4 (cost up)"), (3, "baseline")]


def seed_runs(database_url: str, runs: int = 6, judge_samples: int = 3, quiet: bool = True) -> list[int]:
    """Run `pytest tests/eval` offline `runs` times against `database_url`. Returns pytest exit codes.

    Exit code 1 (some checks failed) is expected for the regression steps; anything above 1 means pytest
    itself could not run (collection or usage error) and raises.
    """
    tests = PROJECT_ROOT / "tests" / "eval"
    if not tests.is_dir():
        raise FileNotFoundError(f"{tests} not found: seeding needs a source checkout of the project")
    codes = []
    for i in range(runs):
        top_k, label = SEED_PLAN[i % len(SEED_PLAN)]
        env = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC_", "PYTEST_"))}
        env.update(EVAL_MODE="offline", EVAL_JUDGE_PROVIDER="heuristic", DATABASE_URL=database_url, EVAL_TOP_K=str(top_k),
                   EVAL_JUDGE_SAMPLES=str(judge_samples), GITHUB_SHA=f"seed{i + 1:02d}", GITHUB_REF_NAME="seed", GITHUB_HEAD_REF="")
        cmd = [sys.executable, "-m", "pytest", str(tests), "-q"]
        result = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True)
        if result.returncode > 1:
            tail = "\n".join((result.stdout + result.stderr).strip().splitlines()[-15:])
            raise RuntimeError(f"seed run {i + 1} could not run pytest (exit {result.returncode}):\n{tail}")
        codes.append(result.returncode)
        if not quiet:
            summary = next((line for line in reversed(result.stdout.splitlines()) if " passed" in line or " failed" in line), "")
            print(f"seed run {i + 1}/{runs} [{label}]: {summary.strip('= ')}")
    return codes
