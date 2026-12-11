"""The built wheel carries everything `aijudge ui` and `aijudge seed` need, and both work outside a git clone.

Builds the wheel from this checkout, installs it (without dependencies, which the venv already has) into an
isolated directory, and runs it from an unrelated working directory with the source tree off sys.path.
"""

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit]

ROOT = Path(__file__).resolve().parents[2]
REQUIRED = [
    "aijudge/data/golden_qa.yaml",
    "aijudge/data/prompt_injection.yaml",
    "aijudge/app/kb/password_reset.md",
    "aijudge/ui/__init__.py",
    "aijudge/ui/app.py",
    "aijudge/suite/__init__.py",
    "aijudge/suite/conftest.py",
    "aijudge/suite/test_deterministic.py",
    "aijudge/suite/test_hallucination.py",
    "aijudge/suite/test_relevance.py",
    "aijudge/suite/test_prompt_injection.py",
    "aijudge/suite/test_latency.py",
]


@pytest.fixture(scope="module")
def wheel(tmp_path_factory):
    # Build from a copy of the sources so the build leaves nothing (build/, *.egg-info) in the checkout.
    src = tmp_path_factory.mktemp("src") / "aijudge"
    shutil.copytree(ROOT, src, ignore=shutil.ignore_patterns(".git", "build", "dist", "*.egg-info", "__pycache__", "*.db", ".venv",
                                                              "reports", "docs"))
    out = tmp_path_factory.mktemp("wheel")
    build = subprocess.run([sys.executable, "-m", "pip", "wheel", str(src), "--no-deps", "--no-build-isolation", "-w", str(out), "-q"],
                           capture_output=True, text=True)
    if build.returncode:
        pytest.skip(f"could not build a wheel here: {build.stderr.strip()[-300:]}")
    return next(out.glob("aijudge-*.whl"))


@pytest.fixture(scope="module")
def installed(wheel, tmp_path_factory):
    target = tmp_path_factory.mktemp("site")
    subprocess.run([sys.executable, "-m", "pip", "install", str(wheel), "--no-deps", "--target", str(target), "-q"], check=True)
    return target


def _run(installed: Path, cwd: Path, *args: str, **env_overrides: str) -> subprocess.CompletedProcess:
    """Run python with only the installed wheel (plus the venv's dependencies) importable: no src/, no editable finder."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "ANTHROPIC_", "EVAL_", "DATABASE_URL"))}
    env.update(PYTHONPATH=str(installed), PYTHONNOUSERSITE="1", **env_overrides)
    return subprocess.run([sys.executable, *args], cwd=cwd, env=env, capture_output=True, text=True, timeout=600)


def test_wheel_contains_ui_suite_datasets_and_corpus(wheel):
    names = set(zipfile.ZipFile(wheel).namelist())
    missing = [n for n in REQUIRED if n not in names]
    assert not missing, missing
    assert sum(n.startswith("aijudge/app/kb/") and n.endswith(".md") for n in names) >= 5


def test_installed_package_resolves_assets_outside_the_clone(installed, tmp_path):
    code = """
import aijudge, aijudge.ui, json
from aijudge.datasets import load_golden, load_injections
from aijudge.app.knowledge_base import load_knowledge_base
print(json.dumps({"pkg": aijudge.__file__, "app": str(aijudge.ui.app_path()),
                  "golden": len(load_golden()), "injections": len(load_injections()), "kb": len(load_knowledge_base())}))
"""
    result = _run(installed, tmp_path, "-c", code)
    assert result.returncode == 0, result.stderr
    import json

    info = json.loads(result.stdout)
    assert info["pkg"].startswith(str(installed)), "imported the source tree instead of the wheel"
    assert info["app"].startswith(str(installed)) and Path(info["app"]).is_file()
    assert info["golden"] > 0 and info["injections"] > 0 and info["kb"] >= 5


def test_installed_seed_runs_the_packaged_suite_into_the_demo_db(installed, tmp_path):
    result = _run(installed, tmp_path, "-m", "aijudge.cli", "seed", "--runs", "1", "--judge-samples", "1")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "seed run 1/1" in result.stdout and " passed" in result.stdout
    demo = tmp_path / "aijudge_demo.db"
    assert demo.is_file()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["aijudge_demo.db"]  # nothing else written into the cwd

    report = _run(installed, tmp_path, "-m", "aijudge.cli", "report", "--database-url", f"sqlite:///{demo}")
    assert report.returncode == 0 and "seed01" in report.stdout


def test_installed_ui_entrypoint_renders(installed, tmp_path):
    pytest.importorskip("streamlit")
    code = """
import aijudge.ui
from streamlit.testing.v1 import AppTest
at = AppTest.from_file(str(aijudge.ui.app_path()), default_timeout=60).run()
assert not at.exception, [e.value for e in at.exception]
print("rendered", aijudge.ui.app_path())
"""
    result = _run(installed, tmp_path, "-c", code, DATABASE_URL=f"sqlite:///{tmp_path / 'empty.db'}")
    assert result.returncode == 0, result.stdout + result.stderr
    assert str(installed) in result.stdout
