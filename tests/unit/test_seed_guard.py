"""`aijudge seed` writes to a dedicated demo database by default and never silently pollutes a real one."""

from pathlib import Path

import pytest

from aijudge import cli
from aijudge.seed import (DEMO_DATABASE_URL, SeedTargetNotEmpty, absolute_database_url, check_seed_target, foreign_run_count,
                          seed_runs)
from aijudge.storage import ResultStore

pytestmark = pytest.mark.unit


def _real_run(url: str, branch: str = "main") -> None:
    store = ResultStore(url)
    run = store.start_run(mode="offline", git_sha="abc123", branch=branch, bot_model="m", judge_model="j")
    store.finish_run(run.id, passed=1, failed=0)
    store.engine.dispose()


def test_demo_database_is_separate_from_the_default_results_database():
    from aijudge.config import Settings

    assert DEMO_DATABASE_URL == "sqlite:///aijudge_demo.db"
    assert Settings.model_fields["database_url"].default == "sqlite:///eval_results.db"


def test_relative_sqlite_urls_are_pinned_to_the_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert absolute_database_url("sqlite:///demo.db") == f"sqlite:///{tmp_path / 'demo.db'}"
    assert absolute_database_url(f"sqlite:///{tmp_path}/x.db") == f"sqlite:///{tmp_path}/x.db"
    assert absolute_database_url("sqlite://") == "sqlite://"
    assert absolute_database_url("postgresql://u:p@host/db") == "postgresql://u:p@host/db"


def test_missing_database_is_not_created_by_the_check(tmp_path):
    db = tmp_path / "nope.db"
    assert foreign_run_count(f"sqlite:///{db}") == 0
    assert not db.exists()


def test_guard_counts_only_non_seed_runs(tmp_path):
    url = f"sqlite:///{tmp_path / 'r.db'}"
    _real_run(url, branch="seed")
    assert foreign_run_count(url) == 0
    check_seed_target(url)  # a previously seeded demo database can be topped up
    _real_run(url, branch="main")
    assert foreign_run_count(url) == 1
    with pytest.raises(SeedTargetNotEmpty, match="--force"):
        check_seed_target(url)
    check_seed_target(url, force=True)


def test_seed_refuses_a_real_database_before_running_anything(tmp_path):
    url = f"sqlite:///{tmp_path / 'ci.db'}"
    _real_run(url)
    with pytest.raises(SeedTargetNotEmpty):
        seed_runs(url, runs=1)
    store = ResultStore(url)
    assert [r.branch for r in store.list_runs(limit=10)] == ["main"]  # untouched


def test_cli_seed_defaults_to_demo_db_and_ignores_database_url_env(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    ci_db = tmp_path / "ci.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{ci_db}")
    calls = {}
    monkeypatch.setattr("aijudge.seed.seed_runs", lambda url, **kw: calls.update(url=url, **kw) or [0])
    assert cli.main(["seed", "--runs", "1"]) == 0
    assert calls["url"] == f"sqlite:///{tmp_path / 'aijudge_demo.db'}"
    assert calls["force"] is False
    out = capsys.readouterr().out
    assert "ignoring $DATABASE_URL" in out and "aijudge ui --demo" in out
    assert not ci_db.exists()


def test_cli_seed_refuses_non_empty_database_without_force(tmp_path, capsys):
    url = f"sqlite:///{tmp_path / 'ci.db'}"
    _real_run(url)
    assert cli.main(["seed", "--runs", "1", "--database-url", url]) == 2
    err = capsys.readouterr().err
    assert "Refusing to seed" in err and "--force" in err
    assert len(ResultStore(url).list_runs(limit=10)) == 1


def test_cli_seed_force_appends_to_existing_database(tmp_path):
    url = f"sqlite:///{tmp_path / 'shared.db'}"
    _real_run(url)
    assert cli.main(["seed", "--runs", "1", "--database-url", url, "--force"]) == 0
    branches = sorted(r.branch for r in ResultStore(url).list_runs(limit=10))
    assert branches == ["main", "seed"]


def test_seed_help_documents_the_safe_default(capsys):
    with pytest.raises(SystemExit):
        cli.main(["seed", "--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "aijudge_demo.db" in out and "--force" in out and "$DATABASE_URL is not used" in out


def test_ui_demo_flag_points_at_the_demo_database(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATABASE_URL", "sqlite:///should-not-be-used.db")
    seen = {}
    monkeypatch.setattr("subprocess.call", lambda cmd, env: seen.update(cmd=cmd, env=env) or 0)
    assert cli.main(["ui", "--demo", "--headless"]) == 0
    assert seen["env"]["DATABASE_URL"] == f"sqlite:///{tmp_path / 'aijudge_demo.db'}"
    assert Path(seen["cmd"][seen["cmd"].index("run") + 1]).name == "app.py"
