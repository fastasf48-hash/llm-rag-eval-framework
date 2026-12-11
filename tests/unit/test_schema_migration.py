"""Databases written before schema v2 must open, upgrade in place, and keep their history."""

import sqlite3

import pytest
from sqlalchemy import inspect

from aijudge.config import Thresholds
from aijudge.drift import detect_drift
from aijudge.storage import SCHEMA_VERSION, ResultStore

pytestmark = pytest.mark.unit

V1_DDL = """
CREATE TABLE eval_runs (
    id VARCHAR(36) NOT NULL PRIMARY KEY, started_at DATETIME, finished_at DATETIME, mode VARCHAR(16) NOT NULL,
    git_sha VARCHAR(64) NOT NULL, branch VARCHAR(255) NOT NULL, bot_model VARCHAR(64) NOT NULL, judge_model VARCHAR(64) NOT NULL,
    tests_passed INTEGER NOT NULL, tests_failed INTEGER NOT NULL);
CREATE TABLE metric_results (
    id INTEGER NOT NULL PRIMARY KEY, run_id VARCHAR(36) NOT NULL REFERENCES eval_runs (id), case_id VARCHAR(128) NOT NULL,
    category VARCHAR(32) NOT NULL, metric VARCHAR(64) NOT NULL, score FLOAT NOT NULL, threshold FLOAT NOT NULL,
    passed BOOLEAN NOT NULL, higher_is_better BOOLEAN NOT NULL, reason TEXT NOT NULL, question TEXT NOT NULL,
    answer TEXT NOT NULL, created_at DATETIME);
INSERT INTO eval_runs VALUES ('11111111-old', '2026-12-01 05:00:00', '2026-12-01 05:01:00', 'offline', 'abc', 'main', 'b', 'heuristic', 10, 0);
INSERT INTO metric_results VALUES (1, '11111111-old', 'c1', 'hallucination', 'faithfulness', 0.9, 0.75, 1, 1, '', 'q', 'a', '2026-12-01 05:00:30');
"""


@pytest.fixture
def v1_db(tmp_path):
    path = tmp_path / "v1.db"
    with sqlite3.connect(path) as conn:
        conn.executescript(V1_DDL)
    return path


def test_v1_database_is_upgraded_in_place(v1_db):
    store = ResultStore(f"sqlite:///{v1_db}")
    insp = inspect(store.engine)
    assert {"test_case_results", "human_reviews", "aijudge_schema"} <= set(insp.get_table_names())
    assert {"total_cost_usd", "total_input_tokens"} <= {c["name"] for c in insp.get_columns("eval_runs")}
    assert {"test_case_result_id", "samples_json", "judge_json", "cost_usd"} <= {c["name"] for c in insp.get_columns("metric_results")}
    with sqlite3.connect(v1_db) as conn:
        assert conn.execute("select version from aijudge_schema").fetchone()[0] == SCHEMA_VERSION


def test_old_history_stays_readable_and_usable_as_baseline(v1_db):
    store = ResultStore(f"sqlite:///{v1_db}")
    old = store.resolve_run("11111111")
    assert old.total_cost_usd is None and store.metric_summary(old.id)["faithfulness"]["mean"] == 0.9

    new = store.start_run(mode="offline", git_sha="def", branch="main", bot_model="b", judge_model="heuristic")
    store.record(new.id, case_id="c1", category="hallucination", metric="faithfulness", score=0.7, threshold=0.75, passed=False, samples=[0.7])
    store.finish_run(new.id, passed=0, failed=1)
    report = detect_drift(store, store.get_run(new.id), Thresholds())
    assert report.baseline_run_ids == [old.id]
    assert [m.metric for m in report.regressions] == ["faithfulness"]  # cost has no baseline (old run predates it)


def test_migration_is_idempotent(v1_db):
    ResultStore(f"sqlite:///{v1_db}")
    ResultStore(f"sqlite:///{v1_db}")  # second start-up must not try to add columns again
