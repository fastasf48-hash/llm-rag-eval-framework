import pytest

from aijudge.config import Thresholds
from aijudge.drift import detect_drift
from aijudge.storage import ResultStore

pytestmark = pytest.mark.unit


@pytest.fixture
def store(tmp_path):
    return ResultStore(f"sqlite:///{tmp_path / 'results.db'}")


def _run(store, scores, mode="offline"):
    run = store.start_run(mode=mode, git_sha="abc", branch="main", bot_model="b", judge_model="j")
    for i, s in enumerate(scores):
        store.record(run.id, case_id=f"c{i}", category="hallucination", metric="faithfulness", score=s, threshold=0.75, passed=s >= 0.75)
    store.finish_run(run.id, passed=sum(s >= 0.75 for s in scores), failed=sum(s < 0.75 for s in scores))
    return store.get_run(run.id)


def test_summary_aggregates(store):
    run = _run(store, [1.0, 0.5, 0.75])
    s = store.metric_summary(run.id)["faithfulness"]
    assert s["mean"] == pytest.approx(0.75) and s["min"] == 0.5 and s["pass_rate"] == pytest.approx(2 / 3) and s["count"] == 3


def test_previous_runs_are_scoped_by_mode_and_ordered(store):
    a = _run(store, [1.0])
    _run(store, [0.1], mode="live")
    b = _run(store, [0.9])
    c = _run(store, [0.8])
    assert [r.id for r in store.previous_runs(c, limit=5)] == [b.id, a.id]


def test_unfinished_runs_are_not_used_as_baseline(store):
    _run(store, [1.0])
    store.start_run(mode="offline", git_sha="x", branch="main", bot_model="b", judge_model="j")  # crashed run
    current = _run(store, [0.6])
    report = detect_drift(store, current, Thresholds())
    assert len(report.baseline_run_ids) == 1
    assert report.regressions[0].metric == "faithfulness"
