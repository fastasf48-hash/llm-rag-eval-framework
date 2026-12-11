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


def test_case_rows_link_metrics_and_roll_up_usage(store):
    run = store.start_run(mode="offline", git_sha="abc", branch="main", bot_model="b", judge_model="j")
    case_id = store.upsert_case(run.id, "c1", category="hallucination", question="q", answer="a", latency_ms=12.0,
                                contexts=[{"doc_id": "d", "text": "t"}], expected={"must_include": [["x"]]},
                                bot_input_tokens=100, bot_output_tokens=10, bot_cost_usd=0.001)
    assert store.upsert_case(run.id, "c1", category="relevance") == case_id  # one row per case per run
    for metric, cost in (("faithfulness", 0.002), ("answer_relevance", 0.003)):
        store.record(run.id, case_id="c1", category="x", metric=metric, score=1.0, threshold=0.5, passed=True,
                     test_case_result_id=case_id, samples=[1.0, 1.0, 1.0], judge_json="{}", input_tokens=50, output_tokens=5, cost_usd=cost)
    store.record(run.id, case_id="c1", category="x", metric="expected_facts", score=1, threshold=1, passed=True, test_case_result_id=case_id)
    store.finish_run(run.id, passed=3, failed=0)

    case = store.get_case(case_id)
    assert (case.judge_input_tokens, case.judge_output_tokens) == (100, 10)
    assert case.judge_cost_usd == pytest.approx(0.005) and case.total_cost_usd == pytest.approx(0.006)
    assert case.contexts[0]["doc_id"] == "d" and case.expected["must_include"] == [["x"]]
    run = store.get_run(run.id)
    assert run.total_cost_usd == pytest.approx(0.006) and run.bot_cost_usd == pytest.approx(0.001)
    assert (run.total_input_tokens, run.total_output_tokens) == (200, 20)
    judged = [r for r in store.results([run.id]) if r.is_judged]
    assert len(judged) == 2 and judged[0].samples == [1.0, 1.0, 1.0]


def test_resolve_run_by_prefix(store):
    run = _run(store, [1.0])
    assert store.resolve_run(run.id[:8]).id == run.id
    with pytest.raises(LookupError):
        store.resolve_run("zzzz")
