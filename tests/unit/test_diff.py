import json

import pytest

from aijudge.cli import main
from aijudge.diff import classify, diff_runs
from aijudge.storage import ResultStore

pytestmark = pytest.mark.unit


@pytest.fixture
def store(tmp_path):
    return ResultStore(f"sqlite:///{tmp_path / 'r.db'}")


def _run(store, cases):
    """cases: {case_id: {"latency": ms, "faithfulness": score, "expected_facts": bool}}"""
    run = store.start_run(mode="offline", git_sha="a", branch="main", bot_model="b", judge_model="j")
    for case_id, spec in cases.items():
        cid = store.upsert_case(run.id, case_id, category="golden", answer=spec.get("answer", ""), latency_ms=spec["latency"], bot_cost_usd=0.001)
        if "faithfulness" in spec:
            store.record(run.id, case_id=case_id, category="hallucination", metric="faithfulness", score=spec["faithfulness"],
                         threshold=0.75, passed=spec["faithfulness"] >= 0.75, test_case_result_id=cid, judge_json="{}", samples=[spec["faithfulness"]])
        if "expected_facts" in spec:
            ok = spec["expected_facts"]
            store.record(run.id, case_id=case_id, category="deterministic", metric="expected_facts", score=int(ok), threshold=1, passed=ok,
                         test_case_result_id=cid)
        store.record(run.id, case_id=case_id, category="latency", metric="latency_ms", score=spec["latency"], threshold=1000,
                     passed=spec["latency"] <= 1000, higher_is_better=False, test_case_result_id=cid)
    store.finish_run(run.id, passed=1, failed=0)
    return run


@pytest.fixture
def two_runs(store):
    a = _run(store, {
        "stays-good": {"latency": 100, "faithfulness": 1.0, "expected_facts": True},
        "breaks": {"latency": 100, "faithfulness": 1.0, "expected_facts": True, "answer": "30 minutes [password_reset]"},
        "gets-fixed": {"latency": 100, "faithfulness": 0.5, "expected_facts": False},
        "stays-bad": {"latency": 100, "faithfulness": 0.25, "expected_facts": True},
        "dropped": {"latency": 100, "faithfulness": 1.0},
    })
    b = _run(store, {
        "stays-good": {"latency": 90, "faithfulness": 0.9, "expected_facts": True},
        "breaks": {"latency": 250, "faithfulness": 0.5, "expected_facts": False, "answer": "24 hours"},
        "gets-fixed": {"latency": 100, "faithfulness": 1.0, "expected_facts": True},
        "stays-bad": {"latency": 100, "faithfulness": 0.5, "expected_facts": True},
        "added": {"latency": 100, "faithfulness": 1.0},
    })
    return a, b


@pytest.mark.parametrize("a,b,status", [(True, False, "REGRESSION"), (False, True, "IMPROVEMENT"), (True, True, "UNCHANGED_PASS"), (False, False, "UNCHANGED_FAIL")])
def test_classify(a, b, status):
    assert classify(a, b) == status


def test_diff_classifies_every_shared_case(store, two_runs):
    diff = diff_runs(store, *(r.id for r in two_runs))
    status = {c.case_id: c.status for c in diff.cases}
    assert status == {"stays-good": "UNCHANGED_PASS", "breaks": "REGRESSION", "gets-fixed": "IMPROVEMENT", "stays-bad": "UNCHANGED_FAIL"}
    assert diff.only_in_a == ["dropped"] and diff.only_in_b == ["added"]
    assert diff.counts == {"REGRESSION": 1, "IMPROVEMENT": 1, "UNCHANGED_FAIL": 1, "UNCHANGED_PASS": 1}
    assert diff.cases[0].status == "REGRESSION"  # regressions are listed first


def test_diff_reports_exact_deltas_and_flipped_checks(store, two_runs):
    diff = diff_runs(store, *(r.id for r in two_runs))
    breaks = next(c for c in diff.cases if c.case_id == "breaks")
    faith = next(m for m in breaks.metrics if m.metric == "faithfulness")
    assert (faith.score_a, faith.score_b, faith.delta, faith.exact_check) == (1.0, 0.5, -0.5, False)
    assert breaks.latency_delta_ms == 150 and breaks.changed_checks == ["expected_facts: PASS → FAIL"]
    assert (breaks.answer_a, breaks.answer_b) == ("30 minutes [password_reset]", "24 hours")
    stays_good = next(c for c in diff.cases if c.case_id == "stays-good")
    assert stays_good.changed_checks == [] and stays_good.score_changes[0].delta == pytest.approx(-0.1)


def test_diff_accepts_id_prefixes(store, two_runs):
    a, b = two_runs
    assert diff_runs(store, a.id[:8], b.id[:8]).run_b == b.id


def test_cli_diff_text_json_and_exit_code(store, two_runs, capsys):
    a, b = two_runs
    url = str(store.engine.url)
    assert main(["diff", a.id[:8], b.id[:8], "--database-url", url]) == 0
    out = capsys.readouterr().out
    assert "REGRESSION      breaks" in out and "expected_facts: PASS → FAIL" in out and "faithfulness: 1.000 → 0.500 (-0.500)" in out

    assert main(["diff", a.id, b.id, "--database-url", url, "--json", "--regressions-only"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [c["case_id"] for c in payload["cases"]] == ["breaks"]

    assert main(["diff", a.id, b.id, "--database-url", url, "--fail-on-regression"]) == 1
    assert main(["diff", b.id, b.id, "--database-url", url, "--fail-on-regression"]) == 0


def test_cli_diff_accepts_latest_and_previous(store, two_runs, capsys):
    url = str(store.engine.url)
    assert main(["diff", "previous", "latest", "--database-url", url, "--fail-on-regression"]) == 1
    assert "breaks" in capsys.readouterr().out


def test_cli_diff_with_too_few_runs_is_a_no_op(tmp_path, capsys):
    assert main(["diff", "previous", "latest", "--database-url", f"sqlite:///{tmp_path / 'empty.db'}"]) == 0
    assert "Not enough finished runs" in capsys.readouterr().out
