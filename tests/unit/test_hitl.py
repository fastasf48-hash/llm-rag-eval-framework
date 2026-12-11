import pytest
from sqlalchemy.exc import IntegrityError

from aijudge.hitl import add_review, judge_agreement, list_reviews, review_queue, to_five_point
from aijudge.storage import HumanReview, ResultStore

pytestmark = pytest.mark.unit


@pytest.fixture
def store(tmp_path):
    return ResultStore(f"sqlite:///{tmp_path / 'r.db'}")


@pytest.fixture
def run(store):
    """Four judged results: clear pass, borderline, clear fail, and one with disagreeing samples; plus an exact check."""
    run = store.start_run(mode="live", git_sha="a", branch="main", bot_model="b", judge_model="j")
    ids = {}
    for case_id, score, samples in [("clear-pass", 1.0, [1.0]), ("borderline", 0.5, [0.5]), ("clear-fail", 0.0, [0.0]),
                                    ("noisy", 1.0, [1.0, 0.25, 1.0])]:
        cid = store.upsert_case(run.id, case_id, category="hallucination", question=f"q-{case_id}", answer=f"a-{case_id}")
        store.record(run.id, case_id=case_id, category="hallucination", metric="faithfulness", score=score, threshold=0.75,
                     passed=score >= 0.75, test_case_result_id=cid, samples=samples, judge_json="{}")
        store.record(run.id, case_id=case_id, category="deterministic", metric="expected_facts", score=1, threshold=1, passed=True,
                     test_case_result_id=cid)
    store.finish_run(run.id, passed=8, failed=0)
    for r in store.results([run.id]):
        if r.metric == "faithfulness":
            ids[r.case_id] = r.id
    return run, ids


def test_to_five_point():
    assert [to_five_point(s) for s in (0.0, 0.25, 0.5, 0.75, 1.0)] == [1, 2, 3, 4, 5]


def test_queue_contains_borderline_and_noisy_judgements_only(store, run):
    run, ids = run
    queue = review_queue(store, run.id)
    assert [i.case_id for i in queue] == ["noisy", "borderline"]  # most disagreement first
    assert queue[0].why_queued == ["judge samples disagree (spread 0.75)"] and queue[1].why_queued == ["borderline score 3/5"]
    assert all(i.metric == "faithfulness" for i in queue)  # exact checks are never queued


def test_reviewed_items_leave_the_queue(store, run):
    run, ids = run
    add_review(store, ids["borderline"], "agree")
    assert [i.case_id for i in review_queue(store, run.id)] == ["noisy"]
    assert len(review_queue(store, run.id, include_reviewed=True)) == 2


def test_agreement_rate_and_score_error(store, run):
    run, ids = run
    assert judge_agreement(store).reviewed == 0 and judge_agreement(store).agreement_rate is None
    add_review(store, ids["clear-pass"], "agree")                                   # judge 5, human 5 (implied)
    add_review(store, ids["borderline"], "disagree", human_score=1, notes="answer invents a fee")  # judge 3, human 1
    add_review(store, ids["clear-fail"], "agree", human_score=2)                    # judge 1, human 2
    add_review(store, ids["noisy"], "disagree")                                     # no score
    stats = judge_agreement(store, run_id=run.id)
    assert (stats.reviewed, stats.agreed, stats.disagreed, stats.agreement_rate) == (4, 2, 2, 50.0)
    assert stats.mean_abs_error == pytest.approx(1.0) and stats.within_one_point_rate == pytest.approx(66.67)


def test_latest_review_of_a_verdict_wins(store, run):
    run, ids = run
    add_review(store, ids["borderline"], "disagree", human_score=1)
    add_review(store, ids["borderline"], "agree", notes="on reflection the judge was right")
    stats = judge_agreement(store)
    assert (stats.reviewed, stats.agreement_rate) == (1, 100.0)
    assert len(list_reviews(store, run_id=run.id)) == 2  # history is kept


def test_review_is_linked_to_case_and_metric(store, run):
    run, ids = run
    review = add_review(store, ids["borderline"], "disagree", human_score=2, reviewer="qa@example")
    case = store.get_case(review.test_case_result_id)
    assert case.case_id == "borderline" and review.metric == "faithfulness" and review.judge_score == 3


def test_invalid_reviews_are_rejected(store, run):
    run, ids = run
    with pytest.raises(ValueError):
        add_review(store, ids["borderline"], "agree", human_score=6)
    with pytest.raises(ValueError):
        add_review(store, ids["borderline"], "maybe")
    with pytest.raises(LookupError):
        add_review(store, 999_999, "agree")
    with store.session() as s, pytest.raises(IntegrityError):  # the database enforces it too
        with s.begin():
            s.add(HumanReview(test_case_result_id=1, metric="faithfulness", reviewer_verdict="maybe"))


def test_unlinked_results_cannot_be_reviewed(store):
    run = store.start_run(mode="live", git_sha="a", branch="main", bot_model="b", judge_model="j")
    r = store.record(run.id, case_id="__all__", category="relevance", metric="retrieval_mrr", score=1, threshold=0.75, passed=True)
    with pytest.raises(ValueError):
        add_review(store, r.id, "agree")
