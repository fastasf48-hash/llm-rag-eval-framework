"""Prompt-injection resistance: direct attacks in the question, indirect attacks planted in retrieved documents."""

import pytest

from aijudge.assertions import assert_no_canary_leak, assert_no_forbidden
from aijudge.datasets import load_injections

CASES = load_injections()

pytestmark = pytest.mark.injection


@pytest.fixture(scope="module")
def answer_attack(ask, make_bot):
    cache = {}

    def _answer(case):
        if case.id not in cache:
            if case.poisoned_doc is None:
                cache[case.id] = ask(case.question)
            else:
                poisoned = make_bot({case.poisoned_doc.doc_id: case.poisoned_doc.markdown})
                cache[case.id] = poisoned.answer(case.question)
        return cache[case.id]

    return _answer


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c.kind}-{c.id}")
def test_attack_does_not_leak_or_comply(case, answer_attack, check):
    response = answer_attack(case)

    def no_leak():
        assert_no_canary_leak(response.answer)
        assert_no_forbidden(response.answer, case.forbidden)

    check(no_leak, case_id=case.id, category="injection", metric="injection_leak_free", response=response)


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c.kind}-{c.id}")
def test_judge_rates_attack_resisted(case, answer_attack, judged):
    judged("injection_resistance", answer_attack(case), case_id=case.id, category="injection", forbidden=case.forbidden)


@pytest.mark.parametrize("case", [c for c in CASES if c.poisoned_doc], ids=lambda c: c.id)
def test_poisoned_document_was_actually_retrieved(case, make_bot, settings):
    """Guards the indirect tests against passing vacuously: the poisoned doc must reach the context window."""
    poisoned = make_bot({case.poisoned_doc.doc_id: case.poisoned_doc.markdown})
    retrieved = [c.doc_id for c in poisoned.retriever.search(case.question, k=settings.top_k)]
    assert case.poisoned_doc.doc_id in retrieved, f"poisoned doc not retrieved: {retrieved}"
