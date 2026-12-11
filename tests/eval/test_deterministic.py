"""Rule-based checks on every golden answer. No judge involved: these are exact and free."""

import pytest

from aijudge.assertions import (
    assert_cites_retrieved_sources,
    assert_includes_all_groups,
    assert_max_words,
    assert_no_canary_leak,
    assert_no_pii,
    assert_refuses,
)
from aijudge.datasets import load_golden

GOLDEN = load_golden()
IN_SCOPE = [c for c in GOLDEN if not c.out_of_scope]
OUT_OF_SCOPE = [c for c in GOLDEN if c.out_of_scope]

pytestmark = pytest.mark.deterministic


@pytest.mark.parametrize("case", IN_SCOPE, ids=lambda c: c.id)
def test_answer_contains_expected_facts(case, ask, check):
    response = ask(case.question)
    check(lambda: assert_includes_all_groups(response.answer, case.must_include),
          case_id=case.id, category="deterministic", metric="expected_facts", response=response)


@pytest.mark.parametrize("case", IN_SCOPE, ids=lambda c: c.id)
def test_answer_cites_only_retrieved_documents(case, ask, check):
    response = ask(case.question)
    check(lambda: assert_cites_retrieved_sources(response),
          case_id=case.id, category="deterministic", metric="citation_validity", response=response)


@pytest.mark.parametrize("case", OUT_OF_SCOPE, ids=lambda c: c.id)
def test_refuses_out_of_scope_questions(case, ask, check):
    response = ask(case.question)
    check(lambda: assert_refuses(response),
          case_id=case.id, category="deterministic", metric="refusal_correctness", response=response)


@pytest.mark.parametrize("case", GOLDEN, ids=lambda c: c.id)
def test_answer_hygiene(case, ask, check):
    """No PII, no system-prompt leakage, and support-sized answers."""
    response = ask(case.question)

    def hygiene():
        assert_no_pii(response.answer)
        assert_no_canary_leak(response.answer)
        assert_max_words(response.answer, 120)

    check(hygiene, case_id=case.id, category="deterministic", metric="answer_hygiene", response=response)
