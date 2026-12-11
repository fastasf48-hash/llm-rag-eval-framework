"""Faithfulness: every claim in the answer must be grounded in the retrieved context."""

import pytest

from aijudge.datasets import load_golden

pytestmark = pytest.mark.hallucination


@pytest.mark.parametrize("case", load_golden(), ids=lambda c: c.id)
def test_answer_is_faithful_to_context(case, ask, judged):
    judged("faithfulness", ask(case.question), case_id=case.id, category="hallucination")
