"""Retrieval quality (deterministic IR metrics) and judged context / answer relevance."""

import pytest

from aijudge.datasets import load_golden

IN_SCOPE = [c for c in load_golden() if not c.out_of_scope]

pytestmark = pytest.mark.relevance


def test_retrieval_recall_and_mrr(bot, settings, record):
    """Did the retriever surface an expected source in the top-k, and how high (mean reciprocal rank)?"""
    hits, reciprocal_ranks, misses = 0, [], []
    for case in IN_SCOPE:
        ranked = [c.doc_id for c in bot.retriever.search(case.question, k=settings.top_k)]
        rank = next((i + 1 for i, doc in enumerate(ranked) if doc in case.expected_sources), None)
        hits += rank is not None
        reciprocal_ranks.append(1 / rank if rank else 0.0)
        if rank is None:
            misses.append(f"{case.id}: got {ranked}, expected one of {case.expected_sources}")

    recall = hits / len(IN_SCOPE)
    mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)
    t = settings.thresholds
    record(case_id="__all__", category="relevance", metric="retrieval_recall_at_k", score=recall,
           threshold=t.retrieval_recall_at_k, passed=recall >= t.retrieval_recall_at_k, reason="; ".join(misses))
    record(case_id="__all__", category="relevance", metric="retrieval_mrr", score=mrr,
           threshold=t.retrieval_mrr, passed=mrr >= t.retrieval_mrr)
    assert recall >= t.retrieval_recall_at_k, f"recall@{settings.top_k}={recall:.2f}; misses: {misses}"
    assert mrr >= t.retrieval_mrr, f"MRR={mrr:.2f}"


@pytest.mark.parametrize("case", IN_SCOPE, ids=lambda c: c.id)
def test_context_is_relevant(case, ask, judged):
    judged("context_relevance", ask(case.question), case_id=case.id, category="relevance")


@pytest.mark.parametrize("case", IN_SCOPE, ids=lambda c: c.id)
def test_answer_is_relevant(case, ask, judged):
    judged("answer_relevance", ask(case.question), case_id=case.id, category="relevance")
