# Checks that the evaluation can really fail, and that the dashboard shows its latest results.

import json

import pytest

import evaluate_rag_triad as evaluation
from tests.test_dashboard import HTML

RATE_QUESTION = next(q for q in evaluation.TRIAD_TEST_SET if q["id"] == "Q16")
TRAP_QUESTION = next(q for q in evaluation.TRIAD_TEST_SET if q["id"] == "Q13")


def pretend_answer(monkeypatch, answer, sources, first_doc):
    monkeypatch.setattr(evaluation, "ask_offline", lambda query: {
        "intent": "POLICY_RAG", "raw_answer": answer, "sources": sources,
        "retrieved_chunks": [{"doc_id": first_doc}],
    })


@pytest.mark.parametrize("answer, first_doc, failed_check", [
    ("Personal loans cost 10.50% to 18.00%.", "KB-DOC-001", "context"),
    ("Personal loans cost 10.50% to 18.00%, or 3% if you ask nicely.", "KB-DOC-007", "grounded"),
    ("Personal loans are free and never need repaying.", "KB-DOC-007", "answer"),
])
def test_wrong_answers_fail(monkeypatch, answer, first_doc, failed_check):
    pretend_answer(monkeypatch, answer, ["KB-DOC-007"], first_doc)
    result = evaluation.evaluate_question(RATE_QUESTION)
    assert [c for c in ("context", "grounded", "answer") if result[c] is False] == [failed_check]


def test_answering_a_trap_question_fails(monkeypatch):
    pretend_answer(monkeypatch, "Use flour and water.", ["KB-DOC-001"], "KB-DOC-001")
    assert evaluation.evaluate_question(TRAP_QUESTION)["declined"] is False


def test_dashboard_shows_exactly_what_was_measured():
    line = evaluation.RESULTS_LINE.search(HTML).group(0)
    shown = json.loads(line[len("const EVAL_RESULTS = "):-1])
    assert shown == evaluation.run_triad_evaluation()
