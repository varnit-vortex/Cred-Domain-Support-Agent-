# Checks that the offline answer comes from the policy that was found, not from
# loose keywords in the question. The first four questions used to get the wrong policy.

import re

import pytest

from graph import run_agent
from knowledge_base import KNOWLEDGE_BASE_DOCS
from llm_engine import TOPIC_ANSWERS


@pytest.mark.parametrize("question, source, fact", [
    ("What is the interest rate for a personal loan?", "KB-DOC-007", "10.50%"),
    ("What minimum balance applies to salary accounts?", "KB-DOC-009", "₹0 minimum balance"),
    ("What documents does an NRI need to open an NRE account?", "KB-DOC-012", "NRE"),
    ("How do I dispute a credit card fee fraud?", "KB-DOC-005", "72 hours"),
    ("What mandates are supported for joint accounts?", "KB-DOC-011", "Either or Survivor"),
])
def test_answer_matches_the_policy_found(question, source, fact):
    reply = run_agent(question, session_id="answers", provider="mock")
    assert reply["sources"][0] == source
    assert fact in reply["answer"]


def test_every_number_in_a_ready_made_answer_is_in_its_policy():
    words = {"two": "2", "three": "3", "five": "5", "seven": "7", "six": "6", "zero": "0", "total": "100"}
    for doc in KNOWLEDGE_BASE_DOCS:
        if doc["topic"] not in TOPIC_ANSWERS:
            continue
        policy = doc["content"].lower().replace("completely exempt", "zero")
        for word, digit in words.items():
            policy = re.sub(rf"\b{word}\b", digit, policy)
        allowed = {float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", policy)}
        for fact in TOPIC_ANSWERS[doc["topic"]][1]:
            for number in re.findall(r"\d[\d,]*(?:\.\d+)?", fact):
                assert float(number.replace(",", "")) in allowed, f"{doc['doc_id']}: {number} in '{fact}'"
