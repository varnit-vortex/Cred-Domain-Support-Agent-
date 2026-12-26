# Checks that the README's evaluation table matches what the evaluation measures.

import os

from evaluate_rag_triad import run_triad_evaluation
from paths import BASE_DIR


def test_readme_shows_the_measured_results():
    with open(os.path.join(BASE_DIR, "README.md"), encoding="utf-8") as f:
        readme = f.read()
    results = run_triad_evaluation()
    rows = {"context": "**Context relevance:**", "grounded": "**Groundedness:**",
            "answer": "**Answer relevance:**", "declined": "Trap questions declined"}
    for check, label in rows.items():
        scored = [r[check] for r in results if r[check] is not None]
        line = next(line for line in readme.splitlines() if label in line and line.startswith("|"))
        assert f"{sum(scored)} of {len(scored)}" in line


def test_readme_makes_no_unsupported_claims():
    with open(os.path.join(BASE_DIR, "README.md"), encoding="utf-8") as f:
        readme = f.read().lower()
    for claim in ("production-grade", "pii-safe", "63 / 63", "100% pass"):
        assert claim not in readme


def test_readme_says_the_login_is_demo_level():
    with open(os.path.join(BASE_DIR, "README.md"), encoding="utf-8") as f:
        assert "demo-level login, not individual user accounts" in f.read()
