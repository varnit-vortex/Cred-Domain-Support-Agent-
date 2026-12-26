# Checks the dashboard page's source. The three copies of the page must stay identical:
# static/ is served by the app, the root copy by GitHub Pages, and docs/ is a mirror.

import os
import re

import pytest

from paths import BASE_DIR


def read(path):
    with open(os.path.join(BASE_DIR, path), encoding="utf-8") as f:
        return f.read()


HTML = read("static/index.html")


@pytest.mark.parametrize("copy", ["index.html", "docs/index.html"])
def test_page_copies_are_identical(copy):
    assert read(copy) == HTML


def test_server_text_is_escaped_before_it_enters_the_page():
    text_fields = "record_id|category|status|escalation_reason|answer"
    assert not re.search(r"\$\{(?:ld|data)\.(?:%s)\}" % text_fields, HTML)
    assert "openPolicyModal('${s}')" not in HTML
    assert 'data-doc-id="${escapeHtml(s)}"' in HTML
    assert "replace(/'/g, '&#39;')" in HTML


def test_no_unmeasured_quality_scores():
    for claim in ("98.5", "100% Match", "100% Grounded", "100% Relevant", "Zero Hallucination", "Answer Accuracy"):
        assert claim not in HTML


def test_policy_match_is_not_called_verified():
    assert "groundedness_verified" not in HTML
    assert "Cred Verified" not in HTML
