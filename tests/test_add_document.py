# Checks that a new policy with a dangerous or oversized field is refused.

import pytest
from fastapi.testclient import TestClient

from server import app

GOOD = {"doc_id": "KB-DOC-900", "title": "Test Policy", "topic": "test_policy", "content": "A short test policy."}


@pytest.mark.parametrize("field, value", [
    ("doc_id", "x');alert(1);//"),
    ("doc_id", '"><img src=x onerror=alert(1)>'),
    ("doc_id", "../../evil"),
    ("doc_id", "KB-DOC-900\n"),
    ("doc_id", ""),
    ("topic", "<b>topic</b>"),
    ("title", "x" * 201),
    ("content", ""),
    ("content", "x" * 20001),
])
def test_bad_policy_fields_are_refused(field, value):
    assert TestClient(app).post("/add-document", json={**GOOD, field: value}).status_code == 422
