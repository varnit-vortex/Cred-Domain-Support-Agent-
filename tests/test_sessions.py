# Checks that conversations cannot mix, and that errors do not reveal server details.

import os
import re

import pytest
from fastapi.testclient import TestClient

import server
from memory import CONVERSATIONS_DIR, ConversationMemory
from tests.test_dashboard import HTML

client = TestClient(server.app)
BAD_IDS = ["../../evil", "/etc/passwd", "a/b", "a.b", "", "x" * 65, "name\n", "नाम"]


@pytest.mark.parametrize("session_id", BAD_IDS)
def test_bad_session_ids_are_refused(session_id):
    memory = ConversationMemory()
    before = os.listdir(CONVERSATIONS_DIR)
    assert client.post("/ask", json={"query": "hi", "session_id": session_id}).status_code == 422
    assert client.post("/loan-status", json={"record_id": "CRD-APP-1001", "session_id": session_id}).status_code == 422
    with pytest.raises(ValueError):
        memory.load_history(session_id)
    assert os.listdir(CONVERSATIONS_DIR) == before


def test_callers_without_an_id_get_separate_sessions():
    first, second = (client.post("/ask", json={"query": "hi"}).json() for _ in range(2))
    assert first["session_id"] != second["session_id"]
    assert first["turn_count"] == second["turn_count"] == 1
    again = client.post("/ask", json={"query": "hi", "session_id": first["session_id"]}).json()
    assert again["turn_count"] == 2


def test_errors_do_not_reveal_details(monkeypatch):
    def fail(**kwargs):
        raise OSError("/home/secret/path is broken")
    monkeypatch.setattr(server, "run_agent", fail)
    reply = client.post("/ask", json={"query": "hi"})
    assert reply.status_code == 500
    assert "secret" not in reply.text


def test_dashboard_makes_its_own_session_id():
    assert "session_web_001" not in HTML
    assert re.search(r"session_id: getSessionId\(\)", HTML)
