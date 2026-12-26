# Checks that AI keys are never written to the request log or kept by the dashboard.
# All keys and identifiers here are made up.

import json

import pytest
from fastapi.testclient import TestClient

import llm_engine
from server import LOG_FILE, app
from tests.test_dashboard import HTML

KEY = "gsk_made_up_key_123"


def log_entry(reply):
    with open(LOG_FILE, encoding="utf-8") as f:
        return next(e for e in map(json.loads, f) if e["trace_id"] == reply.headers["X-Trace-ID"])


@pytest.fixture(autouse=True)
def no_online_calls(monkeypatch):
    monkeypatch.setattr(llm_engine, "call_groq_api_sync", lambda *args: None)


@pytest.mark.parametrize("field", ["api_key", "API_KEY"])
def test_key_is_not_logged(field):
    reply = TestClient(app).post("/ask", json={"query": "hi", "session_id": "s1", "provider": "groq", field: KEY})
    payload = log_entry(reply)["sanitized_payload"]
    assert KEY not in payload
    assert "[SECRET_REDACTED]" in payload
    assert '"query": "hi"' in payload


def test_unreadable_body_is_not_logged():
    reply = TestClient(app).post("/ask", content=f'{{"api_key": "{KEY}"', headers={"Content-Type": "application/json"})
    assert reply.status_code == 422
    assert KEY not in json.dumps(log_entry(reply))


def test_number_hidden_with_json_escapes_is_masked():
    body = b'{"query": "PAN \\u0041BCDE1234F", "session_id": "s1"}'
    reply = TestClient(app).post("/ask", content=body, headers={"Content-Type": "application/json"})
    assert "[PAN_REDACTED]" in log_entry(reply)["sanitized_payload"]


def test_gemini_key_is_not_in_the_address(monkeypatch):
    seen = {}

    class FakeClient:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def post(self, url, **kwargs):
            seen.update(url=url, **kwargs)
            raise RuntimeError("stop here")

    monkeypatch.setattr(llm_engine.httpx, "Client", FakeClient)
    llm_engine.call_gemini_api_sync("q", "s", KEY)
    assert KEY not in seen["url"]
    assert seen["headers"]["x-goog-api-key"] == KEY


def test_dashboard_keeps_key_only_for_the_tab():
    assert "sessionStorage.setItem('cred_api_key'" in HTML
    assert "localStorage.setItem('cred_api_key'" not in HTML
    assert "localStorage.getItem('cred_api_key'" not in HTML
