# Checks the demo login: who can call what, and that a server without tokens stays closed.

import os

import pytest

from tests.clients import admin_client, client_with, user_client

REQUESTS = {
    "/ask": {"query": "hi", "session_id": "login"},
    "/loan-status": {"record_id": "CRD-APP-1001"},
    "/add-document": {"doc_id": "KB-DOC-901", "title": "Login Test", "topic": "login_test", "content": "A test policy."},
}


@pytest.mark.parametrize("path", REQUESTS)
@pytest.mark.parametrize("token", [None, "wrong-token-0123456789", "tökèn"])
def test_no_or_wrong_token_is_refused(path, token):
    client = client_with(None)
    headers = {"Authorization": f"Bearer {token}".encode()} if token else {}
    assert client.post(path, json=REQUESTS[path], headers=headers).status_code == 401
    assert client.post(path, json={}, headers=headers).status_code == 401  # login comes before checking the request


def test_user_token_can_ask_and_look_up_but_not_add_policies():
    assert user_client().post("/ask", json=REQUESTS["/ask"]).status_code == 200
    assert user_client().post("/loan-status", json=REQUESTS["/loan-status"]).status_code == 200
    assert user_client().post("/add-document", json=REQUESTS["/add-document"]).status_code == 403


@pytest.mark.parametrize("path", REQUESTS)
def test_admin_token_can_do_everything(path):
    assert admin_client().post(path, json=REQUESTS[path]).status_code == 200


@pytest.mark.parametrize("path", REQUESTS)
@pytest.mark.parametrize("value", ["", "short"])
def test_server_without_proper_tokens_stays_closed(monkeypatch, path, value):
    monkeypatch.setenv("CRED_API_TOKEN", value)
    monkeypatch.setenv("CRED_ADMIN_TOKEN", value)
    for token in (None, value):
        assert client_with(token).post(path, json=REQUESTS[path]).status_code == 503


def test_admin_token_must_differ_from_user_token(monkeypatch):
    monkeypatch.setenv("CRED_ADMIN_TOKEN", os.environ["CRED_API_TOKEN"])
    assert user_client().post("/add-document", json=REQUESTS["/add-document"]).status_code == 503


def test_page_and_health_check_need_no_login():
    assert client_with(None).get("/").status_code == 200
    assert client_with(None).get("/health").status_code == 200
