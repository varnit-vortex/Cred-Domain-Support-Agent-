# Checks that other websites cannot call this API from a visitor's browser.

import json

import pytest
from fastapi.testclient import TestClient

from server import app

OTHER_SITE = "https://other-site.example"


@pytest.mark.parametrize("path", ["/ask", "/loan-status", "/add-document"])
def test_browser_permission_check_is_refused(path):
    reply = TestClient(app).options(path, headers={
        "Origin": OTHER_SITE,
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type",
    })
    assert reply.status_code >= 400
    assert "access-control-allow-origin" not in reply.headers


# Browsers skip the permission check for these content types, so the server must refuse them itself.
@pytest.mark.parametrize("headers", [{"Content-Type": "text/plain"}, {}])
def test_requests_that_skip_the_permission_check_are_refused(headers):
    body = json.dumps({"doc_id": "X1", "title": "t", "topic": "t", "content": "planted"}).encode()
    reply = TestClient(app).post("/add-document", content=body, headers={"Origin": OTHER_SITE, **headers})
    assert reply.status_code == 422


def test_dashboard_on_the_same_server_still_works():
    reply = TestClient(app).post("/loan-status", json={"record_id": "CRD-APP-1001"})
    assert reply.status_code == 200
