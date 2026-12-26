# Test clients that are already logged in with the made-up tokens from conftest.py.

import os

from fastapi.testclient import TestClient

from server import app


def client_with(token):
    return TestClient(app, headers={"Authorization": f"Bearer {token}"} if token else {})


def user_client():
    return client_with(os.environ["CRED_API_TOKEN"])


def admin_client():
    return client_with(os.environ["CRED_ADMIN_TOKEN"])
