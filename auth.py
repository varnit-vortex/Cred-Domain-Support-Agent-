# ==============================================================================
# File: auth.py
# What this file does in plain English:
# A demo-level login using two shared passwords ("tokens") set on the server:
# - CRED_API_TOKEN: needed to ask questions and look up loans.
# - CRED_ADMIN_TOKEN: needed to add policies. It also works for everything else.
# If they are not set, protected requests are refused rather than left open.
# These are NOT individual accounts: everyone with the token looks the same to the
# server, and anyone logged in can look up any loan.
# ==============================================================================

import hmac
import os
from typing import Optional

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

MIN_TOKEN_LENGTH = 16
bearer = HTTPBearer(auto_error=False)


# Function: read_token
# Returns the token from the server's settings, or None if it is missing or too short to be safe.
def read_token(setting: str) -> Optional[str]:
    token = os.environ.get(setting, "").strip()
    return token if len(token) >= MIN_TOKEN_LENGTH else None


# Function: is_same
# Compares in constant time, so response speed does not hint at the right token.
def is_same(given: str, expected: Optional[str]) -> bool:
    return expected is not None and hmac.compare_digest(given.encode(), expected.encode())


def refuse_login() -> HTTPException:
    return HTTPException(status_code=401, detail="Please log in with a valid token.", headers={"WWW-Authenticate": "Bearer"})


def not_set_up(setting: str) -> HTTPException:
    return HTTPException(status_code=503, detail=f"Login is not set up on the server ({setting}).")


# Function: require_user
# Lets a request through only with the normal token or the admin token.
def require_user(credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer)) -> None:
    user_token = read_token("CRED_API_TOKEN")
    if user_token is None:
        raise not_set_up("CRED_API_TOKEN")
    given = credentials.credentials if credentials else ""
    if not (is_same(given, user_token) or is_same(given, read_token("CRED_ADMIN_TOKEN"))):
        raise refuse_login()


# Function: require_admin
# Lets a request through only with the admin token, which must differ from the normal one.
def require_admin(credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer)) -> None:
    admin_token = read_token("CRED_ADMIN_TOKEN")
    if admin_token is None or is_same(admin_token, read_token("CRED_API_TOKEN")):
        raise not_set_up("CRED_ADMIN_TOKEN")
    given = credentials.credentials if credentials else ""
    if is_same(given, admin_token):
        return
    if is_same(given, read_token("CRED_API_TOKEN")):
        raise HTTPException(status_code=403, detail="Adding policies needs the admin token.")
    raise refuse_login()
