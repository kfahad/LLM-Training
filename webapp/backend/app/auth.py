"""Minimal single-user token auth.

If APP_PASSWORD is set, the API requires a bearer token obtained from /api/login.
If it's empty/unset, auth is disabled (frictionless local use). The token is a
stateless HMAC — fine for one user; swap for real sessions/JWT if you add accounts.
"""
import hashlib
import hmac
import os

APP_PASSWORD = os.getenv("APP_PASSWORD", "").strip()
APP_SECRET = os.getenv("APP_SECRET", "").strip() or "dev-insecure-secret-change-me"
AUTH_ENABLED = bool(APP_PASSWORD)


def expected_token() -> str:
    return hmac.new(APP_SECRET.encode(), b"llm-course-auth-v1", hashlib.sha256).hexdigest()


def verify_password(pw: str) -> bool:
    return AUTH_ENABLED and hmac.compare_digest(pw or "", APP_PASSWORD)


def verify_token(token: str) -> bool:
    if not AUTH_ENABLED:
        return True
    return bool(token) and hmac.compare_digest(token, expected_token())
