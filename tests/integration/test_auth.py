"""Integration tests for the login gate, against the real FastAPI app.

Uses a fresh in-memory DB per test (the demo user is seeded by the app's own
lifespan). Unlike the other integration fixtures, this client does NOT auto-log
in -- these tests exercise the gate itself: 401 without a session, real login,
cookie persistence, logout, and the generic wrong-credentials error.
"""

import pytest
from fastapi.testclient import TestClient
from sqlmodel import SQLModel, create_engine
from sqlmodel.pool import StaticPool

from app.core import db
from app.core.config import settings
from app.main import app


@pytest.fixture
def anon_client(tmp_path, monkeypatch):
    test_engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    SQLModel.metadata.create_all(test_engine)
    monkeypatch.setattr(db, "engine", test_engine)
    monkeypatch.setattr(settings, "STORAGE_DIR", str(tmp_path))
    with TestClient(app) as client:
        yield client


def _login(client, username=None, password=None):
    return client.post(
        "/api/v1/auth/login",
        data={
            "username": username or settings.DEMO_USERNAME,
            "password": password or settings.DEMO_PASSWORD,
        },
    )


def test_gated_api_returns_401_without_a_session(anon_client):
    assert anon_client.get("/api/v1/documents/anything").status_code == 401


def test_health_stays_open(anon_client):
    assert anon_client.get("/api/v1/health").status_code == 200


def test_index_redirects_to_login_when_logged_out(anon_client):
    # Don't auto-follow: assert the redirect itself.
    response = anon_client.get("/", follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"] == "/login"


def test_login_page_is_served_when_logged_out(anon_client):
    response = anon_client.get("/login")
    assert response.status_code == 200
    assert "Sign in" in response.text
    assert "demo" in response.text  # the demo-credentials hint


def test_login_with_demo_credentials_sets_a_session_cookie(anon_client):
    response = _login(anon_client)
    assert response.status_code == 200
    assert response.json()["username"] == settings.DEMO_USERNAME
    assert settings.SESSION_COOKIE_NAME in response.cookies


def test_login_then_gated_call_succeeds_and_me_reports_identity(anon_client):
    _login(anon_client)
    # The cookie now rides on the client; a gated call is allowed.
    assert anon_client.get("/api/v1/documents/does-not-exist").status_code == 404  # past the gate -> 404
    me = anon_client.get("/api/v1/auth/me")
    assert me.status_code == 200 and me.json()["username"] == settings.DEMO_USERNAME


def test_wrong_password_is_a_generic_401(anon_client):
    response = _login(anon_client, password="wrong")
    assert response.status_code == 401
    assert response.json()["detail"] == "invalid username or password"
    assert settings.SESSION_COOKIE_NAME not in response.cookies


def test_unknown_user_gives_the_same_generic_401(anon_client):
    response = _login(anon_client, username="nobody", password="whatever")
    assert response.status_code == 401
    assert response.json()["detail"] == "invalid username or password"


def test_logout_revokes_the_session(anon_client):
    _login(anon_client)
    assert anon_client.get("/api/v1/auth/me").status_code == 200
    assert anon_client.post("/api/v1/auth/logout").status_code == 204
    # Cookie cleared + session revoked -> back to 401.
    assert anon_client.get("/api/v1/auth/me").status_code == 401


def test_logged_in_user_visiting_login_is_redirected_to_app(anon_client):
    _login(anon_client)
    response = anon_client.get("/login", follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"] == "/"
