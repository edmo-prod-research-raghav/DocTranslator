"""Unit tests for the auth services (user_service + session_service).

Runs against an in-memory SQLite engine, independent of the API layer.
"""

from datetime import timedelta

import pytest
from sqlmodel import Session, SQLModel, create_engine
from sqlmodel.pool import StaticPool

from app.models.auth_session import AuthSession  # noqa: F401 -- register the table
from app.models.user import User  # noqa: F401 -- register the table
from app.services import session_service, user_service


@pytest.fixture
def session():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        yield session


# --- user_service ----------------------------------------------------------


def test_authenticate_succeeds_with_correct_password(session):
    user_service.create_user(session, "alice", "hunter2")
    user = user_service.authenticate(session, "alice", "hunter2")
    assert user is not None and user.username == "alice"


def test_authenticate_fails_on_wrong_password(session):
    user_service.create_user(session, "alice", "hunter2")
    assert user_service.authenticate(session, "alice", "nope") is None


def test_authenticate_fails_on_unknown_user(session):
    assert user_service.authenticate(session, "ghost", "whatever") is None


def test_password_is_stored_hashed_not_plaintext(session):
    user = user_service.create_user(session, "bob", "plaintext")
    assert "plaintext" not in user.password_hash
    assert user.password_hash.startswith("pbkdf2_sha256$")


def test_ensure_demo_users_is_idempotent(session, monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "DEMO_USERNAME", "demo")
    monkeypatch.setattr(settings, "DEMO_PASSWORD", "demo1234")
    user_service.ensure_demo_users(session)
    user_service.ensure_demo_users(session)  # second call must not duplicate/raise
    assert user_service.authenticate(session, "demo", "demo1234") is not None


# --- session_service -------------------------------------------------------


def test_session_round_trip(session):
    user = user_service.create_user(session, "carol", "pw")
    auth = session_service.create_session(session, user.id)
    resolved = session_service.resolve(session, auth.token)
    assert resolved is not None and resolved.id == user.id


def test_resolve_rejects_unknown_and_empty_tokens(session):
    assert session_service.resolve(session, None) is None
    assert session_service.resolve(session, "") is None
    assert session_service.resolve(session, "never-issued") is None


def test_revoke_ends_the_session(session):
    user = user_service.create_user(session, "dave", "pw")
    auth = session_service.create_session(session, user.id)
    session_service.revoke(session, auth.token)
    assert session_service.resolve(session, auth.token) is None


def test_expired_session_is_rejected_and_purged(session):
    user = user_service.create_user(session, "erin", "pw")
    auth = session_service.create_session(session, user.id)
    # Force it into the past.
    auth.expires_at = auth.created_at - timedelta(hours=1)
    session.add(auth)
    session.commit()

    assert session_service.resolve(session, auth.token) is None  # expired
    # resolve deleted the dead row in passing.
    assert session.get(AuthSession, auth.token) is None


def test_purge_expired_removes_only_expired(session):
    user = user_service.create_user(session, "frank", "pw")
    live = session_service.create_session(session, user.id)
    dead = session_service.create_session(session, user.id)
    dead.expires_at = dead.created_at - timedelta(hours=1)
    session.add(dead)
    session.commit()
    # Capture tokens as plain strings BEFORE the bulk delete expires the ORM
    # objects (accessing a deleted object's attributes would raise).
    live_token, dead_token = live.token, dead.token

    removed = session_service.purge_expired(session)
    assert removed == 1
    assert session.get(AuthSession, live_token) is not None
    assert session.get(AuthSession, dead_token) is None
