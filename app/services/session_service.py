"""Session persistence -- the DB-backed half of the login gate.

A session is an opaque token (app.core.security) mapped to a user with an
expiry. `resolve` is the hot path (called on every gated request via
app/api/deps.require_user): it looks the token up, rejects it if expired, and
returns the user. `revoke` is logout; `purge_expired` is startup housekeeping.
Same service shape as job_service (session-first functions).
"""

from datetime import datetime, timedelta, timezone

from sqlmodel import Session, delete, select

from app.core.config import settings
from app.models.auth_session import AuthSession
from app.models.user import User
from app.core import security


def _now() -> datetime:
    return datetime.now(timezone.utc)


def create_session(session: Session, user_id: str) -> AuthSession:
    """Open a new session for `user_id`, expiring SESSION_TTL_HOURS from now."""
    now = _now()
    auth = AuthSession(
        token=security.new_session_token(),
        user_id=user_id,
        created_at=now,
        expires_at=now + timedelta(hours=settings.SESSION_TTL_HOURS),
    )
    session.add(auth)
    session.commit()
    session.refresh(auth)
    return auth


def resolve(session: Session, token: str | None) -> User | None:
    """The user behind a session token, or None if the token is absent, unknown,
    or expired. An expired row is deleted in passing so it cannot linger."""
    if not token:
        return None
    auth = session.get(AuthSession, token)
    if auth is None:
        return None
    # SQLite may hand back a naive datetime; compare in UTC either way.
    expires = auth.expires_at
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=timezone.utc)
    if expires <= _now():
        session.delete(auth)
        session.commit()
        return None
    return session.get(User, auth.user_id)


def revoke(session: Session, token: str | None) -> None:
    """Delete a session (logout). No-op if the token is missing/unknown."""
    if not token:
        return
    auth = session.get(AuthSession, token)
    if auth is not None:
        session.delete(auth)
        session.commit()


def purge_expired(session: Session) -> int:
    """Delete every expired session; returns how many were removed. Called at
    startup so the table does not accumulate dead rows over a long-lived DB.

    `synchronize_session="fetch"` evaluates the WHERE in SQL (not in Python) and
    evicts the matched rows from the session -- which both keeps the session's
    identity map consistent AND sidesteps the naive/aware datetime clash the
    default in-Python evaluator hits (SQLite returns naive datetimes, `_now()`
    is UTC-aware)."""
    statement = (
        delete(AuthSession)
        .where(AuthSession.expires_at <= _now())
        .execution_options(synchronize_session="fetch")
    )
    result = session.exec(statement)
    session.commit()
    return result.rowcount or 0
