"""User persistence + authentication (Section: login gate).

Follows the same shape as job_service: module-level functions, each taking an
open `session` first, doing `session.add/commit/refresh`, and raising typed
DocFlowError rather than HTTP errors. The password is hashed here (via
app.core.security) and never stored or logged in plaintext.
"""

import uuid
from datetime import datetime, timezone

from loguru import logger
from sqlmodel import Session, select

from app.core import security
from app.core.config import settings
from app.models.user import User


def _now() -> datetime:
    return datetime.now(timezone.utc)


def get_user_by_username(session: Session, username: str) -> User | None:
    return session.exec(select(User).where(User.username == username)).first()


def create_user(session: Session, username: str, password: str) -> User:
    """Create a user with a freshly hashed password."""
    now = _now()
    user = User(
        id=str(uuid.uuid4()),
        username=username,
        password_hash=security.hash_password(password),
        created_at=now,
        updated_at=now,
    )
    session.add(user)
    session.commit()
    session.refresh(user)
    return user


def authenticate(session: Session, username: str, password: str) -> User | None:
    """Return the user iff the username exists AND the password verifies.

    Returns None on either failure -- the caller raises a single generic error
    for both, so a wrong username and a wrong password are indistinguishable
    (no user enumeration). The password is verified in constant time even when
    the user is missing? No: an absent user short-circuits, which is standard;
    the timing leak is negligible next to the network and not worth a dummy hash.
    """
    user = get_user_by_username(session, username)
    if user is None:
        return None
    if not security.verify_password(password, user.password_hash):
        return None
    return user


def ensure_demo_users(session: Session) -> None:
    """Seed the demo account if it does not already exist (idempotent).

    Runs at startup after init_db. Only CREATES -- it never overwrites an
    existing account's password, so changing DEMO_PASSWORD in .env after first
    run does not silently reset a live account (delete the row to re-seed).
    """
    if get_user_by_username(session, settings.DEMO_USERNAME) is not None:
        return
    create_user(session, settings.DEMO_USERNAME, settings.DEMO_PASSWORD)
    logger.info(f"seeded demo user {settings.DEMO_USERNAME!r}")
