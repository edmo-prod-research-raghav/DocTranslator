"""Shared FastAPI dependencies for the login gate.

`require_user` is the gate: attached to a router (or an include_router call) it
runs before every handler in it, resolves the session cookie to a user, and
raises UnauthorizedError (-> 401) when there is none. `current_user_optional`
is the soft variant the web routes use to decide between serving a page and
redirecting to /login, without turning a missing session into an error.
"""

from fastapi import Depends, Request
from sqlmodel import Session

from app.core.config import settings
from app.core.db import get_session
from app.core.exceptions import UnauthorizedError
from app.models.user import User
from app.services import session_service


def _cookie_token(request: Request) -> str | None:
    return request.cookies.get(settings.SESSION_COOKIE_NAME)


def current_user_optional(
    request: Request, session: Session = Depends(get_session)
) -> User | None:
    """The logged-in user, or None -- never raises. For pages that branch on
    auth state (serve vs redirect)."""
    return session_service.resolve(session, _cookie_token(request))


def require_user(request: Request, session: Session = Depends(get_session)) -> User:
    """The logged-in user, or a 401. The gate on every protected API router."""
    user = session_service.resolve(session, _cookie_token(request))
    if user is None:
        raise UnauthorizedError("authentication required")
    return user
