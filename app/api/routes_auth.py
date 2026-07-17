"""Authentication endpoints -- the login gate's API (prefix /api/v1/auth).

Open (not behind require_user): login and logout must be reachable without a
session. `/me` is self-gating -- it returns the caller's identity or 401, which
is how the client confirms it is still signed in.

The session cookie is httpOnly (JS can never read it -> an XSS cannot steal it),
SameSite=Lax (a cross-site POST won't carry it -> basic CSRF mitigation), and
Secure in production (never sent over plain HTTP). Its value is the opaque
AuthSession token; logout deletes the row AND clears the cookie.
"""

from fastapi import APIRouter, Depends, Form, Request, Response
from sqlmodel import Session

from app.api.deps import require_user
from app.api.schemas import AuthUserResponse
from app.core.config import settings
from app.core.db import get_session
from app.core.exceptions import InvalidCredentialsError
from app.models.user import User
from app.services import session_service, user_service

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=settings.SESSION_COOKIE_NAME,
        value=token,
        max_age=settings.SESSION_TTL_HOURS * 3600,
        httponly=True,
        samesite="lax",
        secure=settings.SESSION_COOKIE_SECURE,
        path="/",
    )


@router.post("/login", response_model=AuthUserResponse)
def login(
    response: Response,
    username: str = Form(...),
    password: str = Form(...),
    session: Session = Depends(get_session),
) -> AuthUserResponse:
    """Verify credentials, open a session, and set the cookie. A wrong username
    OR a wrong password yields the SAME generic 401 (no user enumeration)."""
    user = user_service.authenticate(session, username, password)
    if user is None:
        raise InvalidCredentialsError("invalid username or password")
    auth = session_service.create_session(session, user.id)
    _set_session_cookie(response, auth.token)
    return AuthUserResponse(username=user.username)


@router.post("/logout", status_code=204)
def logout(
    request: Request, response: Response, session: Session = Depends(get_session)
) -> Response:
    """Revoke the current session and clear the cookie. Idempotent -- calling it
    without a session still clears the cookie and returns 204."""
    session_service.revoke(session, request.cookies.get(settings.SESSION_COOKIE_NAME))
    response.delete_cookie(key=settings.SESSION_COOKIE_NAME, path="/")
    response.status_code = 204
    return response


@router.get("/me", response_model=AuthUserResponse)
def me(user: User = Depends(require_user)) -> AuthUserResponse:
    """The signed-in user, or 401 if the session is missing/expired."""
    return AuthUserResponse(username=user.username)
