"""Serves the single-page web client and the login page.

The app UI is one static page that talks to the same /api/v1 contract any other
client would use. It now sits behind a login gate: `GET /` redirects to
`/login` unless the request carries a valid session cookie, and `/login` serves
the login page (redirecting to `/` if the user is already signed in). The API
routers enforce the gate themselves (require_user, 401); these two page routes
just choose which HTML to hand a browser so a logged-out visitor lands on the
login screen instead of a dead app.
"""

from pathlib import Path

from fastapi import APIRouter, Depends
from fastapi.responses import HTMLResponse, RedirectResponse

from app.api.deps import current_user_optional
from app.models.user import User

router = APIRouter(tags=["web"])

WEB_DIR = Path(__file__).resolve().parents[1] / "web"
TEMPLATES_DIR = WEB_DIR / "templates"
STATIC_DIR = WEB_DIR / "static"


def _page(name: str) -> HTMLResponse:
    return HTMLResponse((TEMPLATES_DIR / name).read_text(encoding="utf-8"))


@router.get("/", response_class=HTMLResponse, include_in_schema=False)
async def index(user: User | None = Depends(current_user_optional)):
    if user is None:
        return RedirectResponse("/login", status_code=303)
    return _page("index.html")


@router.get("/login", response_class=HTMLResponse, include_in_schema=False)
async def login_page(user: User | None = Depends(current_user_optional)):
    if user is not None:
        return RedirectResponse("/", status_code=303)
    return _page("login.html")
