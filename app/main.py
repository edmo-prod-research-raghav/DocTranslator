"""FastAPI app factory + startup wiring (Phase 0)."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlmodel import Session

from app.api import (
    routes_auth,
    routes_batches,
    routes_documents,
    routes_editor,
    routes_health,
    routes_web,
)
from app.api.deps import require_user
from app.core import db
from app.core.db import init_db
from app.core.exceptions import (
    BatchNotFoundError,
    DocFlowError,
    EditConflictError,
    EditNotSupportedError,
    EditRenderError,
    EditValidationError,
    FileTooLargeError,
    InvalidCredentialsError,
    InvalidJobTransitionError,
    JobNotCompleteError,
    JobNotFoundError,
    UnauthorizedError,
    UnsupportedFileTypeError,
    UnsupportedLanguageError,
)
from app.core.logging import configure_logging
from app.services import session_service, user_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    init_db()
    # Seed the demo account (idempotent) and clear any expired sessions, now
    # that the User/AuthSession tables exist.
    with Session(db.engine) as session:
        user_service.ensure_demo_users(session)
        session_service.purge_expired(session)
    yield


def _register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(JobNotFoundError)
    async def _handle_not_found(request: Request, exc: JobNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(BatchNotFoundError)
    async def _handle_batch_not_found(request: Request, exc: BatchNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(JobNotCompleteError)
    async def _handle_not_complete(request: Request, exc: JobNotCompleteError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(InvalidJobTransitionError)
    async def _handle_invalid_transition(request: Request, exc: InvalidJobTransitionError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(FileTooLargeError)
    async def _handle_file_too_large(request: Request, exc: FileTooLargeError) -> JSONResponse:
        return JSONResponse(status_code=413, content={"detail": str(exc)})

    @app.exception_handler(UnsupportedFileTypeError)
    async def _handle_unsupported_file_type(request: Request, exc: UnsupportedFileTypeError) -> JSONResponse:
        return JSONResponse(status_code=415, content={"detail": str(exc)})

    @app.exception_handler(UnsupportedLanguageError)
    async def _handle_unsupported_language(request: Request, exc: UnsupportedLanguageError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(EditNotSupportedError)
    async def _handle_edit_not_supported(request: Request, exc: EditNotSupportedError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(EditConflictError)
    async def _handle_edit_conflict(request: Request, exc: EditConflictError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(EditValidationError)
    async def _handle_edit_validation(request: Request, exc: EditValidationError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(EditRenderError)
    async def _handle_edit_render(request: Request, exc: EditRenderError) -> JSONResponse:
        return JSONResponse(status_code=500, content={"detail": str(exc)})

    @app.exception_handler(UnauthorizedError)
    async def _handle_unauthorized(request: Request, exc: UnauthorizedError) -> JSONResponse:
        return JSONResponse(status_code=401, content={"detail": str(exc)})

    @app.exception_handler(InvalidCredentialsError)
    async def _handle_invalid_credentials(request: Request, exc: InvalidCredentialsError) -> JSONResponse:
        return JSONResponse(status_code=401, content={"detail": str(exc)})

    @app.exception_handler(DocFlowError)
    async def _handle_docflow_error(request: Request, exc: DocFlowError) -> JSONResponse:
        return JSONResponse(status_code=500, content={"detail": str(exc)})


def create_app() -> FastAPI:
    app = FastAPI(title="DocFlow", lifespan=lifespan)
    _register_exception_handlers(app)
    app.include_router(routes_health.router)
    app.include_router(routes_auth.router)
    # The whole document/editor API is gated: every route in these routers runs
    # `require_user` first and 401s without a valid session. Health and auth stay
    # open; the web routes (routes_web) do their own redirect-to-login instead.
    gated = [Depends(require_user)]
    app.include_router(routes_documents.router, dependencies=gated)
    app.include_router(routes_batches.router, dependencies=gated)
    app.include_router(routes_editor.router, dependencies=gated)
    app.include_router(routes_web.router)
    app.mount("/static", StaticFiles(directory=routes_web.STATIC_DIR), name="static")
    # The bundled Noto faces the in-place renderer embeds. Served so the result
    # editor's LIVE PREVIEW wraps text with the SAME font the server will draw
    # -- a far truer approximation than a system-font stand-in. Optional: a
    # checkout without the font assets still runs (the CSS falls back).
    font_dir = Path(__file__).resolve().parents[1] / "assets" / "fonts"
    if font_dir.is_dir():
        app.mount("/fonts", StaticFiles(directory=str(font_dir)), name="fonts")
    return app


app = create_app()
