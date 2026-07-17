"""Result-editor endpoints (Result Editor plan, section 4.4).

The HTTP face of app/services/editor.py: everything the browser overlay editor
needs to view, patch, and regenerate a COMPLETED job's result.pdf. The routes
stay thin -- gates, patch rules, snapshotting and the re-render all live in the
service; here it is only request/response plumbing.

Every handler is a sync `def` on purpose: they do blocking PDF work (raster a
page, re-render a document) and FastAPI runs sync handlers on its threadpool,
so a long re-render never stalls the event loop the way an `async def` doing
CPU work would.
"""

from fastapi import APIRouter, Depends, UploadFile
from fastapi.responses import FileResponse, Response
from sqlmodel import Session

from app.api.schemas import AssetUploadResponse, EditorStateResponse, EditPatchRequest
from app.core.db import get_session
from app.services import editor

router = APIRouter(prefix="/api/v1/documents/{job_id}/editor", tags=["editor"])


@router.get("", response_model=EditorStateResponse)
def get_editor_state(job_id: str, session: Session = Depends(get_session)) -> EditorStateResponse:
    """The editable view of a COMPLETED job: pages, blocks (with `locked`
    computed), the result's page count, whether edits exist, and `rev` (the
    preview cache-buster). 409 when the job is not COMPLETED or was rendered
    on the V1 blank-canvas path."""
    return editor.get_editor_state(session, job_id)


@router.get("/pages/{page_index}/preview")
def get_page_preview(
    job_id: str, page_index: int, session: Session = Depends(get_session)
) -> Response:
    """One result.pdf page as PNG -- the raster the block overlay sits on.
    Served no-store: the client busts its own cache with `?rev=`, and a stale
    preview after a save would silently lie about what is on disk."""
    png = editor.render_page_preview(session, job_id, page_index)
    return Response(content=png, media_type="image/png", headers={"Cache-Control": "no-store"})


@router.post("/assets", status_code=201, response_model=AssetUploadResponse)
def upload_asset(
    job_id: str, file: UploadFile, session: Session = Depends(get_session)
) -> AssetUploadResponse:
    """Store an image (PNG/JPEG, sniffed by magic bytes, 10 MB cap) for a
    later image insert. Returns the asset id an EditPatchRequest references."""
    return AssetUploadResponse(asset_id=editor.save_edit_asset(session, job_id, file.file))


@router.get("/assets/{asset_id}")
def get_asset(
    job_id: str, asset_id: str, session: Session = Depends(get_session)
) -> FileResponse:
    """Serve a previously uploaded editor asset back to the overlay (used to
    display inserted images after a reload)."""
    return FileResponse(str(editor.edit_asset_path(session, job_id, asset_id)))


@router.post("/apply", response_model=EditorStateResponse)
def apply_edits(
    job_id: str, patch: EditPatchRequest, session: Session = Depends(get_session)
) -> EditorStateResponse:
    """Apply updates/deletes/inserts to the persisted UDM and regenerate
    result.pdf from the pristine source. Snapshot-once on the first edit;
    render-to-temp + atomic swap; the response is the fresh editor state (no
    second GET needed). 409 when an edit is already in flight; 422 when the
    patch violates the rules."""
    return editor.apply_edits(session, job_id, patch)


@router.post("/reset", response_model=EditorStateResponse)
def reset_edits(job_id: str, session: Session = Depends(get_session)) -> EditorStateResponse:
    """Discard every edit: restore the pipeline's pristine UDM + result.pdf.
    422 when the job has no saved edits."""
    return editor.reset_edits(session, job_id)
