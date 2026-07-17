"""The human-in-the-loop result editor (Result Editor plan, section 4.3).

After a job COMPLETES, the user can correct the produced result.pdf: move a
block, retype its text, restyle it, add a text box or an image, erase a block.
The architecture is a UDM ROUND-TRIP: the browser edits an overlay view of the
persisted UDM; this service patches that UDM and re-runs the in-place renderer
from the PRISTINE source.pdf -- which is deterministic and costs nothing
(no Textract, no LLM). That is the whole trick: DocFlow already owns the
internal document model that commercial PDF editors have to reconstruct.

Contracts this service enforces (the traps the plan is built around):

  * MOVE edits `bbox`, NEVER `origin`. The renderer erases the source at
    `origin` and draws the translation at `bbox` (common.place_rect), so a
    move means "erase there, draw here" -- exactly once, deliberately.
  * ERASE/DELETE ARE TOMBSTONES for pipeline blocks: `html.text_of()` falls
    back from an empty translated_text to the SOURCE text, and a removed
    block's source ink would never be erased. So both text fields are
    blanked and the block stays. (An `inserted` block has no source ink and
    IS genuinely removed.)
  * LOCKED blocks -- protected artwork (seals/signatures/figures) that is not
    editor-inserted -- reject every update. V2's authenticity story survives
    the human.
  * RE-RENDER HYGIENE: degraded/fit_scale are reset on every block before
    each render (degraded APPENDS on the renderer side and would otherwise
    accumulate), and every typography edit rebuilds Typography with
    leading=None (a stale leading overrides the new size's line pitch).
  * CRASH SAFETY: render to result.pdf.tmp + os.replace; the UDM is saved
    only AFTER the successful swap; the pristine snapshot is taken BEFORE the
    first mutation. A failed render leaves the last good state untouched.
  * STATUS IS NEVER TRANSITIONED. COMPLETED is terminal in the job state
    machine; editing happens inside it, and the job stays downloadable
    throughout.

Deliberately does NOT import the orchestrator (that would invite an import
cycle through the pipeline); the two-line UDM I/O helpers are duplicated here
with the same explicit UTF-8 the orchestrator uses.
"""

import os
import re
import shutil
import threading
import uuid
from pathlib import Path
from typing import BinaryIO

import fitz
from loguru import logger
from sqlmodel import Session

from app.api.schemas import (
    BlockInsert,
    BlockUpdate,
    EditorBBox,
    EditorBlock,
    EditorPage,
    EditorStateResponse,
    EditorTypography,
    EditPatchRequest,
)
from app.core.config import settings
from app.core.exceptions import (
    EditConflictError,
    EditNotSupportedError,
    EditRenderError,
    EditValidationError,
    FileTooLargeError,
    JobNotCompleteError,
    JobNotFoundError,
    UnsupportedFileTypeError,
)
from app.models.job import Job, JobStatus
from app.models.udm import (
    Block,
    BlockType,
    BoundingBox,
    Typography,
    UDMDocument,
    validate_udm,
)
from app.pipeline.render_inplace import fonts, render_inplace
from app.services import job_service, storage

# The working UDM holds text in its original script -- explicit UTF-8, exactly
# as the orchestrator's I/O does (cp1252 would mangle accents on Windows).
_ENCODING = "utf-8"

_PREVIEW_DPI = 144  # 2x CSS pixels on a ~800px column: crisp, ~150-400 KB/page

_PRISTINE_UDM = "udm.pristine.json"
_PRISTINE_RESULT = "result.pristine.pdf"

# Image assets uploaded through the editor. Sniffed by magic bytes, not by
# extension or Content-Type (both are client-controlled claims).
_ASSET_MAX_BYTES = 10 * 1024 * 1024
_ASSET_CHUNK = 1024 * 1024
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_JPEG_MAGIC = b"\xff\xd8\xff"
# Strict shape: no separators, no traversal -- an asset id is a filename WE minted.
_ASSET_ID_RE = re.compile(r"^edit-[0-9a-f]{32}\.(png|jpg)$")

# Same tolerance validate_udm applies to bbox-vs-page bounds.
_PAGE_TOLERANCE_PT = 1.0

# --- concurrency -------------------------------------------------------
#
# One non-blocking lock per job: two saves for the SAME job must not interleave
# (409, not a queue -- the second editor tab should refresh, not silently
# double-render). A semaphore sized like the pipeline's own bounds how many
# re-renders run at once across ALL jobs.

_locks_guard = threading.Lock()
_job_locks: dict[str, threading.Lock] = {}
_render_semaphore = threading.Semaphore(settings.MAX_CONCURRENT_JOBS)


def _lock_for(job_id: str) -> threading.Lock:
    with _locks_guard:
        return _job_locks.setdefault(job_id, threading.Lock())


# --- gates -------------------------------------------------------------


def _require_completed(session: Session, job_id: str) -> Job:
    job = job_service.get_job(session, job_id)  # raises JobNotFoundError -> 404
    if job.status != JobStatus.COMPLETED:
        raise JobNotCompleteError(
            f"job {job_id} is not COMPLETED (status={job.status.value}); "
            "a result can be edited only after the pipeline finishes"
        )
    return job


def _editable_document(session: Session, job_id: str) -> UDMDocument:
    """The persisted UDM of a job whose result CAN be edited in place, or the
    typed error explaining why not."""
    _require_completed(session, job_id)
    if not storage.udm_path(job_id).is_file():
        raise EditNotSupportedError(f"job {job_id} has no persisted UDM on disk")
    document = _load_udm(job_id)
    if not document.source_pdf or not Path(document.source_pdf).is_file():
        raise EditNotSupportedError(
            "this job was rendered on the V1 blank-canvas path (no source.pdf); "
            "only in-place-rendered results can be edited"
        )
    return document


# --- UDM I/O (mirrors orchestrator._load_udm/_save_udm) ----------------


def _load_udm(job_id: str) -> UDMDocument:
    return UDMDocument.model_validate_json(storage.udm_path(job_id).read_text(encoding=_ENCODING))


def _save_udm(job_id: str, document: UDMDocument) -> None:
    storage.udm_path(job_id).write_text(document.model_dump_json(indent=2), encoding=_ENCODING)


# --- editor state ------------------------------------------------------


def _locked(block: Block) -> bool:
    """Protected artwork the editor must not touch. NOT inserted blocks: a
    user-added image is type IMAGE too, but it is the user's own object."""
    return (
        block.protected or block.type in (BlockType.IMAGE, BlockType.SIGNATURE)
    ) and not block.inserted


def _editor_typography(typography: Typography | None) -> EditorTypography | None:
    if typography is None:
        return None
    family = "serif" if fonts.css_family(typography) == fonts.SERIF_FAMILY else "sans"
    color = typography.color_hex if re.fullmatch(r"#[0-9a-fA-F]{6}", typography.color_hex or "") else "#000000"
    return EditorTypography(
        family=family,
        size=min(200.0, max(1.0, typography.font_size)),
        bold=bool(typography.is_bold),
        italic=bool(typography.is_italic),
        color_hex=color,
    )


def _udm_typography(editor: EditorTypography) -> Typography:
    """The narrow editor dialect -> a full Typography. Always rebuilt WHOLE and
    with leading=None: a stale leading from the pipeline would override the
    new font size's line pitch (common.leading_of prefers explicit leading)."""
    return Typography(
        font_family="Noto Serif" if editor.family == "serif" else "Noto Sans",
        font_size=editor.size,
        is_bold=editor.bold,
        is_italic=editor.italic,
        color_hex=editor.color_hex,
        script="latin",
        leading=None,
    )


def _editor_block(block: Block, page_index: int) -> EditorBlock:
    return EditorBlock(
        id=block.id,
        type=block.type.value,
        page_index=page_index,
        bbox=EditorBBox(x0=block.bbox.x0, y0=block.bbox.y0, x1=block.bbox.x1, y1=block.bbox.y1),
        text=block.text,
        translated_text=block.translated_text,
        typography=_editor_typography(block.typography),
        protected=block.protected,
        inserted=block.inserted,
        locked=_locked(block),
        image_asset_id=block.image_asset_id,
        degraded=block.degraded,
    )


def _state(job_id: str, document: UDMDocument) -> EditorStateResponse:
    result = storage.result_path(job_id)
    pdf_page_count = 0
    rev = 0
    if result.is_file():
        with fitz.open(str(result)) as pdf:
            pdf_page_count = pdf.page_count
        rev = result.stat().st_mtime_ns
    return EditorStateResponse(
        job_id=job_id,
        pages=[
            EditorPage(
                index=page.index,
                width=page.width,
                height=page.height,
                is_scanned=page.is_scanned,
                blocks=[_editor_block(b, page.index) for b in page.blocks],
            )
            for page in document.pages
        ],
        pdf_page_count=pdf_page_count,
        edited=(storage.job_dir(job_id) / _PRISTINE_UDM).is_file(),
        rev=rev,
    )


def get_editor_state(session: Session, job_id: str) -> EditorStateResponse:
    """Everything the browser editor needs to draw its overlay view."""
    return _state(job_id, _editable_document(session, job_id))


# --- page previews -----------------------------------------------------


def render_page_preview(session: Session, job_id: str, page_index: int) -> bytes:
    """One result.pdf page as PNG -- the raster the overlay editor sits on."""
    _require_completed(session, job_id)
    result = storage.result_path(job_id)
    if not result.is_file():
        raise EditNotSupportedError(f"job {job_id} has no result.pdf on disk")
    with fitz.open(str(result)) as pdf:
        if not (0 <= page_index < pdf.page_count):
            raise EditValidationError(
                f"page {page_index} is out of range (result has {pdf.page_count} page(s))"
            )
        return pdf[page_index].get_pixmap(dpi=_PREVIEW_DPI, alpha=False).tobytes("png")


# --- image assets ------------------------------------------------------


def save_edit_asset(session: Session, job_id: str, fileobj: BinaryIO) -> str:
    """Store an editor-uploaded image (PNG/JPEG only, sniffed) under the job's
    assets dir; returns the asset id an image insert references."""
    _require_completed(session, job_id)

    header = fileobj.read(len(_PNG_MAGIC))
    if header.startswith(_PNG_MAGIC):
        ext = "png"
    elif header.startswith(_JPEG_MAGIC):
        ext = "jpg"
    else:
        raise UnsupportedFileTypeError("editor image assets must be PNG or JPEG")

    asset_id = f"edit-{uuid.uuid4().hex}.{ext}"
    dest = storage.assets_dir(job_id) / asset_id
    written = 0
    try:
        with open(dest, "wb") as out:
            out.write(header)
            written = len(header)
            while True:
                chunk = fileobj.read(_ASSET_CHUNK)
                if not chunk:
                    break
                written += len(chunk)
                if written > _ASSET_MAX_BYTES:
                    raise FileTooLargeError(
                        f"editor image exceeds {_ASSET_MAX_BYTES // (1024 * 1024)} MB"
                    )
                out.write(chunk)
    except Exception:
        dest.unlink(missing_ok=True)  # never leave a partial/oversized asset behind
        raise
    logger.info(f"editor asset saved: {job_id}/{asset_id} ({written} bytes)")
    return asset_id


def edit_asset_path(session: Session, job_id: str, asset_id: str) -> Path:
    """The on-disk path of a previously saved editor asset, for serving back
    to the overlay. The id must match the exact shape WE mint -- anything else
    (separators, traversal, foreign names) is rejected outright."""
    job_service.get_job(session, job_id)  # 404 if the job is gone
    if not _ASSET_ID_RE.fullmatch(asset_id):
        raise EditValidationError(f"invalid asset id {asset_id!r}")
    path = storage.assets_dir(job_id) / asset_id
    if not path.is_file():
        raise JobNotFoundError(f"asset {asset_id} not found for job {job_id}")
    return path


# --- the patch ---------------------------------------------------------


def _validated_bbox(ebox: EditorBBox, page) -> BoundingBox:
    if not (ebox.x1 > ebox.x0 and ebox.y1 > ebox.y0):
        raise EditValidationError("bbox is degenerate (x1 must exceed x0 and y1 exceed y0)")
    if (
        ebox.x0 < -_PAGE_TOLERANCE_PT
        or ebox.y0 < -_PAGE_TOLERANCE_PT
        or ebox.x1 > page.width + _PAGE_TOLERANCE_PT
        or ebox.y1 > page.height + _PAGE_TOLERANCE_PT
    ):
        raise EditValidationError(
            f"bbox ({ebox.x0:.1f},{ebox.y0:.1f},{ebox.x1:.1f},{ebox.y1:.1f}) lies outside "
            f"page {page.index} ({page.width:.0f}x{page.height:.0f}pt)"
        )
    return BoundingBox(page_index=page.index, x0=ebox.x0, y0=ebox.y0, x1=ebox.x1, y1=ebox.y1)


def _tombstone(block: Block) -> None:
    """Erase a pipeline block: blank BOTH text fields (an empty translated_text
    alone would fall back to the source text at draw time) and every table
    cell. The block STAYS so its origin keeps being redacted/covered."""
    block.text = ""
    block.translated_text = ""
    if block.table is not None:
        for cell in block.table.cells:
            cell.text = ""
            cell.translated_text = ""


def _apply_update(update: BlockUpdate, block: Block, page) -> None:
    if _locked(block):
        raise EditValidationError(
            f"block {update.block_id} is protected artwork (seal/signature/figure) and cannot be edited"
        )
    if block.type == BlockType.TABLE and (update.bbox or update.translated_text is not None or update.typography):
        # Honest limitation, not a silent no-op: the renderer places table text
        # per CELL rect, so moving/retyping the table BLOCK would change
        # nothing on the page. Erase (delete) is the supported table edit.
        raise EditValidationError(
            f"block {update.block_id} is a table; tables support only erase in this editor version"
        )
    if update.bbox is not None:
        block.bbox = _validated_bbox(update.bbox, page)
    if update.translated_text is not None:
        if update.translated_text.strip():
            block.translated_text = update.translated_text
        else:
            _tombstone(block)  # blanking the text IS the erase gesture
    if update.typography is not None:
        if block.type == BlockType.IMAGE:
            raise EditValidationError("image blocks have no typography")
        block.typography = _udm_typography(update.typography)


def _build_insert(insert: BlockInsert, page, job_id: str, reading_order: int) -> Block:
    bbox = _validated_bbox(insert.bbox, page)
    if insert.kind == "image":
        if not insert.asset_id or not _ASSET_ID_RE.fullmatch(insert.asset_id):
            raise EditValidationError("an image insert needs a valid asset_id from POST /editor/assets")
        if not (storage.assets_dir(job_id) / insert.asset_id).is_file():
            raise EditValidationError(f"asset {insert.asset_id} not found; upload it first")
        return Block(
            id=str(uuid.uuid4()),
            type=BlockType.IMAGE,
            bbox=bbox,
            origin=None,
            inserted=True,
            reading_order=reading_order,
            hierarchy_level=0,
            image_asset_id=insert.asset_id,
        )
    if insert.typography is None:
        raise EditValidationError("a text insert needs typography")
    text = insert.text or ""
    return Block(
        id=str(uuid.uuid4()),
        type=BlockType.PARAGRAPH,
        bbox=bbox,
        origin=None,
        inserted=True,
        reading_order=reading_order,
        hierarchy_level=0,
        text=text,
        translated_text=text,
        typography=_udm_typography(insert.typography),
    )


def _apply_patch(job_id: str, document: UDMDocument, patch: EditPatchRequest) -> None:
    located: dict[str, tuple[Block, object]] = {
        b.id: (b, page) for page in document.pages for b in page.blocks
    }

    for update in patch.updates:
        found = located.get(update.block_id)
        if found is None:
            raise EditValidationError(f"unknown block id {update.block_id!r}")
        _apply_update(update, *found)

    for block_id in patch.deletes:
        found = located.get(block_id)
        if found is None:
            raise EditValidationError(f"unknown block id {block_id!r}")
        block, page = found
        if _locked(block):
            raise EditValidationError(
                f"block {block_id} is protected artwork (seal/signature/figure) and cannot be deleted"
            )
        if block.inserted:
            page.blocks.remove(block)  # no source ink -- a user object really goes away
        else:
            _tombstone(block)

    next_order = max((b.reading_order for p in document.pages for b in p.blocks), default=-1) + 1
    pages_by_index = {page.index: page for page in document.pages}
    for insert in patch.inserts:
        page = pages_by_index.get(insert.page_index)
        if page is None:
            raise EditValidationError(f"page {insert.page_index} does not exist in this document")
        page.blocks.append(_build_insert(insert, page, job_id, next_order))
        next_order += 1


# --- snapshot / apply / reset ------------------------------------------


def _snapshot_once(job_id: str) -> None:
    """Before the FIRST mutation, keep the pipeline's own output: the pristine
    UDM and result.pdf. Reset restores exactly these."""
    job_dir = storage.job_dir(job_id)
    pristine_udm = job_dir / _PRISTINE_UDM
    if pristine_udm.is_file():
        return
    shutil.copyfile(storage.udm_path(job_id), pristine_udm)
    result = storage.result_path(job_id)
    if result.is_file():
        shutil.copyfile(result, job_dir / _PRISTINE_RESULT)
    logger.info(f"editor: pristine snapshot taken for job {job_id}")


def apply_edits(session: Session, job_id: str, patch: EditPatchRequest) -> EditorStateResponse:
    """Apply a patch to the persisted UDM and regenerate result.pdf from the
    pristine source. Returns the fresh editor state (the client re-renders
    from it -- no second GET)."""
    lock = _lock_for(job_id)
    if not lock.acquire(blocking=False):
        raise EditConflictError(
            f"an edit is already being applied to job {job_id}; retry when it finishes"
        )
    try:
        with _render_semaphore:
            document = _editable_document(session, job_id)
            _snapshot_once(job_id)

            _apply_patch(job_id, document, patch)

            # Re-render hygiene: the renderer APPENDS degraded notes and stamps
            # fit_scale; a persisted post-render UDM must be cleaned first or
            # every save accumulates duplicates.
            for page in document.pages:
                for block in page.blocks:
                    block.degraded = None
                    block.fit_scale = 1.0

            try:
                validate_udm(document)
            except ValueError as exc:
                raise EditValidationError(f"edited document failed validation: {exc}") from exc

            result = storage.result_path(job_id)
            tmp = Path(str(result) + ".tmp")
            try:
                render_inplace(document, document.source_pdf, str(tmp))
                os.replace(tmp, result)
            except Exception as exc:
                tmp.unlink(missing_ok=True)
                raise EditRenderError(f"re-render failed: {exc}") from exc

            # Persist ONLY after the swap succeeded, so udm.json always
            # describes the result.pdf that is actually on disk.
            _save_udm(job_id, document)
            logger.info(
                f"editor: applied {len(patch.updates)} update(s), {len(patch.deletes)} delete(s), "
                f"{len(patch.inserts)} insert(s) to job {job_id} and re-rendered"
            )
            return _state(job_id, document)
    finally:
        lock.release()


def reset_edits(session: Session, job_id: str) -> EditorStateResponse:
    """Discard every edit: restore the pipeline's pristine UDM + result.pdf
    and drop the snapshots (the job returns to 'never edited')."""
    lock = _lock_for(job_id)
    if not lock.acquire(blocking=False):
        raise EditConflictError(
            f"an edit is already being applied to job {job_id}; retry when it finishes"
        )
    try:
        _require_completed(session, job_id)
        job_dir = storage.job_dir(job_id)
        pristine_udm = job_dir / _PRISTINE_UDM
        pristine_result = job_dir / _PRISTINE_RESULT
        if not pristine_udm.is_file():
            raise EditValidationError("nothing to reset -- this job has no saved edits")

        # Same temp+swap discipline as apply: a crash mid-restore must not
        # leave a half-written udm.json or result.pdf.
        tmp_udm = Path(str(storage.udm_path(job_id)) + ".tmp")
        shutil.copyfile(pristine_udm, tmp_udm)
        os.replace(tmp_udm, storage.udm_path(job_id))
        if pristine_result.is_file():
            result = storage.result_path(job_id)
            tmp_result = Path(str(result) + ".tmp")
            shutil.copyfile(pristine_result, tmp_result)
            os.replace(tmp_result, result)

        pristine_udm.unlink(missing_ok=True)
        pristine_result.unlink(missing_ok=True)
        logger.info(f"editor: job {job_id} reset to the pipeline output")
        return _state(job_id, _load_udm(job_id))
    finally:
        lock.release()
