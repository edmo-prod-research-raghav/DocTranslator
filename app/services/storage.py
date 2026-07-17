"""Temp-file lifecycle and result storage (Section 3.1 / Section 5.4).

Every job's files live under a per-job directory named by its UUID --
never by a user-supplied filename -- which structurally rules out path
traversal via a crafted filename.
"""

import shutil
from pathlib import Path

from fastapi import UploadFile

from app.core.config import settings
from app.core.exceptions import FileTooLargeError

_CHUNK_SIZE = 1024 * 1024
_RESULT_FILENAME = "result.pdf"


def job_dir(job_id: str) -> Path:
    path = Path(settings.STORAGE_DIR) / job_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def upload_filename(original_filename: str | None) -> str:
    suffix = Path(original_filename or "").suffix
    return f"upload{suffix}"


def uploaded_file_path(job_id: str, original_filename: str | None) -> Path:
    """Where a job's originally-uploaded file lives on disk.

    Reconstructs the same path `save_upload` wrote to, from the job's
    stored `filename` -- so later phases (e.g. identify) can find the
    file without re-deriving naming logic themselves.
    """
    return job_dir(job_id) / upload_filename(original_filename)


def assets_dir(job_id: str) -> Path:
    """Where a job's normalization-phase extracted assets (images,
    signatures) live on disk -- passed to each Phase 2 normalizer as
    UDMDocument.asset_dir."""
    path = job_dir(job_id) / "assets"
    path.mkdir(parents=True, exist_ok=True)
    return path


def udm_path(job_id: str) -> Path:
    """Where a job's normalized UDMDocument is persisted as JSON, so
    diagnosis/resume never requires re-running normalization from
    scratch (Section 5.3)."""
    return job_dir(job_id) / "udm.json"


def plan_path(job_id: str) -> Path:
    """Where a job's Phase 4 TranslationPlan is persisted as JSON. Kept
    separate from udm.json because a plan is disposable -- it can be
    rebuilt from the UDM at any time -- whereas the UDM is the document."""
    return job_dir(job_id) / "plan.json"


async def save_upload(job_id: str, file: UploadFile) -> Path:
    """Stream an uploaded file's bytes to the job's directory.

    Aborts (and deletes the partial file) the moment MAX_UPLOAD_MB is
    exceeded, so an oversized upload is never fully buffered in memory
    or written to disk.
    """
    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    dest = uploaded_file_path(job_id, file.filename)
    total = 0
    with dest.open("wb") as out:
        while chunk := await file.read(_CHUNK_SIZE):
            total += len(chunk)
            if total > max_bytes:
                out.close()
                dest.unlink(missing_ok=True)
                raise FileTooLargeError(f"upload exceeds MAX_UPLOAD_MB={settings.MAX_UPLOAD_MB}")
            out.write(chunk)
    return dest


def source_pdf_path(job_id: str) -> Path:
    """The canonical PDF the V2 in-place renderer edits (Section 3 of the V2
    plan). Ingest always writes it: a PDF upload is copied here, an image is
    wrapped into a single-page PDF here, and a DOCX is converted here by
    LibreOffice. Kept distinct from the upload so the renderer always has one
    uniform 'source of truth' PDF to edit, whatever came in."""
    return job_dir(job_id) / "source.pdf"


def result_path(job_id: str) -> Path:
    return job_dir(job_id) / _RESULT_FILENAME


def write_placeholder_result(job_id: str) -> Path:
    """Write a stub result artifact so the download endpoint has a real
    file to serve before Phase 7 (Rendering) exists."""
    dest = result_path(job_id)
    dest.write_text(
        f"DocFlow placeholder result for job {job_id}.\n"
        "Pipeline phases are not yet implemented -- this file exists only "
        "to prove the Milestone 1 job/API wiring end-to-end.\n"
    )
    return dest


def delete_job_dir(job_id: str) -> None:
    path = Path(settings.STORAGE_DIR) / job_id
    if path.exists():
        shutil.rmtree(path)


def cleanup_expired_jobs() -> None:
    raise NotImplementedError
