"""Document job endpoints (Section 3.4 API contract).

Fully wired to the job persistence layer (app/services/job_service.py)
and to the no-op orchestrator (app/pipeline/orchestrator.py) that
proves the full upload -> background-processing -> COMPLETED loop
end-to-end for Milestone 1. No real document-processing phase
(identify/normalize/understand/plan/translate/layout/render/validate)
is implemented yet.
"""

import json

from fastapi import APIRouter, BackgroundTasks, Depends, Form, UploadFile
from fastapi.responses import FileResponse
from sqlmodel import Session

from app.api.schemas import JobStatusResponse, UploadResponse
from app.core import languages
from app.core.config import settings
from app.core.db import get_session
from app.core.exceptions import FileTooLargeError, JobNotCompleteError, UnsupportedLanguageError
from app.models.job import JobStatus
from app.pipeline import language_gate
from app.pipeline.orchestrator import run_pipeline
from app.services import job_service, storage, upload_validation

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])


@router.post("", status_code=202, response_model=UploadResponse)
async def upload_document(
    file: UploadFile,
    background_tasks: BackgroundTasks,
    target_language: str = Form("en"),
    session: Session = Depends(get_session),
) -> UploadResponse:
    """Validate, then accept an upload, create a job, return {job_id, status}.

    `target_language` is the language the user wants the document translated
    INTO (app/core/languages.py); omitted or empty means English. An unknown
    code is a 422 before any file is stored."""
    target = languages.normalize_target(target_language)
    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    if file.size is not None and file.size > max_bytes:
        raise FileTooLargeError(f"upload exceeds MAX_UPLOAD_MB={settings.MAX_UPLOAD_MB}")

    header = await file.read(upload_validation.HEADER_SNIFF_SIZE)
    await file.seek(0)
    source_type = upload_validation.validate_upload(
        filename=file.filename,
        header=header,
        declared_content_type=file.content_type,
    )

    job = job_service.create_job(
        session, filename=file.filename or "upload", source_type=source_type, target_language=target
    )
    try:
        upload_path = await storage.save_upload(job.id, file)
    except FileTooLargeError:
        job_service.delete_job(session, job.id)
        raise

    # Reject a native non-Latin PDF now, with an honest 422, rather than letting
    # it garble through the pipeline (Section 8.1). A scanned/image upload has no
    # readable text here and is gated later, after Textract.
    if source_type == "pdf":
        script = language_gate.detect_unsupported_pdf(str(upload_path))
        if script is not None:
            storage.delete_job_dir(job.id)
            job_service.delete_job(session, job.id)
            raise UnsupportedLanguageError(
                f"document is predominantly {script}; DocFlow processes only Latin-script "
                "languages (English, Spanish, French, German, Italian, Portuguese)"
            )

    background_tasks.add_task(run_pipeline, job.id)
    return UploadResponse(job_id=job.id, status=job.status)


@router.get("/{job_id}", response_model=JobStatusResponse)
async def get_job_status(job_id: str, session: Session = Depends(get_session)) -> JobStatusResponse:
    """Return job status, current_phase, and error detail if any."""
    job = job_service.get_job(session, job_id)
    return JobStatusResponse(
        job_id=job.id,
        status=job.status,
        current_phase=job.current_phase,
        filename=job.filename,
        source_type=job.source_type,
        source_language=job.source_language,
        target_language=job.target_language or "en",
        document_type=job.document_type,
        entities=json.loads(job.entities) if job.entities else None,
        error_message=job.error_message,
        error_phase=job.error_phase,
    )


@router.get("/{job_id}/download")
async def download_result(job_id: str, session: Session = Depends(get_session)) -> FileResponse:
    """Return the final PDF; 409 if the job is not COMPLETED."""
    job = job_service.get_job(session, job_id)
    if job.status != JobStatus.COMPLETED:
        raise JobNotCompleteError(f"job {job_id} is not COMPLETED (status={job.status.value})")
    return FileResponse(job.result_path, filename=f"{job_id}.pdf")


@router.delete("/{job_id}", status_code=204)
async def delete_job(job_id: str, session: Session = Depends(get_session)) -> None:
    """Remove the job row and all associated temp/result files."""
    job_service.get_job(session, job_id)  # raises JobNotFoundError -> 404 if missing
    storage.delete_job_dir(job_id)
    job_service.delete_job(session, job_id)
