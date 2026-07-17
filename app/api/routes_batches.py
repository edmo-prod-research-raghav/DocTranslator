"""Bulk-upload endpoints (Section 7.2).

Built on the SAME single-file contract and the SAME infrastructure (SQLite +
FastAPI BackgroundTasks) as /api/v1/documents -- a batch is only a grouping key
(Job.batch_id) plus a fan-out over files. Each file becomes its own independent
job, so one bad file (wrong type, unsupported language) fails alone and the rest
of the batch proceeds. Concurrency is bounded by the orchestrator's semaphore
(MAX_CONCURRENT_JOBS), not here.

KNOWN LIMITATION (stated in the plan): N files = N pipelines in one process, each
doing serial Textract calls against a write-serialized SQLite. This is the V1
plan's named trigger for Celery+Redis; it is a stopgap, deferred deliberately.
"""

import io
import json
import zipfile
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, Form, UploadFile
from fastapi.responses import Response
from sqlmodel import Session

from app.api.schemas import BatchStatusResponse, BatchUploadResponse, JobStatusResponse
from app.core import languages
from app.core.config import settings
from app.core.db import get_session
from app.core.exceptions import FileTooLargeError, JobNotCompleteError, UnsupportedFileTypeError
from app.models.job import Job, JobStatus
from app.pipeline import language_gate
from app.pipeline.orchestrator import run_pipeline
from app.services import job_service, storage, upload_validation

router = APIRouter(prefix="/api/v1/batches", tags=["batches"])


@router.post("", status_code=202, response_model=BatchUploadResponse)
async def upload_batch(
    files: list[UploadFile],
    background_tasks: BackgroundTasks,
    target_language: str = Form("en"),
    session: Session = Depends(get_session),
) -> BatchUploadResponse:
    """Accept many files as one batch; each becomes an independent job. A file
    that fails validation or the language gate is recorded as a FAILED job so
    the batch still reports it -- it does not sink the whole upload.

    One `target_language` applies to the whole batch (it is the user's single
    dropdown choice, not a per-file property). Unlike per-file failures, an
    unknown code IS a whole-batch 422: nothing has been stored yet, and every
    file would fail identically."""
    target = languages.normalize_target(target_language)
    batch = job_service.create_batch(session)
    job_ids: list[str] = []

    for file in files:
        job_id = await _ingest_one(session, file, batch.id, background_tasks, target)
        job_ids.append(job_id)

    return BatchUploadResponse(batch_id=batch.id, job_ids=job_ids)


async def _ingest_one(
    session: Session, file: UploadFile, batch_id: str, background_tasks: BackgroundTasks, target: str
) -> str:
    """Ingest a single file within a batch; returns its job id. Per-file failures
    become a FAILED job rather than an exception, so one file cannot abort the
    batch (mirrors upload_document's steps, but recording rather than raising)."""
    filename = file.filename or "upload"
    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    if file.size is not None and file.size > max_bytes:
        job = job_service.create_job(session, filename=filename, batch_id=batch_id, target_language=target)
        job_service.mark_failed(session, job.id, f"upload exceeds MAX_UPLOAD_MB={settings.MAX_UPLOAD_MB}", "IDENTIFYING")
        return job.id

    header = await file.read(upload_validation.HEADER_SNIFF_SIZE)
    await file.seek(0)
    try:
        source_type = upload_validation.validate_upload(
            filename=file.filename, header=header, declared_content_type=file.content_type
        )
    except UnsupportedFileTypeError as exc:
        job = job_service.create_job(session, filename=filename, batch_id=batch_id, target_language=target)
        job_service.mark_failed(session, job.id, str(exc), "IDENTIFYING")
        return job.id

    job = job_service.create_job(
        session, filename=filename, source_type=source_type, batch_id=batch_id, target_language=target
    )
    try:
        upload_path = await storage.save_upload(job.id, file)
    except FileTooLargeError as exc:
        job_service.mark_failed(session, job.id, str(exc), "IDENTIFYING")
        return job.id

    if source_type == "pdf":
        script = language_gate.detect_unsupported_pdf(str(upload_path))
        if script is not None:
            job_service.mark_failed(session, job.id, f"unsupported language ({script})", "IDENTIFYING")
            return job.id

    background_tasks.add_task(run_pipeline, job.id)
    return job.id


@router.get("/{batch_id}", response_model=BatchStatusResponse)
async def get_batch_status(batch_id: str, session: Session = Depends(get_session)) -> BatchStatusResponse:
    """Aggregate status of a batch plus per-job detail."""
    job_service.get_batch(session, batch_id)  # 404 if missing
    jobs = job_service.list_jobs_for_batch(session, batch_id)

    completed = sum(1 for j in jobs if j.status == JobStatus.COMPLETED)
    failed = sum(1 for j in jobs if j.status == JobStatus.FAILED)
    return BatchStatusResponse(
        batch_id=batch_id,
        status=_aggregate_status(jobs, completed, failed),
        total=len(jobs),
        completed=completed,
        failed=failed,
        jobs=[_job_response(j) for j in jobs],
    )


@router.get("/{batch_id}/download")
async def download_batch(batch_id: str, session: Session = Depends(get_session)) -> Response:
    """A ZIP of every COMPLETED result in the batch; 409 if none are ready yet."""
    job_service.get_batch(session, batch_id)
    jobs = job_service.list_jobs_for_batch(session, batch_id)
    ready = [j for j in jobs if j.status == JobStatus.COMPLETED and j.result_path]
    if not ready:
        raise JobNotCompleteError(f"batch {batch_id} has no completed results yet")

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for index, job in enumerate(ready, start=1):
            # Prefix keeps arcnames unique even when two uploads share a filename.
            arcname = f"{index:02d}_{Path(job.filename).stem}.pdf"
            archive.write(job.result_path, arcname=arcname)

    return Response(
        content=buffer.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="batch_{batch_id}.zip"'},
    )


def _aggregate_status(jobs: list[Job], completed: int, failed: int) -> str:
    if not jobs:
        return "EMPTY"
    if completed == len(jobs):
        return "COMPLETED"
    if completed + failed == len(jobs):  # all terminal
        return "FAILED" if completed == 0 else "PARTIAL"
    return "PROCESSING"


def _job_response(job: Job) -> JobStatusResponse:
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
