"""Job persistence layer (Section 3.3).

CRUD operations plus state-machine transition enforcement for the Job
table. Deliberately independent of the API layer and of pipeline phase
logic: every function here takes an open `Session` and a plain value,
so it can be exercised directly in unit tests without FastAPI or a
real document ever being involved.

State machine (linear, FAILED reachable from any non-terminal state):

    QUEUED -> IDENTIFYING -> NORMALIZING -> UNDERSTANDING -> PLANNING
           -> TRANSLATING -> LAYOUT -> RENDERING -> VALIDATING
           -> COMPLETED
    (any non-terminal state) -> FAILED
"""

import uuid
from datetime import datetime, timezone

from sqlmodel import Session, select

from app.core.exceptions import BatchNotFoundError, InvalidJobTransitionError, JobNotFoundError
from app.models.batch import Batch
from app.models.job import Job, JobStatus

PHASE_SEQUENCE: list[JobStatus] = [
    JobStatus.QUEUED,
    JobStatus.IDENTIFYING,
    JobStatus.NORMALIZING,
    JobStatus.UNDERSTANDING,
    JobStatus.PLANNING,
    JobStatus.TRANSLATING,
    JobStatus.LAYOUT,
    JobStatus.RENDERING,
    JobStatus.VALIDATING,
    JobStatus.COMPLETED,
]

TERMINAL_STATUSES = {JobStatus.COMPLETED, JobStatus.FAILED}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def create_job(
    session: Session,
    filename: str,
    source_type: str | None = None,
    batch_id: str | None = None,
    target_language: str = "en",
) -> Job:
    """Create a new job in QUEUED status, optionally as part of a batch."""
    now = _now()
    job = Job(
        id=str(uuid.uuid4()),
        status=JobStatus.QUEUED,
        current_phase=JobStatus.QUEUED.value,
        filename=filename,
        source_type=source_type,
        batch_id=batch_id,
        target_language=target_language,
        created_at=now,
        updated_at=now,
    )
    session.add(job)
    session.commit()
    session.refresh(job)
    return job


def create_batch(session: Session) -> Batch:
    """Create a new (empty) batch; jobs attach to it via their batch_id."""
    now = _now()
    batch = Batch(id=str(uuid.uuid4()), created_at=now, updated_at=now)
    session.add(batch)
    session.commit()
    session.refresh(batch)
    return batch


def get_batch(session: Session, batch_id: str) -> Batch:
    batch = session.get(Batch, batch_id)
    if batch is None:
        raise BatchNotFoundError(batch_id)
    return batch


def list_jobs_for_batch(session: Session, batch_id: str) -> list[Job]:
    return list(session.exec(select(Job).where(Job.batch_id == batch_id)).all())


def get_job(session: Session, job_id: str) -> Job:
    """Fetch a job by id; raises JobNotFoundError if it doesn't exist."""
    job = session.get(Job, job_id)
    if job is None:
        raise JobNotFoundError(job_id)
    return job


def list_jobs(session: Session) -> list[Job]:
    return list(session.exec(select(Job)).all())


def advance_status(session: Session, job_id: str, new_status: JobStatus) -> Job:
    """Move a job to the next status in the sequence, or to FAILED.

    Raises InvalidJobTransitionError if `new_status` is not the
    immediate successor of the job's current status (or FAILED), or if
    the job is already in a terminal status.
    """
    job = get_job(session, job_id)
    _validate_transition(job.status, new_status)

    job.status = new_status
    if new_status != JobStatus.FAILED:
        job.current_phase = new_status.value
    job.updated_at = _now()
    session.add(job)
    session.commit()
    session.refresh(job)
    return job


def mark_failed(session: Session, job_id: str, error_message: str, error_phase: str) -> Job:
    """Transition a job to FAILED, recording the error and the phase it failed in."""
    job = get_job(session, job_id)
    _validate_transition(job.status, JobStatus.FAILED)

    job.status = JobStatus.FAILED
    job.error_message = error_message
    job.error_phase = error_phase
    job.updated_at = _now()
    session.add(job)
    session.commit()
    session.refresh(job)
    return job


def set_source_type(session: Session, job_id: str, source_type: str) -> Job:
    """Record the refined source_type (e.g. "pdf" -> "native_pdf"/"scanned_pdf"
    after Phase 1 identification)."""
    job = get_job(session, job_id)
    job.source_type = source_type
    job.updated_at = _now()
    session.add(job)
    session.commit()
    session.refresh(job)
    return job


def set_source_language(session: Session, job_id: str, source_language: str | None) -> Job:
    """Mirror Phase 3's detected source language onto the job row, so the UI
    can display it without re-reading (and re-parsing) the whole UDM on every
    status poll."""
    job = get_job(session, job_id)
    job.source_language = source_language
    job.updated_at = _now()
    session.add(job)
    session.commit()
    session.refresh(job)
    return job


def set_classification(
    session: Session, job_id: str, document_type: str, entities: list
) -> Job:
    """Mirror Phase 4's LLM document type + entities onto the job row (Section
    7.1). `entities` is a list of pydantic NamedEntity; stored as JSON."""
    import json

    job = get_job(session, job_id)
    job.document_type = document_type
    job.entities = json.dumps([e.model_dump(mode="json") for e in entities])
    job.updated_at = _now()
    session.add(job)
    session.commit()
    session.refresh(job)
    return job


def set_result_path(session: Session, job_id: str, result_path: str) -> Job:
    """Record where a completed job's output PDF lives on disk."""
    job = get_job(session, job_id)
    job.result_path = result_path
    job.updated_at = _now()
    session.add(job)
    session.commit()
    session.refresh(job)
    return job


def delete_job(session: Session, job_id: str) -> None:
    job = get_job(session, job_id)
    session.delete(job)
    session.commit()


def _validate_transition(current: JobStatus, new: JobStatus) -> None:
    if current in TERMINAL_STATUSES:
        raise InvalidJobTransitionError(
            f"job is already in terminal status {current.value}; cannot transition to {new.value}"
        )
    if new == JobStatus.FAILED:
        return
    current_index = PHASE_SEQUENCE.index(current)
    next_status = PHASE_SEQUENCE[current_index + 1] if current_index + 1 < len(PHASE_SEQUENCE) else None
    if new != next_status:
        raise InvalidJobTransitionError(f"cannot transition from {current.value} to {new.value}")
