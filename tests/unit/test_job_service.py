"""Unit tests for the job persistence layer.

Runs entirely against an in-memory SQLite engine, independent of the
API layer, the real docflow.db, and every other pipeline phase.
"""

import pytest
from sqlmodel import Session, SQLModel, create_engine
from sqlmodel.pool import StaticPool

from app.core.exceptions import InvalidJobTransitionError, JobNotFoundError
from app.models.job import Job, JobStatus
from app.services import job_service


@pytest.fixture
def session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        yield session


def test_create_job_starts_queued(session):
    job = job_service.create_job(session, filename="transcript.pdf")

    assert job.status == JobStatus.QUEUED
    assert job.current_phase == JobStatus.QUEUED.value
    assert job.filename == "transcript.pdf"
    assert job.source_type is None
    assert job.error_message is None
    assert job.result_path is None
    assert job.created_at == job.updated_at


def test_get_job_returns_persisted_job(session):
    created = job_service.create_job(session, filename="a.pdf")

    fetched = job_service.get_job(session, created.id)

    assert fetched.id == created.id
    assert fetched.filename == "a.pdf"


def test_get_job_missing_raises(session):
    with pytest.raises(JobNotFoundError):
        job_service.get_job(session, "does-not-exist")


def test_list_jobs_returns_all(session):
    job_service.create_job(session, filename="a.pdf")
    job_service.create_job(session, filename="b.docx")

    jobs = job_service.list_jobs(session)

    assert {j.filename for j in jobs} == {"a.pdf", "b.docx"}


def test_advance_status_follows_sequence(session):
    job = job_service.create_job(session, filename="a.pdf")

    job = job_service.advance_status(session, job.id, JobStatus.IDENTIFYING)
    assert job.status == JobStatus.IDENTIFYING
    assert job.current_phase == JobStatus.IDENTIFYING.value

    job = job_service.advance_status(session, job.id, JobStatus.NORMALIZING)
    assert job.status == JobStatus.NORMALIZING


def test_advance_status_rejects_skipping_ahead(session):
    job = job_service.create_job(session, filename="a.pdf")

    with pytest.raises(InvalidJobTransitionError):
        job_service.advance_status(session, job.id, JobStatus.TRANSLATING)


def test_advance_status_rejects_moving_backwards(session):
    job = job_service.create_job(session, filename="a.pdf")
    job = job_service.advance_status(session, job.id, JobStatus.IDENTIFYING)
    job = job_service.advance_status(session, job.id, JobStatus.NORMALIZING)

    with pytest.raises(InvalidJobTransitionError):
        job_service.advance_status(session, job.id, JobStatus.IDENTIFYING)


def test_full_lifecycle_reaches_completed(session):
    job = job_service.create_job(session, filename="a.pdf")

    for status in job_service.PHASE_SEQUENCE[1:]:
        job = job_service.advance_status(session, job.id, status)

    assert job.status == JobStatus.COMPLETED


def test_advance_status_rejects_transition_from_terminal_state(session):
    job = job_service.create_job(session, filename="a.pdf")
    for status in job_service.PHASE_SEQUENCE[1:]:
        job = job_service.advance_status(session, job.id, status)
    assert job.status == JobStatus.COMPLETED

    with pytest.raises(InvalidJobTransitionError):
        job_service.advance_status(session, job.id, JobStatus.FAILED)


def test_mark_failed_from_any_non_terminal_phase(session):
    job = job_service.create_job(session, filename="a.pdf")
    job = job_service.advance_status(session, job.id, JobStatus.IDENTIFYING)
    job = job_service.advance_status(session, job.id, JobStatus.NORMALIZING)

    job = job_service.mark_failed(session, job.id, "boom", error_phase="NORMALIZING")

    assert job.status == JobStatus.FAILED
    assert job.error_message == "boom"
    assert job.error_phase == "NORMALIZING"
    # current_phase is left as the phase that failed, not overwritten to FAILED
    assert job.current_phase == JobStatus.NORMALIZING.value


def test_mark_failed_on_already_terminal_job_raises(session):
    job = job_service.create_job(session, filename="a.pdf")
    job = job_service.mark_failed(session, job.id, "boom", error_phase="QUEUED")

    with pytest.raises(InvalidJobTransitionError):
        job_service.mark_failed(session, job.id, "again", error_phase="QUEUED")


def test_set_result_path(session):
    job = job_service.create_job(session, filename="a.pdf")

    job = job_service.set_result_path(session, job.id, "/results/a.pdf")

    assert job.result_path == "/results/a.pdf"


def test_set_source_type_refines_category(session):
    job = job_service.create_job(session, filename="a.pdf", source_type="pdf")

    job = job_service.set_source_type(session, job.id, "native_pdf")

    assert job.source_type == "native_pdf"


def test_delete_job_removes_row(session):
    job = job_service.create_job(session, filename="a.pdf")

    job_service.delete_job(session, job.id)

    with pytest.raises(JobNotFoundError):
        job_service.get_job(session, job.id)


def test_delete_missing_job_raises(session):
    with pytest.raises(JobNotFoundError):
        job_service.delete_job(session, "does-not-exist")
