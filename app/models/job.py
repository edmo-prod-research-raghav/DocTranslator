"""Job persistence model (Section 3.3).

Linear state machine, one terminal failure state reachable from any
phase:

    QUEUED -> IDENTIFYING -> NORMALIZING -> UNDERSTANDING -> PLANNING
           -> TRANSLATING -> LAYOUT -> RENDERING -> VALIDATING
           -> COMPLETED
    (any state) -> FAILED   (error_message + error_phase populated)
"""

from datetime import datetime
from enum import Enum

from sqlmodel import Field, SQLModel


class JobStatus(str, Enum):
    QUEUED = "QUEUED"
    IDENTIFYING = "IDENTIFYING"
    NORMALIZING = "NORMALIZING"
    UNDERSTANDING = "UNDERSTANDING"
    PLANNING = "PLANNING"
    TRANSLATING = "TRANSLATING"
    LAYOUT = "LAYOUT"
    RENDERING = "RENDERING"
    VALIDATING = "VALIDATING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class Job(SQLModel, table=True):
    id: str = Field(primary_key=True)
    status: JobStatus = Field(default=JobStatus.QUEUED)
    current_phase: str | None = None
    filename: str
    # Set when this job is part of a bulk upload (Section 7.2); None for a
    # single-file upload. Indexed so a batch's jobs are cheap to fetch.
    batch_id: str | None = Field(default=None, index=True)
    source_type: str | None = None
    # Detected by Phase 3 (understanding) and mirrored onto the job row so the
    # UI can show it without parsing the whole UDM on every status poll.
    source_language: str | None = None
    # The language the user asked to translate INTO (app/core/languages.py),
    # chosen at upload. Nullable so the additive migration in app/core/db.py
    # can add it to a pre-existing database; NULL is read as the default ("en").
    target_language: str | None = Field(default="en")
    # LLM classification + NER results (Phase 4, Section 7.1), mirrored onto the
    # row for the same reason. `entities` is a JSON array of {type, value}.
    document_type: str | None = None
    entities: str | None = None
    error_message: str | None = None
    error_phase: str | None = None
    created_at: datetime
    updated_at: datetime
    result_path: str | None = None
