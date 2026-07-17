"""Batch model -- groups the jobs of one bulk upload (Section 7.2).

Deliberately thin: a batch is just an id and a timestamp. Its status is DERIVED
from its jobs (all COMPLETED / some still running / any FAILED) rather than
stored, so it can never drift out of sync with the jobs it summarizes. Jobs
point back via the nullable `Job.batch_id`, so a single-file upload (no batch)
is unaffected.
"""

from datetime import datetime

from sqlmodel import Field, SQLModel


class Batch(SQLModel, table=True):
    id: str = Field(primary_key=True)
    created_at: datetime
    updated_at: datetime
