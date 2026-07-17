"""User account model.

Deliberately minimal -- a login gate, not a profile system: an id, a unique
username, the password HASH (never the password), and timestamps. Mirrors the
SQLModel table pattern used by app/models/job.py. Auto-created at startup by
`init_db()`'s `create_all`; a demo account is seeded right after (see
app/services/user_service.ensure_demo_users).
"""

from datetime import datetime

from sqlmodel import Field, SQLModel


class User(SQLModel, table=True):
    id: str = Field(primary_key=True)
    username: str = Field(unique=True, index=True)
    password_hash: str  # from app.core.security.hash_password -- never plaintext
    created_at: datetime
    updated_at: datetime
