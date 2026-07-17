"""Server-side session model -- a DB-backed login session.

The opaque token (from app.core.security.new_session_token) is the primary key
and the value stored in the user's httpOnly cookie; the row ties it to a user
and an expiry. Because the session lives in the DB rather than in a signed
cookie, logout and expiry are REAL: revoking a session deletes its row, and a
resolve() past `expires_at` is rejected -- neither of which a stateless
signed-cookie scheme can do before the cookie's own expiry.

Named `AuthSession`, not `Session`, so it never collides with SQLModel's
`Session` (the DB session handle threaded through every service).
"""

from datetime import datetime

from sqlmodel import Field, SQLModel


class AuthSession(SQLModel, table=True):
    token: str = Field(primary_key=True)
    user_id: str = Field(index=True)
    created_at: datetime
    expires_at: datetime
