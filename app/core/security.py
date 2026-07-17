"""Password hashing and session-token primitives -- the one place the crypto
lives, so the algorithm is swappable without touching a service or a route.

Passwords are hashed with PBKDF2-HMAC-SHA256 (Python stdlib `hashlib`): a
per-user random salt, a high iteration count, and a constant-time verify. This
is a real, standard KDF (the same family Django and Werkzeug ship by default) --
not a toy, and it needs no third-party dependency, which keeps requirements.txt
untouched. If bcrypt/argon2 is ever preferred, swap the two functions below and
nothing else changes: the stored string is self-describing
(`pbkdf2_sha256$iterations$salt_b64$hash_b64`), so old hashes stay verifiable
and a new algorithm can be detected by its own prefix.

Session tokens are 256 bits from `secrets.token_urlsafe` -- opaque and
unguessable. The token IS the secret (it is looked up in the AuthSession table),
so there is no separate signing key to manage.
"""

import base64
import hashlib
import hmac
import secrets

# Django 4.x ships 600k PBKDF2-SHA256 iterations; match it. High enough to be
# costly to brute-force, cheap enough for an interactive login.
_ALGORITHM = "pbkdf2_sha256"
_ITERATIONS = 600_000
_SALT_BYTES = 16
_TOKEN_BYTES = 32  # 256 bits of entropy


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _unb64(text: str) -> bytes:
    return base64.b64decode(text.encode("ascii"))


def hash_password(password: str) -> str:
    """Hash a plaintext password into a self-describing, storable string."""
    salt = secrets.token_bytes(_SALT_BYTES)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _ITERATIONS)
    return f"{_ALGORITHM}${_ITERATIONS}${_b64(salt)}${_b64(digest)}"


def verify_password(password: str, stored: str) -> bool:
    """Constant-time check of a plaintext password against a stored hash.

    Returns False (never raises) on a malformed/unknown stored value, so a
    corrupt row can't crash a login -- it just fails to authenticate.
    """
    try:
        algorithm, iterations, salt_b64, hash_b64 = stored.split("$")
        if algorithm != _ALGORITHM:
            return False
        expected = _unb64(hash_b64)
        actual = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), _unb64(salt_b64), int(iterations)
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected)


def new_session_token() -> str:
    """A fresh opaque session token (256 bits, URL-safe)."""
    return secrets.token_urlsafe(_TOKEN_BYTES)
