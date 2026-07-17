"""Unit tests for the password-hashing and token primitives (app.core.security)."""

from app.core import security


def test_hash_verify_round_trip():
    stored = security.hash_password("correct horse battery staple")
    assert security.verify_password("correct horse battery staple", stored)


def test_wrong_password_is_rejected():
    stored = security.hash_password("s3cret")
    assert security.verify_password("s3cret", stored)       # the right one works
    assert not security.verify_password("S3cret", stored)   # case-different
    assert not security.verify_password("s3cre", stored)    # truncated
    assert not security.verify_password("", stored)         # empty


def test_hash_is_salted_so_two_hashes_of_the_same_password_differ():
    a = security.hash_password("same")
    b = security.hash_password("same")
    assert a != b  # random per-hash salt
    assert security.verify_password("same", a)
    assert security.verify_password("same", b)


def test_stored_format_is_self_describing():
    stored = security.hash_password("x")
    algorithm, iterations, salt, digest = stored.split("$")
    assert algorithm == "pbkdf2_sha256"
    assert int(iterations) >= 100_000  # a real work factor, not a token count
    assert salt and digest


def test_verify_never_raises_on_a_malformed_stored_value():
    for junk in ("", "not-a-hash", "pbkdf2_sha256$notanint$s$h", "a$b$c"):
        assert security.verify_password("x", junk) is False


def test_session_tokens_are_unique_and_substantial():
    tokens = {security.new_session_token() for _ in range(1000)}
    assert len(tokens) == 1000  # no collisions
    assert all(len(t) >= 32 for t in tokens)
