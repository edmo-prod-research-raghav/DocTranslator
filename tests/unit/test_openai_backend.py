"""Unit tests for the OpenAI backend's failure classification
(app.services.llm.openai_backend), plus its registration.

What gets retried and what doesn't is the whole reliability story of Phase 5,
and it is decided by exception *classification* -- so that is what these test.
No network is involved: the exceptions are constructed directly, exactly as
openai/instructor raise them. Mirrors tests/unit/test_translation_backend.py.
"""

import httpx

from app.services.llm import available_providers
from app.services.llm.openai_backend import OpenAIBackend, _is_transient
from app.services.llm.registry import _resolve


def _request() -> httpx.Request:
    return httpx.Request("POST", "https://api.openai.com/v1/chat/completions")


def _status_error(status_code: int, message: str):
    import openai

    response = httpx.Response(status_code, request=_request())
    return openai.APIStatusError(message, response=response, body=None)


# --- classification --------------------------------------------------------


def test_rate_limits_and_5xx_are_retried():
    assert _is_transient(_status_error(429, "rate limited"))
    assert _is_transient(_status_error(500, "internal error"))
    assert _is_transient(_status_error(503, "overloaded"))


def test_connection_and_timeout_errors_are_retried():
    import openai

    assert _is_transient(openai.APIConnectionError(request=_request()))
    assert _is_transient(openai.APITimeoutError(request=_request()))


def test_a_genuine_4xx_is_not_retried():
    """A bad key or an unknown model will fail identically forever; burning the
    retry budget on it just delays the error."""
    assert not _is_transient(_status_error(401, "invalid api key"))
    assert not _is_transient(_status_error(404, "model not found"))
    assert not _is_transient(_status_error(400, "bad request"))


def test_the_exception_chain_is_inspected_not_just_the_outermost_error():
    """instructor wraps the provider's error, so classifying only the exception
    we are handed would mark every provider failure permanent -- including the
    rate limits the whole backoff exists for."""
    inner = _status_error(429, "rate limited")
    try:
        try:
            raise inner
        except Exception as exc:
            raise RuntimeError("InstructorRetryException: giving up") from exc
    except RuntimeError as wrapped:
        assert _is_transient(wrapped)


def test_an_unrelated_error_is_not_retried():
    assert not _is_transient(ValueError("something else entirely"))


# --- registration ----------------------------------------------------------


def test_openai_is_a_registered_provider():
    assert "openai" in available_providers()


def test_registry_resolves_openai_to_its_backend():
    assert _resolve("openai") is OpenAIBackend
