"""Unit tests for the Groq backend's failure classification
(app.services.llm.groq_backend).

What gets retried and what doesn't is the whole reliability story of Phase 5,
and it is decided by exception *classification* -- so that is what these test.
No network is involved: the exceptions are constructed directly, exactly as
groq/instructor raise them.
"""

import httpx
import pytest

from app.services.llm.groq_backend import _is_transient


def _status_error(status_code: int, message: str):
    import groq

    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(status_code, request=request)
    return groq.APIStatusError(message, response=response, body=None)


def test_rate_limits_and_5xx_are_retried():
    assert _is_transient(_status_error(500, "internal error"))
    assert _is_transient(_status_error(503, "overloaded"))


def test_a_genuine_4xx_is_not_retried():
    """A bad key or an unknown model will fail identically forever; burning the
    retry budget on it just delays the error."""
    assert not _is_transient(_status_error(401, "invalid api key"))
    assert not _is_transient(_status_error(404, "model not found"))


def test_a_malformed_tool_call_is_retried():
    """Regression, from a real Hindi form.

    Groq returns 400 `tool_use_failed` when the MODEL garbles its function
    call -- here it answered with the input schema instead of the output one.
    It arrives as a 4xx, but the request was valid; the model just fumbled its
    turn, and re-sampling almost always fixes it. Classifying it as permanent
    meant one unlucky sample failed an entire job.
    """
    error = _status_error(
        400,
        "Failed to call a function. Please adjust your prompt. See 'failed_generation' "
        "for more details. code: tool_use_failed",
    )

    assert _is_transient(error)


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
