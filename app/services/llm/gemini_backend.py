"""The Google Gemini provider.

The mirror image of openai_backend.py: client construction, plus the one
judgement call no shared code can make for a vendor -- which of its
failures are worth retrying. Everything else (retry policy, fallback
model, the call itself) is inherited from InstructorBackend.

Reached through the `google-genai` SDK and `instructor.from_genai`, which
normalizes Gemini onto the same OpenAI-shaped call the OpenAI path already
uses: instructor converts `messages` into Gemini `contents`, lifts the
system message into `system_instruction`, folds `temperature` into
`GenerateContentConfig`, and forces the response through function calling
so it validates against the same TranslationResult schema. That is what
lets app/pipeline/translation.py stay byte-for-byte identical between the
providers -- the prompts, the entity masking and the structural
validation do not know which model answered.

`google.genai` is imported inside the functions that need it, never at
module scope, so an OpenAI-only deployment need not install the Google SDK.
"""

import httpx

from app.core.config import settings
from app.services.llm.base import InstructorBackend, LLMConfigurationError, causes

# A model that fumbled its own function call: the request was valid and
# the model simply emitted arguments that aren't valid JSON, or don't match the
# declared schema. Gemini reports it as a MALFORMED_FUNCTION_CALL finish reason
# rather than an HTTP error, so it can surface as a plain ValueError out of
# instructor rather than as an APIError.
#
# This is a per-sample fumble, not a permanent fault:
# re-sampling usually succeeds and the fallback model nearly always does, so it
# is retried rather than failing the unit.
_MODEL_FORMATTING_FAILURES = ("malformed_function_call", "malformedfunctioncall")

# Gemini reports quota exhaustion as 429 RESOURCE_EXHAUSTED and capacity
# problems as 503 UNAVAILABLE / "model is overloaded". The status codes below
# are what the backoff keys off; the strings are a safety net for the case
# where the SDK hands us the status only in the message.
_TRANSIENT_STATUS_CODES = (408, 429, 500, 502, 503, 504)
_TRANSIENT_MARKERS = ("resource_exhausted", "unavailable", "overloaded", "deadline_exceeded")


def _is_transient(exc: BaseException) -> bool:
    """Retry rate limits, capacity failures, 5xx, network errors, and a model
    that fumbled its own function call -- never a genuine 4xx like a bad API
    key (403 PERMISSION_DENIED / 400 API_KEY_INVALID) or an unknown model id
    (404), which retrying cannot fix.

    The whole exception chain is inspected, not just the exception handed to
    us: instructor wraps the SDK error, so classifying only the outermost
    exception would mark every provider failure permanent.
    """
    try:
        from google.genai import errors as genai_errors
    except ImportError:  # pragma: no cover -- provider is unusable anyway
        genai_errors = None

    for error in causes(exc):
        # google-genai is an httpx client: a dropped connection or a read
        # timeout arrives as an httpx exception, not as an APIError.
        if isinstance(error, httpx.TimeoutException | httpx.TransportError):
            return True

        if genai_errors is not None and isinstance(error, genai_errors.APIError):
            # ServerError is every 5xx; ClientError is every 4xx. Only 429 (and
            # 408) are retryable among the 4xx -- the rest are our fault, not
            # the network's.
            if isinstance(error, genai_errors.ServerError):
                return True
            if getattr(error, "code", None) in _TRANSIENT_STATUS_CODES:
                return True

        if _matches(str(error)):
            return True

    return _matches(str(exc))


def _matches(message: str) -> bool:
    lowered = message.lower()
    return any(marker in lowered for marker in _MODEL_FORMATTING_FAILURES + _TRANSIENT_MARKERS)


class GeminiBackend(InstructorBackend):
    """instructor-wrapped Gemini client with automatic fallback to
    GEMINI_FALLBACK_MODEL when the primary model fails every retry."""

    provider = "gemini"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        fallback_model: str | None = None,
        temperature: float | None = None,
    ) -> None:
        self._api_key = api_key or settings.GEMINI_API_KEY
        if not self._api_key:
            raise LLMConfigurationError("GEMINI_API_KEY is not set -- translation cannot run")

        resolved_model = model or settings.GEMINI_MODEL
        if not resolved_model:
            raise LLMConfigurationError("GEMINI_MODEL is not set -- translation cannot run")

        super().__init__(
            model=resolved_model,
            fallback_model=(
                fallback_model if fallback_model is not None else settings.GEMINI_FALLBACK_MODEL
            ),
            temperature=(temperature if temperature is not None else settings.LLM_TEMPERATURE),
        )

    def _build_client(self):
        import instructor
        from google.genai import Client

        # Default mode (TOOLS) resolves to Gemini function calling, which
        # instructor configures to force a call -- the same guarantee the OpenAI
        # path relies on to get a schema-shaped answer instead of prose.
        return instructor.from_genai(Client(api_key=self._api_key))

    def _is_transient(self, exc: BaseException) -> bool:
        return _is_transient(exc)
