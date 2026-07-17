"""The OpenAI provider.

Everything that is *about OpenAI* -- client construction and which of its
failures are worth retrying -- lives here and nowhere else. The retry policy,
the fallback-model choice and the call itself are inherited from
InstructorBackend, which knows about no specific vendor.

Reached through the `openai` SDK and `instructor.from_openai`, which forces the
response through function calling so it validates against the same
TranslationResult schema the Gemini path uses -- so
app/pipeline/translation.py stays byte-for-byte identical whichever provider
answered.

`openai` is imported inside the functions that need it, never at module scope:
a deployment running on Gemini must not be forced to import the OpenAI
SDK just because the registry can name this module.
"""

from app.core.config import settings
from app.services.llm.base import InstructorBackend, LLMConfigurationError, causes


def _is_transient(exc: BaseException) -> bool:
    """Retry rate limits, connection errors, timeouts and 5xx -- never a genuine
    4xx like a bad API key (401) or an unknown model id (404), which retrying
    cannot fix.

    A model that fumbles its structured output (invalid tool-call arguments, a
    response that doesn't match the schema) is NOT handled here: instructor
    re-prompts for that one layer up, via its own `max_retries` (base.py's
    _SCHEMA_RETRIES), before any exception reaches us -- so there is no
    provider-specific 400 to special-case.

    The whole exception chain is inspected, not just the exception handed to us:
    instructor wraps the provider error, so classifying only the outermost
    exception would mark every provider failure permanent.
    """
    import openai

    for error in causes(exc):
        if isinstance(error, openai.RateLimitError | openai.APIConnectionError | openai.APITimeoutError):
            return True
        if isinstance(error, openai.APIStatusError):
            # 429 by status code, not only by exception class: a rate limit that
            # arrives as a plain APIStatusError is still a rate limit, and it is
            # the one thing the whole backoff exists for. Everything >= 500 is
            # the provider's side failing, also worth a retry.
            if error.status_code == 429 or error.status_code >= 500:
                return True

    return False


class OpenAIBackend(InstructorBackend):
    """instructor-wrapped OpenAI client with automatic fallback to
    OPENAI_FALLBACK_MODEL when the primary model fails every retry."""

    provider = "openai"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        fallback_model: str | None = None,
        temperature: float | None = None,
    ) -> None:
        self._api_key = api_key or settings.OPENAI_API_KEY
        if not self._api_key:
            raise LLMConfigurationError("OPENAI_API_KEY is not set -- translation cannot run")

        resolved_model = model or settings.OPENAI_MODEL
        if not resolved_model:
            raise LLMConfigurationError("OPENAI_MODEL is not set -- translation cannot run")

        super().__init__(
            model=resolved_model,
            fallback_model=(
                fallback_model if fallback_model is not None else settings.OPENAI_FALLBACK_MODEL
            ),
            temperature=(temperature if temperature is not None else settings.LLM_TEMPERATURE),
        )

    def _build_client(self):
        import instructor
        from openai import OpenAI

        return instructor.from_openai(OpenAI(api_key=self._api_key))

    def _is_transient(self, exc: BaseException) -> bool:
        return _is_transient(exc)
