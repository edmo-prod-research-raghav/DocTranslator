"""The Groq provider.

Everything that is *about Groq* -- client construction and which of its
failures are worth retrying -- lives here and nowhere else. The retry
policy, the fallback-model choice and the call itself are inherited from
InstructorBackend, which knows about neither Groq nor Gemini.

`groq` is imported inside the functions that need it, never at module
scope: a deployment running on Gemini must not be forced to have the Groq
SDK installed just because the registry can name this module.
"""

from app.core.config import settings
from app.services.llm.base import InstructorBackend, LLMConfigurationError, causes

# Groq returns HTTP 400 with this code when the MODEL emitted a malformed tool
# call -- it garbled the function-call JSON, or answered with the input schema
# instead of the output one. Observed on a large table payload: the model
# echoed back `"text"` fields instead of `"translated_text"`.
#
# It arrives as a 4xx, but it is not a 4xx in the usual sense: the request was
# perfectly valid, the model just fumbled its turn. Sampling again very often
# succeeds, and the fallback model nearly always does. Treating it as permanent
# meant one unlucky sample failed the whole job.
_MODEL_FORMATTING_FAILURE = "tool_use_failed"


def _is_transient(exc: BaseException) -> bool:
    """Retry rate limits, connection errors, 5xx, and a model that fumbled its
    own tool call -- never a genuine 4xx like a bad API key or an unknown model
    id, which retrying cannot fix.

    The whole exception chain is inspected, not just the exception handed to
    us: instructor wraps the provider error, so classifying only the outermost
    exception would mark every provider failure permanent.
    """
    import groq

    for error in causes(exc):
        if isinstance(error, groq.RateLimitError | groq.APIConnectionError | groq.APITimeoutError):
            return True
        if isinstance(error, groq.APIStatusError):
            # 429 by status code, not only by exception class: a rate limit that
            # arrives as a plain APIStatusError is still a rate limit, and it is
            # the one thing the whole backoff exists for.
            if error.status_code == 429 or error.status_code >= 500:
                return True
            if error.status_code == 400 and _MODEL_FORMATTING_FAILURE in str(error).lower():
                return True

    return _MODEL_FORMATTING_FAILURE in str(exc).lower()


class GroqBackend(InstructorBackend):
    """instructor-wrapped Groq client with automatic fallback to
    GROQ_FALLBACK_MODEL when the primary model fails every retry."""

    provider = "groq"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        fallback_model: str | None = None,
        temperature: float | None = None,
    ) -> None:
        self._api_key = api_key or settings.GROQ_API_KEY
        if not self._api_key:
            raise LLMConfigurationError("GROQ_API_KEY is not set -- translation cannot run")

        resolved_model = model or settings.GROQ_MODEL
        if not resolved_model:
            raise LLMConfigurationError("GROQ_MODEL is not set -- translation cannot run")

        super().__init__(
            model=resolved_model,
            fallback_model=(
                fallback_model if fallback_model is not None else settings.GROQ_FALLBACK_MODEL
            ),
            temperature=(temperature if temperature is not None else settings.LLM_TEMPERATURE),
        )

    def _build_client(self):
        import instructor
        from groq import Groq

        return instructor.from_groq(Groq(api_key=self._api_key))

    def _is_transient(self, exc: BaseException) -> bool:
        return _is_transient(exc)
