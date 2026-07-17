"""The provider-agnostic half of the LLM layer.

Everything in here is true of *any* structured-output provider: the
interface the pipeline codes against, the primary/fallback model choice,
and the transient-failure retry policy. Nothing in this module imports a
vendor SDK, and nothing in it knows which vendor is in use.

A provider supplies exactly two things (see openai_backend.py /
gemini_backend.py):

  1. `_build_client()` -- an instructor-wrapped SDK client.
  2. `_is_transient(exc)` -- "is this failure worth retrying?", which is
     the one question every SDK answers with different exception classes.

That is the whole contract. Adding another provider is a ~40-line module
plus one line in the registry; removing this one entirely means writing a
new TranslationBackend subclass, and no caller changes -- app/pipeline
never imports a backend class, only `get_backend()` and the ABC.
"""

import abc
from typing import TypeVar

from loguru import logger
from pydantic import BaseModel
from tenacity import (
    retry,
    retry_if_not_exception_type,
    stop_after_attempt,
    wait_exponential,
)

T = TypeVar("T", bound=BaseModel)


class LLMConfigurationError(RuntimeError):
    """The configured provider cannot be constructed -- an unknown provider
    name, a missing API key, a missing model id. A startup/config problem,
    not a runtime one: no amount of retrying fixes it.

    Subclasses RuntimeError so it stays compatible with callers that were
    written against the original `raise RuntimeError("<PROVIDER>_API_KEY is not set")`.
    """


class PermanentBackendError(Exception):
    """A provider error that retrying cannot fix -- a bad API key, an
    unknown model id, a malformed request. Wrapping it lets tenacity stop
    immediately instead of burning the retry budget on a certain failure.
    """

    def __init__(self, cause: BaseException) -> None:
        super().__init__(f"{type(cause).__name__}: {cause}")
        self.cause = cause


# Transient-failure retry policy for a single model. Published rate limits
# vary by provider, model and account tier and change over time, so nothing
# here assumes a specific limit -- a 429 is the only signal, and the backoff
# responds to it (Section 5, Phase 5 risks).
_MAX_ATTEMPTS = 4
_BACKOFF_MULTIPLIER = 1.0
_BACKOFF_MAX_SECONDS = 20.0

# instructor's own retry budget, for the narrower case where the model
# returns JSON that doesn't validate against the response schema. It
# re-prompts with the validation error attached.
_SCHEMA_RETRIES = 2

# How far up the __cause__/__context__ chain a provider's classifier should
# look. instructor wraps the SDK's error in an InstructorRetryException, so
# the vendor exception we actually want to classify is never the one we are
# handed.
_MAX_CAUSE_DEPTH = 6


def causes(exc: BaseException):
    """Walk an exception and its __cause__/__context__ chain, outermost first."""
    seen: set[int] = set()
    current: BaseException | None = exc
    for _ in range(_MAX_CAUSE_DEPTH):
        if current is None or id(current) in seen:
            return
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


class TranslationBackend(abc.ABC):
    """Turns a chat prompt into a schema-validated object of type T.

    This is the only LLM-shaped thing app/pipeline is allowed to know about.
    """

    @abc.abstractmethod
    def complete(self, messages: list[dict], response_model: type[T]) -> T:
        """Run one completion, retrying transient failures internally.

        Must raise on definitive failure; the caller treats any exception
        as "this unit did not translate" and handles it at unit scope.
        """


class InstructorBackend(TranslationBackend):
    """A TranslationBackend built on an instructor-wrapped SDK client, with
    automatic fallback to a secondary model when the primary fails every retry.

    Both currently-supported providers reach the model through instructor,
    which normalizes them onto the same OpenAI-shaped call
    (`messages=[...]`, `response_model=...`, `temperature=...`) -- so the
    call itself, the retry policy and the fallback logic are written once,
    here, and a provider module is left holding only what is genuinely
    vendor-specific.

    Model ids are always read from config, never hardcoded: hosted models
    are rotated and deprecated on short notice, and a pinned id would
    silently rot.
    """

    #: Short name this provider is selected by in config (LLM_PROVIDER).
    provider: str = "unknown"

    def __init__(self, model: str, fallback_model: str = "", temperature: float = 0.0) -> None:
        self.model = model
        self.fallback_model = fallback_model
        self.temperature = temperature
        self._client = self._build_client()

    # --- what a provider must supply ---------------------------------

    @abc.abstractmethod
    def _build_client(self):
        """Construct the instructor-wrapped SDK client for this provider.

        Implementations import their vendor SDK *inside* this method, not at
        module import: a project configured for one provider must not be
        forced to have the other's SDK installed.
        """

    @abc.abstractmethod
    def _is_transient(self, exc: BaseException) -> bool:
        """Is this failure worth retrying, or is it certain to fail again?"""

    # --- the shared call path ----------------------------------------

    def complete(self, messages: list[dict], response_model: type[T]) -> T:
        try:
            return self._complete_with_model(self.model, messages, response_model)
        except Exception as exc:
            if not self.fallback_model:
                raise
            logger.warning(
                f"{self.provider}: primary model {self.model} failed "
                f"({type(exc).__name__}: {exc}); falling back to {self.fallback_model}"
            )
            return self._complete_with_model(self.fallback_model, messages, response_model)

    @retry(
        retry=retry_if_not_exception_type(PermanentBackendError),
        stop=stop_after_attempt(_MAX_ATTEMPTS),
        wait=wait_exponential(multiplier=_BACKOFF_MULTIPLIER, max=_BACKOFF_MAX_SECONDS),
        reraise=True,
    )
    def _complete_with_model(self, model: str, messages: list[dict], response_model: type[T]) -> T:
        try:
            return self._client.chat.completions.create(
                model=model,
                messages=messages,
                response_model=response_model,
                temperature=self.temperature,
                max_retries=_SCHEMA_RETRIES,
            )
        except Exception as exc:
            if self._is_transient(exc):
                logger.warning(
                    f"transient {self.provider} failure on {model} ({type(exc).__name__}); retrying"
                )
                raise
            raise PermanentBackendError(exc) from exc
