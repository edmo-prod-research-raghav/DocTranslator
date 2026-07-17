"""The LLM call itself, isolated behind an interface.

This module is now a thin re-export of `app.services.llm`, which is where
the backend layer actually lives. The split it exists to preserve is
unchanged, and is the whole point of the arrangement:

  * Everything that is *about a provider* -- client construction, the
    primary/fallback model choice, the retry policy for transient network
    and rate-limit failures -- lives in app/services/llm/.
  * Everything that is *about translation* -- prompting, entity masking,
    structural validation, glossary -- lives in app/pipeline/translation.py
    and imports no vendor SDK.

That split is what makes Phase 5 testable without a network: tests inject a
`TranslationBackend` that returns canned results and exercise the whole
masking / validation / glossary / retry-on-bad-structure machinery for real.
It is also why swapping Groq for Gemini is a config change (LLM_PROVIDER)
rather than a rewrite: the pipeline asks `get_backend()` for a backend and
never learns which one it got.

New code should import from `app.services.llm` directly.
"""

from app.services.llm import (
    LLMConfigurationError,
    PermanentBackendError,
    TranslationBackend,
    available_providers,
    get_backend,
    register_provider,
)
from app.services.llm.gemini_backend import GeminiBackend
from app.services.llm.groq_backend import GroqBackend
from app.services.llm.groq_backend import _is_transient as _is_transient  # noqa: PLC2701

__all__ = [
    "GeminiBackend",
    "GroqBackend",
    "LLMConfigurationError",
    "PermanentBackendError",
    "TranslationBackend",
    "available_providers",
    "get_backend",
    "register_provider",
]
