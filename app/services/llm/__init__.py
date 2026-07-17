"""The LLM layer: one interface, several interchangeable providers.

The pipeline asks this package for *a* translation backend and gets back
whichever one LLM_PROVIDER names (currently "openai" or "gemini"). It
never imports a provider class, never imports a vendor SDK, and contains no
branch on which provider is in use -- so a provider can be added, swapped
or removed without a single edit to the translation logic.

    from app.services.llm import TranslationBackend, get_backend

    backend = get_backend()                 # whatever LLM_PROVIDER says
    backend = get_backend("gemini")         # or name one explicitly
    result = backend.complete(messages, TranslationResult)

Layout:
    base.py           the TranslationBackend interface + shared retry/fallback
    registry.py       name -> provider, resolved lazily from config
    openai_backend.py OpenAI client + OpenAI failure classification
    gemini_backend.py Gemini client + Gemini failure classification
"""

from app.services.llm.base import (
    InstructorBackend,
    LLMConfigurationError,
    PermanentBackendError,
    TranslationBackend,
)
from app.services.llm.registry import available_providers, get_backend, register_provider

__all__ = [
    "InstructorBackend",
    "LLMConfigurationError",
    "PermanentBackendError",
    "TranslationBackend",
    "available_providers",
    "get_backend",
    "register_provider",
]
