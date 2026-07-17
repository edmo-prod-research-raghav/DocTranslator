"""Provider selection: the single place that turns a name into a backend.

`get_backend()` is the only way app/pipeline ever obtains an LLM. Which
provider it returns is a config value (LLM_PROVIDER), not an import -- so
switching from OpenAI to Gemini is an edit to .env, and adding a provider we
have not thought of is `register_provider("acme", AcmeBackend)` from
anywhere, with no edit to this file at all.

Providers are resolved lazily, by dotted path, at the moment they are first
asked for. A deployment that runs on Gemini therefore never imports the OpenAI
SDK (and vice versa), and a provider whose SDK is not installed costs
nothing until someone actually selects it.
"""

import importlib
from collections.abc import Callable

from app.services.llm.base import LLMConfigurationError, TranslationBackend

# name -> "module.path:ClassName", resolved on first use.
_BUILTIN_PROVIDERS: dict[str, str] = {
    "gemini": "app.services.llm.gemini_backend:GeminiBackend",
    "openai": "app.services.llm.openai_backend:OpenAIBackend",
}

# name -> factory, for providers registered at runtime (tests, plugins, a
# provider living outside this package).
_REGISTERED: dict[str, Callable[..., TranslationBackend]] = {}


def register_provider(name: str, factory: Callable[..., TranslationBackend]) -> None:
    """Make `factory` selectable as LLM_PROVIDER=<name>.

    Overrides a built-in of the same name, which is what makes the LLM layer
    swappable from outside this package: a caller can replace "openai" wholesale
    without touching any module in it.
    """
    _REGISTERED[name.strip().lower()] = factory


def available_providers() -> list[str]:
    return sorted(set(_BUILTIN_PROVIDERS) | set(_REGISTERED))


def _resolve(name: str) -> Callable[..., TranslationBackend]:
    if name in _REGISTERED:
        return _REGISTERED[name]

    path = _BUILTIN_PROVIDERS.get(name)
    if path is None:
        raise LLMConfigurationError(
            f"unknown LLM provider {name!r} -- known providers: {', '.join(available_providers())}"
        )

    module_path, _, class_name = path.partition(":")
    try:
        module = importlib.import_module(module_path)
    except ImportError as exc:
        # Almost always the vendor SDK, not our module: the provider is
        # selectable but its dependency was never installed.
        raise LLMConfigurationError(
            f"LLM provider {name!r} is selected but its dependencies are not installed "
            f"({exc}). Install them, or set LLM_PROVIDER to one of: "
            f"{', '.join(available_providers())}"
        ) from exc

    return getattr(module, class_name)


def get_backend(provider: str | None = None, **kwargs) -> TranslationBackend:
    """Build the configured translation backend.

    `provider` defaults to settings.LLM_PROVIDER. Any extra kwargs (model,
    api_key, temperature, ...) are passed to the provider's constructor,
    which is how a caller overrides a single field without going through
    the environment.
    """
    from app.core.config import settings

    name = (provider or settings.LLM_PROVIDER or "").strip().lower()
    if not name:
        raise LLMConfigurationError(
            f"LLM_PROVIDER is not set -- choose one of: {', '.join(available_providers())}"
        )

    return _resolve(name)(**kwargs)
