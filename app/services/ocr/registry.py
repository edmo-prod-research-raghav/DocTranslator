"""Provider selection for the OCR layer -- a direct copy of llm/registry.py's
structure, so the two seams behave identically.

`get_backend()` is the only way app/pipeline ever obtains a document analyzer.
Which provider it returns is a config value (OCR_PROVIDER), not an import -- so
switching analyzers is an edit to .env, and adding one we have not thought of is
`register_provider("acme", AcmeBackend)` from anywhere, with no edit here.

Providers are resolved lazily, by dotted path, at first use. A deployment that
never runs Textract therefore never imports boto3 (and a provider whose SDK is
not installed costs nothing until someone selects it) -- which is also what lets
tests register a FakeTextractAnalyzer and never call AWS.
"""

import importlib
from collections.abc import Callable

from app.services.ocr.base import DocumentAnalysisBackend, OcrConfigurationError

# name -> "module.path:ClassName", resolved on first use.
_BUILTIN_PROVIDERS: dict[str, str] = {
    "textract": "app.services.ocr.textract_backend:TextractBackend",
    "azure": "app.services.ocr.azure_backend:AzureDocumentIntelligenceBackend",
}

# name -> factory, for providers registered at runtime (tests, plugins, a
# provider living outside this package).
_REGISTERED: dict[str, Callable[..., DocumentAnalysisBackend]] = {}


def register_provider(name: str, factory: Callable[..., DocumentAnalysisBackend]) -> None:
    """Make `factory` selectable as OCR_PROVIDER=<name>.

    Overrides a built-in of the same name -- which is what lets a test replace
    "textract" wholesale with a fake, so CI never reaches AWS."""
    _REGISTERED[name.strip().lower()] = factory


def available_providers() -> list[str]:
    return sorted(set(_BUILTIN_PROVIDERS) | set(_REGISTERED))


def _resolve(name: str) -> Callable[..., DocumentAnalysisBackend]:
    if name in _REGISTERED:
        return _REGISTERED[name]

    path = _BUILTIN_PROVIDERS.get(name)
    if path is None:
        raise OcrConfigurationError(
            f"unknown OCR provider {name!r} -- known providers: {', '.join(available_providers())}"
        )

    module_path, _, class_name = path.partition(":")
    try:
        module = importlib.import_module(module_path)
    except ImportError as exc:
        # Almost always the vendor SDK (boto3), not our module: the provider is
        # selectable but its dependency was never installed.
        raise OcrConfigurationError(
            f"OCR provider {name!r} is selected but its dependencies are not installed "
            f"({exc}). Install them, or set OCR_PROVIDER to one of: "
            f"{', '.join(available_providers())}"
        ) from exc

    return getattr(module, class_name)


def get_backend(provider: str | None = None, **kwargs) -> DocumentAnalysisBackend:
    """Build the configured document-analysis backend.

    `provider` defaults to settings.OCR_PROVIDER. Extra kwargs (region,
    cache_dir, credentials, ...) are passed to the provider's constructor, which
    is how a caller overrides a single field without going through the
    environment -- e.g. the normalizer passes the job's `cache_dir`.
    """
    from app.core.config import settings

    name = (provider or settings.OCR_PROVIDER or "").strip().lower()
    if not name:
        raise OcrConfigurationError(
            f"OCR_PROVIDER is not set -- choose one of: {', '.join(available_providers())}"
        )

    return _resolve(name)(**kwargs)
