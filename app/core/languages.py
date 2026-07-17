"""The target languages a user may translate INTO.

Distinct from the SOURCE-language gate (app/pipeline/language_gate.py): what
DocFlow can read is bounded by Textract's Latin-script coverage, but what it
can write is bounded only by the LLM and the bundled Noto fonts -- so Turkish
is a valid target even though Textract cannot read it as a source. Every
target here is Latin-script, fully covered by the embedded Noto Sans/Serif
faces, so the introduced-tofu validation gate holds for all of them.

One authority for the codes: the upload endpoints validate against it, the
planner stamps it onto the plan, and the translator names it in the prompt.
"""

from app.core.exceptions import UnsupportedLanguageError

DEFAULT_TARGET = "en"

# ISO 639-1 code -> the English name used in LLM prompts and error messages.
TARGET_LANGUAGES: dict[str, str] = {
    "en": "English",
    "fr": "French",
    "pt": "Portuguese",
    "es": "Spanish",
    "tr": "Turkish",
    "de": "German",
    "it": "Italian",
}


def normalize_target(code: str | None) -> str:
    """Validate a user-supplied target-language code; empty/None means the
    default (English). Raises UnsupportedLanguageError (-> 422) on anything
    not in TARGET_LANGUAGES, so a typo'd form value fails at upload rather
    than surfacing mid-pipeline as a mistranslated document."""
    if not code:
        return DEFAULT_TARGET
    normalized = code.strip().lower()
    if normalized not in TARGET_LANGUAGES:
        supported = ", ".join(f"{c} ({n})" for c, n in TARGET_LANGUAGES.items())
        raise UnsupportedLanguageError(
            f"unsupported target language {code!r}; supported targets: {supported}"
        )
    return normalized


def target_name(code: str | None) -> str:
    """The display/prompt name for a target code; unknown or missing codes
    fall back to English rather than failing a job over a label."""
    return TARGET_LANGUAGES.get((code or DEFAULT_TARGET).strip().lower(), "English")
