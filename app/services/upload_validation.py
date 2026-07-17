"""Upload validation (Phase 1 intake / Section 5.4).

Validates that an uploaded file is a well-formed file of a type
DocFlow supports by cross-checking three independent signals -- the
file's magic bytes, its filename extension, and its client-declared
Content-Type -- so a renamed or mislabeled file is rejected before it
ever reaches a pipeline phase.

This module does NOT classify a PDF as native vs. scanned; that
per-page classification is app/pipeline/identify.py, a later Phase 1
step that requires opening the file.
"""

import filetype

from app.core.exceptions import UnsupportedFileTypeError

# Large enough to cover filetype's OOXML (DOCX) zip-entry search window
# (it scans up to ~4 zip entries, ~6000 bytes each) with margin, while
# still being tiny relative to any real document.
HEADER_SNIFF_SIZE = 65536

# Declared Content-Types that carry no real signal (browsers/clients
# fall back to these when they don't recognize the extension) -- not
# treated as a mismatch on their own.
_INCONCLUSIVE_DECLARED_MIMES = {"application/octet-stream", "", None}

# detected (magic-byte) mime -> category + the filename extensions and
# declared Content-Types DocFlow accepts for it.
_SUPPORTED_TYPES: dict[str, dict] = {
    "application/pdf": {
        "category": "pdf",
        "extensions": {"pdf"},
        "declared_mimes": {"application/pdf"},
    },
    "image/png": {
        "category": "image",
        "extensions": {"png"},
        "declared_mimes": {"image/png"},
    },
    "image/jpeg": {
        "category": "image",
        "extensions": {"jpg", "jpeg"},
        "declared_mimes": {"image/jpeg", "image/jpg"},
    },
    "image/tiff": {
        "category": "image",
        "extensions": {"tif", "tiff"},
        "declared_mimes": {"image/tiff"},
    },
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": {
        "category": "docx",
        "extensions": {"docx"},
        "declared_mimes": {
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        },
    },
}

SUPPORTED_EXTENSIONS = frozenset(
    ext for spec in _SUPPORTED_TYPES.values() for ext in spec["extensions"]
)


def _extension_of(filename: str | None) -> str:
    if not filename or "." not in filename:
        return ""
    return filename.rsplit(".", 1)[-1].lower()


def validate_upload(filename: str | None, header: bytes, declared_content_type: str | None) -> str:
    """Validate an upload's magic bytes, extension, and declared MIME type.

    `header` only needs to be the first HEADER_SNIFF_SIZE bytes of the
    file, not the whole thing. Returns the detected category
    ("pdf" | "image" | "docx") on success. Raises
    UnsupportedFileTypeError on any check failure.
    """
    kind = filetype.guess(header)
    if kind is None or kind.mime not in _SUPPORTED_TYPES:
        detected = kind.mime if kind else "unrecognized"
        raise UnsupportedFileTypeError(
            f"unsupported file content (detected: {detected}); "
            "DocFlow accepts PDF, PNG, JPEG, TIFF, and DOCX files"
        )

    spec = _SUPPORTED_TYPES[kind.mime]

    extension = _extension_of(filename)
    if extension not in spec["extensions"]:
        raise UnsupportedFileTypeError(
            f"filename extension '.{extension or '?'}' does not match detected "
            f"content type '{kind.mime}' (expected one of: {sorted(spec['extensions'])})"
        )

    if (
        declared_content_type not in _INCONCLUSIVE_DECLARED_MIMES
        and declared_content_type not in spec["declared_mimes"]
    ):
        raise UnsupportedFileTypeError(
            f"declared Content-Type '{declared_content_type}' does not match detected "
            f"content type '{kind.mime}'"
        )

    return spec["category"]
