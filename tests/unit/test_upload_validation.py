"""Unit tests for upload validation (magic bytes, extension, MIME, supported-type check).

Runs against real byte signatures for each supported format, independent
of the API layer, the job service, and any pipeline phase.
"""

import io

import pytest
from docx import Document

from app.core.exceptions import UnsupportedFileTypeError
from app.services import upload_validation

PDF_BYTES = b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF"
PNG_BYTES = bytes.fromhex("89504e470d0a1a0a") + b"\x00" * 20
JPEG_BYTES = bytes.fromhex("ffd8ffe000104a46494600010100000100010000")
TIFF_BYTES = bytes.fromhex("49492a0008000000") + b"\x00" * 10
PLAIN_TEXT_BYTES = b"just some plain text, not a real document at all"


def _docx_bytes() -> bytes:
    buf = io.BytesIO()
    Document().save(buf)
    return buf.getvalue()


@pytest.mark.parametrize(
    ("filename", "header", "declared_mime", "expected_category"),
    [
        ("sample.pdf", PDF_BYTES, "application/pdf", "pdf"),
        ("sample.png", PNG_BYTES, "image/png", "image"),
        ("sample.jpg", JPEG_BYTES, "image/jpeg", "image"),
        ("sample.jpeg", JPEG_BYTES, "image/jpeg", "image"),
        ("sample.tif", TIFF_BYTES, "image/tiff", "image"),
        ("sample.tiff", TIFF_BYTES, "image/tiff", "image"),
    ],
)
def test_accepts_supported_types(filename, header, declared_mime, expected_category):
    assert upload_validation.validate_upload(filename, header, declared_mime) == expected_category


def test_accepts_docx():
    category = upload_validation.validate_upload(
        "sample.docx",
        _docx_bytes(),
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )
    assert category == "docx"


@pytest.mark.parametrize("declared_mime", ["application/octet-stream", "", None])
def test_generic_declared_mime_does_not_block_valid_upload(declared_mime):
    assert upload_validation.validate_upload("sample.pdf", PDF_BYTES, declared_mime) == "pdf"


def test_rejects_unrecognized_content():
    with pytest.raises(UnsupportedFileTypeError):
        upload_validation.validate_upload("notes.pdf", PLAIN_TEXT_BYTES, "application/pdf")


def test_rejects_unsupported_but_recognized_format():
    gif_bytes = bytes.fromhex("474946383961") + b"\x00" * 10
    with pytest.raises(UnsupportedFileTypeError):
        upload_validation.validate_upload("animation.gif", gif_bytes, "image/gif")


def test_rejects_extension_mismatch_spoofed_as_pdf():
    # real content is PNG, filename claims PDF
    with pytest.raises(UnsupportedFileTypeError):
        upload_validation.validate_upload("fake.pdf", PNG_BYTES, "application/pdf")


def test_rejects_missing_extension():
    with pytest.raises(UnsupportedFileTypeError):
        upload_validation.validate_upload("no_extension_at_all", PDF_BYTES, "application/pdf")


def test_rejects_declared_mime_mismatch():
    # real content and extension both say PNG, but the client declared a PDF Content-Type
    with pytest.raises(UnsupportedFileTypeError):
        upload_validation.validate_upload("sample.png", PNG_BYTES, "application/pdf")


def test_rejects_plain_zip_masquerading_as_docx():
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("hello.txt", "hi")

    with pytest.raises(UnsupportedFileTypeError):
        upload_validation.validate_upload(
            "fake.docx",
            buf.getvalue(),
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )


def test_rejects_empty_file():
    with pytest.raises(UnsupportedFileTypeError):
        upload_validation.validate_upload("empty.pdf", b"", "application/pdf")
