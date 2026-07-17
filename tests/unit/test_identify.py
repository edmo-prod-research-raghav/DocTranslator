"""Unit tests for Phase 1 native/scanned PDF classification.

Builds real PDFs with reportlab/PyMuPDF (native text pages, image-only
"scanned" pages, sparse title pages, and hybrid multi-page documents)
so classification is exercised against genuine PyMuPDF text extraction
rather than mocked page objects.
"""

import io

import fitz
import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from app.pipeline.identify import PageClassification, classify_pdf, identify


def _native_text_page_pdf() -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    text = c.beginText(72, 720)
    text.setFont("Helvetica", 11)
    paragraph = (
        "This is to certify that the bearer of this document has successfully "
        "completed all requirements of the program of study and is hereby "
        "awarded this certificate in recognition of academic achievement. "
    )
    line = ""
    for word in (paragraph * 15).split():
        if len(line) + len(word) > 90:
            text.textLine(line)
            line = word
        else:
            line += " " + word
    text.textLine(line)
    c.drawText(text)
    c.showPage()
    c.save()
    return buf.getvalue()


def _scanned_page_pdf() -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.rect(0, 0, letter[0], letter[1], fill=1)
    c.showPage()
    c.save()
    return buf.getvalue()


def _scanned_page_with_stray_page_number_pdf() -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.rect(0, 0, letter[0], letter[1], fill=1)
    c.setFont("Helvetica", 8)
    c.drawString(500, 20, "12")
    c.showPage()
    c.save()
    return buf.getvalue()


def _sparse_title_page_pdf() -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.setFont("Helvetica-Bold", 24)
    c.drawCentredString(letter[0] / 2, letter[1] / 2, "Certificate of Completion")
    c.showPage()
    c.save()
    return buf.getvalue()


def _text_with_signature_block_pdf() -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    text = c.beginText(72, 700)
    text.setFont("Helvetica", 11)
    for i in range(30):
        text.textLine(f"Line {i}: some certificate body text goes here for line number {i}.")
    c.drawText(text)
    c.rect(72, 100, 150, 50, fill=1)  # embedded "signature" image
    c.showPage()
    c.save()
    return buf.getvalue()


def _page_of(pdf_bytes: bytes):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    return doc, doc[0]


def _merge_pdfs(*pdf_byte_sets: bytes) -> bytes:
    merged = fitz.open()
    for pdf_bytes in pdf_byte_sets:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as part:
            merged.insert_pdf(part)
    return merged.tobytes()


def _write(tmp_path, name: str, content: bytes) -> str:
    path = tmp_path / name
    path.write_bytes(content)
    return str(path)


# --- classify_pdf_page (calibration cases) ---------------------------------


def test_full_text_page_is_native():
    doc, page = _page_of(_native_text_page_pdf())
    from app.pipeline.identify import classify_pdf_page

    assert classify_pdf_page(page) == PageClassification.NATIVE
    doc.close()


def test_fully_scanned_page_is_scanned():
    doc, page = _page_of(_scanned_page_pdf())
    from app.pipeline.identify import classify_pdf_page

    assert classify_pdf_page(page) == PageClassification.SCANNED
    doc.close()


def test_sparse_title_page_is_still_native():
    """A cover/title page with little text but real text should not be
    misclassified as scanned just because it's mostly whitespace."""
    doc, page = _page_of(_sparse_title_page_pdf())
    from app.pipeline.identify import classify_pdf_page

    assert classify_pdf_page(page) == PageClassification.NATIVE
    doc.close()


def test_scanned_page_with_stray_page_number_is_still_scanned():
    """A scan with a tiny stamped page number shouldn't flip to native."""
    doc, page = _page_of(_scanned_page_with_stray_page_number_pdf())
    from app.pipeline.identify import classify_pdf_page

    assert classify_pdf_page(page) == PageClassification.SCANNED
    doc.close()


def test_text_page_with_embedded_signature_image_is_native():
    """A native page shouldn't be misclassified as scanned just because
    it embeds a raster image (e.g. a signature block)."""
    doc, page = _page_of(_text_with_signature_block_pdf())
    from app.pipeline.identify import classify_pdf_page

    assert classify_pdf_page(page) == PageClassification.NATIVE
    doc.close()


# --- classify_pdf (document-level, per-page list) --------------------------


def test_all_native_document(tmp_path):
    pdf_bytes = _merge_pdfs(_native_text_page_pdf(), _native_text_page_pdf())
    path = _write(tmp_path, "native.pdf", pdf_bytes)

    result = classify_pdf(path)

    assert result.pages == [PageClassification.NATIVE, PageClassification.NATIVE]
    assert result.source_type == "native_pdf"
    assert result.is_hybrid is False


def test_all_scanned_document(tmp_path):
    pdf_bytes = _merge_pdfs(_scanned_page_pdf(), _scanned_page_pdf())
    path = _write(tmp_path, "scanned.pdf", pdf_bytes)

    result = classify_pdf(path)

    assert result.pages == [PageClassification.SCANNED, PageClassification.SCANNED]
    assert result.source_type == "scanned_pdf"
    assert result.is_hybrid is False


def test_hybrid_document_with_one_scanned_page(tmp_path):
    """Definition-of-Done edge case: a PDF with one embedded scanned page
    among otherwise-native pages must be classified per page, not forced
    to a single document-wide label."""
    pdf_bytes = _merge_pdfs(
        _native_text_page_pdf(),
        _scanned_page_pdf(),
        _native_text_page_pdf(),
    )
    path = _write(tmp_path, "hybrid.pdf", pdf_bytes)

    result = classify_pdf(path)

    assert result.pages == [
        PageClassification.NATIVE,
        PageClassification.SCANNED,
        PageClassification.NATIVE,
    ]
    assert result.source_type == "native_pdf"
    assert result.is_hybrid is True


def test_classify_pdf_raises_on_empty_document(monkeypatch, tmp_path):
    """PyMuPDF itself refuses to write a real zero-page PDF, so a
    zero-page document (e.g. from a corrupt/truncated file that still
    opens) is exercised via a stub rather than a file on disk."""

    class _EmptyDoc:
        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

        def __iter__(self):
            return iter([])

    monkeypatch.setattr("app.pipeline.identify.fitz.open", lambda _path: _EmptyDoc())

    with pytest.raises(ValueError):
        classify_pdf(str(tmp_path / "empty.pdf"))


# --- identify() dispatch -----------------------------------------------


def test_identify_dispatches_pdf_to_classification(tmp_path):
    path = _write(tmp_path, "doc.pdf", _native_text_page_pdf())
    assert identify(path, category="pdf") == "native_pdf"


def test_identify_dispatches_scanned_pdf(tmp_path):
    path = _write(tmp_path, "doc.pdf", _scanned_page_pdf())
    assert identify(path, category="pdf") == "scanned_pdf"


def test_identify_passes_through_image_without_opening_file():
    assert identify("/nonexistent/path.png", category="image") == "image"


def test_identify_passes_through_docx_without_opening_file():
    assert identify("/nonexistent/path.docx", category="docx") == "docx"


def test_identify_rejects_unknown_category():
    with pytest.raises(ValueError):
        identify("/nonexistent/path", category="bogus")
