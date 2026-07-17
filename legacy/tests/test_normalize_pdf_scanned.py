"""Unit tests for Phase 2 scanned-PDF normalization
(app.pipeline.normalize.pdf_scanned).

Fixtures are genuine scanned (image-only, zero extractable text) PDFs:
real vector text is rendered via reportlab, rasterized through PyMuPDF,
then re-embedded as a full-page image with no separate PDF text layer
-- exactly what a real scanner/OCR intake would produce.
"""

import io

import fitz
import pytest
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from app.models.udm import BlockType, validate_udm
from app.pipeline.normalize.pdf_scanned import normalize_scanned_pdf


def _render_page_to_png_bytes(build_canvas, dpi=200) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    build_canvas(c)
    c.showPage()
    c.save()
    doc = fitz.open(stream=buf.getvalue(), filetype="pdf")
    pix = doc[0].get_pixmap(dpi=dpi)
    return pix.tobytes("png")


def _scanned_pdf_from_pages(build_canvas_fns: list, dpi=200) -> bytes:
    """Builds a genuine scanned PDF: each page is a full-page raster
    image (with no extractable PDF text layer) baked from real,
    OCR-legible vector text."""
    out = fitz.open()
    for build_canvas in build_canvas_fns:
        png_bytes = _render_page_to_png_bytes(build_canvas, dpi=dpi)
        img_doc = fitz.open("png", png_bytes)
        pdf_bytes = img_doc.convert_to_pdf()
        img_pdf = fitz.open("pdf", pdf_bytes)
        out.insert_pdf(img_pdf)
    return out.tobytes()


def _heading_and_paragraph_page(c):
    c.setFont("Helvetica-Bold", 22)
    c.drawString(72, 720, "Certificate of Completion")
    text = c.beginText(72, 670)
    text.setFont("Helvetica", 13)
    for i in range(6):
        text.textLine(f"This is body paragraph line {i} of a scanned certificate document.")
    c.drawText(text)


def _signature_page(c):
    text = c.beginText(72, 700)
    text.setFont("Helvetica", 12)
    for i in range(6):
        text.textLine(f"Official body text line {i} of the letter.")
    c.drawText(text)
    path = c.beginPath()
    path.moveTo(100, 100)
    path.lineTo(150, 130)
    path.lineTo(180, 90)
    path.lineTo(220, 120)
    path.lineTo(250, 80)
    path.lineTo(250, 60)
    path.lineTo(100, 60)
    path.close()
    c.setFillColor(colors.black)
    c.drawPath(path, fill=1, stroke=0)


def _write(tmp_path, name, content):
    path = tmp_path / name
    path.write_bytes(content)
    return str(path)


def test_page_is_genuinely_image_only(tmp_path):
    """Sanity check on the fixture-building helper itself: no PDF text
    layer, so this only exercises OCR, never native extraction."""
    pdf_bytes = _scanned_pdf_from_pages([_heading_and_paragraph_page])
    path = _write(tmp_path, "cert.pdf", pdf_bytes)

    with fitz.open(path) as doc:
        assert doc[0].get_text("text").strip() == ""


def test_heading_and_paragraph_classified(tmp_path):
    pdf_bytes = _scanned_pdf_from_pages([_heading_and_paragraph_page])
    path = _write(tmp_path, "cert.pdf", pdf_bytes)

    doc = normalize_scanned_pdf(path, doc_id="scan-1", asset_dir=str(tmp_path / "assets"))

    validate_udm(doc)
    assert doc.doc_id == "scan-1"
    assert doc.source_type == "scanned_pdf"
    assert doc.source_language == "en"
    assert len(doc.pages) == 1

    blocks = doc.pages[0].blocks
    types = [b.type for b in blocks]
    assert BlockType.HEADING in types
    assert BlockType.PARAGRAPH in types
    heading = next(b for b in blocks if b.type == BlockType.HEADING)
    assert "Certificate" in heading.text


def test_page_geometry_matches_real_pdf_page_size(tmp_path):
    pdf_bytes = _scanned_pdf_from_pages([_heading_and_paragraph_page])
    path = _write(tmp_path, "cert.pdf", pdf_bytes)

    doc = normalize_scanned_pdf(path, doc_id="scan-2", asset_dir=str(tmp_path / "assets"))

    page = doc.pages[0]
    assert abs(page.width - 612.0) < 1.0
    assert abs(page.height - 792.0) < 1.0


def test_multi_page_document_has_sequential_reading_order(tmp_path):
    pdf_bytes = _scanned_pdf_from_pages([_heading_and_paragraph_page, _heading_and_paragraph_page])
    path = _write(tmp_path, "multi.pdf", pdf_bytes)

    doc = normalize_scanned_pdf(path, doc_id="scan-3", asset_dir=str(tmp_path / "assets"))

    validate_udm(doc)
    assert len(doc.pages) == 2
    orders = [b.reading_order for page in doc.pages for b in page.blocks]
    assert orders == sorted(orders)
    assert len(set(orders)) == len(orders)
    assert doc.pages[1].blocks[0].reading_order > doc.pages[0].blocks[-1].reading_order


def test_signature_detected_and_asset_saved(tmp_path):
    asset_dir = tmp_path / "assets"
    pdf_bytes = _scanned_pdf_from_pages([_signature_page])
    path = _write(tmp_path, "letter.pdf", pdf_bytes)

    doc = normalize_scanned_pdf(path, doc_id="scan-4", asset_dir=str(asset_dir))

    validate_udm(doc)
    signatures = [b for b in doc.pages[0].blocks if b.type == BlockType.SIGNATURE]
    assert len(signatures) == 1
    assert signatures[0].is_critical is True
    asset_file = asset_dir / signatures[0].image_asset_id
    assert asset_file.exists()
    assert asset_file.stat().st_size > 0


def test_zero_page_pdf_raises(monkeypatch, tmp_path):
    class _EmptyDoc:
        page_count = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

        def __iter__(self):
            return iter([])

    monkeypatch.setattr("app.pipeline.normalize.pdf_scanned.fitz.open", lambda _path: _EmptyDoc())

    with pytest.raises(ValueError):
        normalize_scanned_pdf(str(tmp_path / "empty.pdf"), doc_id="scan-5", asset_dir=str(tmp_path / "assets"))


def test_creates_asset_dir_if_missing(tmp_path):
    pdf_bytes = _scanned_pdf_from_pages([_heading_and_paragraph_page])
    path = _write(tmp_path, "cert.pdf", pdf_bytes)
    asset_dir = tmp_path / "does" / "not" / "exist"

    normalize_scanned_pdf(path, doc_id="scan-6", asset_dir=str(asset_dir))

    assert asset_dir.exists()
