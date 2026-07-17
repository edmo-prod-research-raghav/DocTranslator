"""Unit tests for Phase 2 native PDF normalization (app.pipeline.normalize.pdf_native).

Builds real PDFs with reportlab (text of varying sizes, a platypus
Table for grid-based table detection, and embedded raster images placed
in top vs. bottom-third page zones) and runs normalize_native_pdf
directly -- independent of the orchestrator and API layer -- against a
temp asset directory.
"""

import io

import pytest
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import Table, TableStyle

from app.models.udm import BlockType, validate_udm
from app.pipeline.normalize.pdf_native import normalize_native_pdf


def _heading_and_paragraph_pdf() -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.setFont("Helvetica-Bold", 24)
    c.drawString(72, 740, "Certificate of Completion")

    text = c.beginText(72, 690)
    text.setFont("Helvetica", 11)
    for i in range(15):
        text.textLine(f"This is body paragraph line {i} of the certificate document.")
    c.drawText(text)
    c.showPage()
    c.save()
    return buf.getvalue()


def _table_pdf() -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.setFont("Helvetica-Bold", 16)
    c.drawString(72, 740, "Grade Sheet")

    data = [["Subject", "Grade"], ["Mathematics", "A"], ["Physics", "B+"]]
    table = Table(data, colWidths=[150, 80])
    table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 1, colors.black),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
            ]
        )
    )
    _, table_height = table.wrapOn(c, 400, 200)
    table.drawOn(c, 72, 600)
    c.showPage()
    c.save()
    return buf.getvalue()


def _solid_png_bytes(width: int, height: int, color: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (width, height), color)
    out = io.BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()


def _image_and_signature_pdf() -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)

    text = c.beginText(72, 720)
    text.setFont("Helvetica", 11)
    for i in range(10):
        text.textLine(f"Official letter body text line {i}.")
    c.drawText(text)

    logo = ImageReader(io.BytesIO(_solid_png_bytes(80, 40, (10, 10, 200))))
    c.drawImage(logo, 450, 730, width=80, height=40)

    signature = ImageReader(io.BytesIO(_solid_png_bytes(120, 50, (200, 10, 10))))
    c.drawImage(signature, 72, 60, width=120, height=50)

    c.showPage()
    c.save()
    return buf.getvalue()


def _multi_page_pdf() -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    for page_num in range(2):
        text = c.beginText(72, 720)
        text.setFont("Helvetica", 11)
        text.textLine(f"Page {page_num} body text.")
        c.drawText(text)
        c.showPage()
    c.save()
    return buf.getvalue()


def _write(tmp_path, name: str, content: bytes) -> str:
    path = tmp_path / name
    path.write_bytes(content)
    return str(path)


def test_heading_and_paragraph_classified_correctly(tmp_path):
    path = _write(tmp_path, "cert.pdf", _heading_and_paragraph_pdf())

    doc = normalize_native_pdf(path, doc_id="job-1", asset_dir=str(tmp_path / "assets"))

    validate_udm(doc)
    assert doc.doc_id == "job-1"
    assert doc.source_type == "native_pdf"
    assert len(doc.pages) == 1

    blocks = doc.pages[0].blocks
    types = [b.type for b in blocks]
    assert BlockType.HEADING in types
    assert BlockType.PARAGRAPH in types

    heading = next(b for b in blocks if b.type == BlockType.HEADING)
    paragraph = next(b for b in blocks if b.type == BlockType.PARAGRAPH)
    assert "Certificate of Completion" in heading.text
    assert heading.typography.font_size > paragraph.typography.font_size
    assert heading.hierarchy_level >= 1
    assert paragraph.hierarchy_level == 0
    assert "body paragraph line" in paragraph.text


def test_reading_order_is_sequential_and_unique(tmp_path):
    path = _write(tmp_path, "cert.pdf", _heading_and_paragraph_pdf())

    doc = normalize_native_pdf(path, doc_id="job-1", asset_dir=str(tmp_path / "assets"))

    orders = [b.reading_order for b in doc.pages[0].blocks]
    assert orders == sorted(orders)
    assert len(set(orders)) == len(orders)


def test_table_extracted_with_cell_bboxes_inside_table_bbox(tmp_path):
    path = _write(tmp_path, "grades.pdf", _table_pdf())

    doc = normalize_native_pdf(path, doc_id="job-2", asset_dir=str(tmp_path / "assets"))

    validate_udm(doc)
    table_blocks = [b for b in doc.pages[0].blocks if b.type == BlockType.TABLE]
    assert len(table_blocks) == 1

    table_block = table_blocks[0]
    assert table_block.is_critical is True
    assert table_block.table is not None
    cell_texts = {cell.text for cell in table_block.table.cells}
    assert "Subject" in cell_texts
    assert "Mathematics" in cell_texts
    assert "A" in cell_texts

    tb = table_block.table.bbox
    for cell in table_block.table.cells:
        assert cell.bbox.x0 >= tb.x0 - 1.0
        assert cell.bbox.x1 <= tb.x1 + 1.0
        assert cell.bbox.y0 >= tb.y0 - 1.0
        assert cell.bbox.y1 <= tb.y1 + 1.0


def _nested_ruled_table_pdf() -> bytes:
    """A table whose header cell is itself a ruled box -- exactly what a real
    form looks like, and what pdfplumber reports as a second, inner table."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)

    data = [["Institution", "Reason for\nleaving"], ["Acme Corp", "Relocation"], ["Globex", "Contract end"]]
    table = Table(data, colWidths=[180, 120], rowHeights=[40, 30, 30])
    table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 1, colors.black), ("FONTSIZE", (0, 0), (-1, -1), 10)]))
    table.wrapOn(c, 400, 300)
    table.drawOn(c, 72, 500)

    # A separately-ruled box drawn INSIDE one of the header cells -- the shape
    # that made pdfplumber report a 1-cell "table" of its own.
    c.rect(255, 585, 110, 25, stroke=1, fill=0)
    c.rect(255, 560, 110, 25, stroke=1, fill=0)

    c.showPage()
    c.save()
    return buf.getvalue()


def test_a_table_nested_inside_another_table_is_dropped(tmp_path):
    """Regression, from a real Hindi application form.

    pdfplumber reports the ruled box of a multi-line HEADER CELL as a table in
    its own right: one 11x11 table came back as five, four of them sitting 100%
    inside the real one. Left in, the same header text is translated twice and
    DRAWN twice -- grid lines over grid lines -- so the rendered page
    re-extracts as a 15x17 mess and Phase 8 rightly refuses the document.
    """
    path = _write(tmp_path, "form.pdf", _nested_ruled_table_pdf())

    doc = normalize_native_pdf(path, doc_id="job-nested", asset_dir=str(tmp_path / "assets"))

    validate_udm(doc)
    tables = [b for b in doc.pages[0].blocks if b.type == BlockType.TABLE]
    assert len(tables) == 1, f"{len(tables)} tables kept; nested detections were not dropped"

    # No two tables may overlap each other at all -- that is the invariant.
    for i, a in enumerate(tables):
        for b in tables[i + 1 :]:
            overlap_x = min(a.bbox.x1, b.bbox.x1) - max(a.bbox.x0, b.bbox.x0)
            overlap_y = min(a.bbox.y1, b.bbox.y1) - max(a.bbox.y0, b.bbox.y0)
            assert overlap_x <= 0 or overlap_y <= 0

    # The surviving table still holds the content the nested boxes covered.
    cell_text = " ".join(cell.text for cell in tables[0].table.cells)
    assert "Institution" in cell_text
    assert "leaving" in cell_text


def test_table_cell_text_not_duplicated_as_paragraph_block(tmp_path):
    path = _write(tmp_path, "grades.pdf", _table_pdf())

    doc = normalize_native_pdf(path, doc_id="job-2", asset_dir=str(tmp_path / "assets"))

    paragraph_blocks = [b for b in doc.pages[0].blocks if b.type in (BlockType.PARAGRAPH, BlockType.HEADING)]
    joined = " ".join(b.text or "" for b in paragraph_blocks)
    assert "Mathematics" not in joined
    assert "Physics" not in joined


def test_images_extracted_and_signature_zone_classified(tmp_path):
    asset_dir = tmp_path / "assets"
    path = _write(tmp_path, "letter.pdf", _image_and_signature_pdf())

    doc = normalize_native_pdf(path, doc_id="job-3", asset_dir=str(asset_dir))

    validate_udm(doc)
    blocks = doc.pages[0].blocks
    images = [b for b in blocks if b.type == BlockType.IMAGE]
    signatures = [b for b in blocks if b.type == BlockType.SIGNATURE]

    assert len(images) == 1
    assert len(signatures) == 1
    assert signatures[0].is_critical is True
    assert images[0].is_critical is False

    for block in images + signatures:
        asset_file = asset_dir / block.image_asset_id
        assert asset_file.exists()
        assert asset_file.stat().st_size > 0

    assert doc.asset_dir == str(asset_dir)


def test_multi_page_document_produces_one_udm_page_per_pdf_page(tmp_path):
    path = _write(tmp_path, "multi.pdf", _multi_page_pdf())

    doc = normalize_native_pdf(path, doc_id="job-4", asset_dir=str(tmp_path / "assets"))

    validate_udm(doc)
    assert len(doc.pages) == 2
    assert doc.pages[0].index == 0
    assert doc.pages[1].index == 1
    assert "Page 0" in doc.pages[0].blocks[0].text
    assert "Page 1" in doc.pages[1].blocks[0].text


def test_zero_page_pdf_raises(monkeypatch, tmp_path):
    class _EmptyDoc:
        page_count = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

        def __iter__(self):
            return iter([])

    monkeypatch.setattr("app.pipeline.normalize.pdf_native.fitz.open", lambda _path: _EmptyDoc())

    with pytest.raises(ValueError):
        normalize_native_pdf(str(tmp_path / "empty.pdf"), doc_id="job-5", asset_dir=str(tmp_path / "assets"))


def test_creates_asset_dir_if_missing(tmp_path):
    path = _write(tmp_path, "cert.pdf", _heading_and_paragraph_pdf())
    asset_dir = tmp_path / "does" / "not" / "exist"

    normalize_native_pdf(path, doc_id="job-6", asset_dir=str(asset_dir))

    assert asset_dir.exists()
