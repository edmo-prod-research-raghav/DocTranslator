"""Unit tests for Phase 2 DOCX normalization (app.pipeline.normalize.docx).

Builds real .docx files with python-docx (heading/paragraph styles, a
table with a horizontally-merged cell, inline images placed early vs.
late in the flow, a long multi-page-forcing document, and an empty/
corrupt file) and runs normalize_docx directly -- independent of the
orchestrator and API layer -- against a temp asset directory.
"""

import io

import pytest
from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from docx.shared import Inches
from PIL import Image

from app.models.udm import BlockType, validate_udm
from app.pipeline.normalize.docx import normalize_docx


def _solid_png_bytes(width: int, height: int, color: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (width, height), color)
    out = io.BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()


def _save(doc: Document, tmp_path, name: str) -> str:
    path = tmp_path / name
    doc.save(str(path))
    return str(path)


def test_heading_and_paragraph_classified_from_style(tmp_path):
    doc = Document()
    doc.add_heading("Certificate of Completion", level=1)
    doc.add_paragraph("This is the body paragraph describing the achievement.")
    path = _save(doc, tmp_path, "cert.docx")

    result = normalize_docx(path, doc_id="job-1", asset_dir=str(tmp_path / "assets"))

    validate_udm(result)
    assert result.doc_id == "job-1"
    assert result.source_type == "docx"

    blocks = result.pages[0].blocks
    types = [b.type for b in blocks]
    assert BlockType.HEADING in types
    assert BlockType.PARAGRAPH in types

    heading = next(b for b in blocks if b.type == BlockType.HEADING)
    paragraph = next(b for b in blocks if b.type == BlockType.PARAGRAPH)
    assert heading.text == "Certificate of Completion"
    assert heading.hierarchy_level == 1
    assert paragraph.hierarchy_level == 0
    assert "body paragraph" in paragraph.text


def test_heading_typography_is_inherited_from_the_paragraph_style(tmp_path):
    """Word stores a heading's size and weight on the STYLE, not on the run:
    a Heading 1 run reports font.size is None and font.bold is None. Reading
    only the run normalizes every heading as ordinary body text, and the
    Phase 7 PDF then renders visually flat, with no heading hierarchy."""
    doc = Document()
    doc.add_heading("Certificate of Completion", level=1)
    doc.add_heading("Grades", level=2)
    doc.add_paragraph("Ordinary body text.")
    path = _save(doc, tmp_path, "styled.docx")

    result = normalize_docx(path, doc_id="job-1", asset_dir=str(tmp_path / "assets"))

    blocks = result.pages[0].blocks
    h1 = next(b for b in blocks if b.text == "Certificate of Completion")
    h2 = next(b for b in blocks if b.text == "Grades")
    body = next(b for b in blocks if b.type == BlockType.PARAGRAPH)

    assert h1.typography.is_bold is True
    assert h2.typography.is_bold is True
    assert body.typography.is_bold is False

    # A heading is bigger than body text, and h1 is bigger than h2.
    assert h1.typography.font_size > body.typography.font_size
    assert h1.typography.font_size > h2.typography.font_size
    assert h2.typography.font_size > body.typography.font_size


def test_direct_run_formatting_still_wins_over_the_style(tmp_path):
    doc = Document()
    paragraph = doc.add_heading("Overridden Heading", level=1)
    paragraph.runs[0].font.bold = False  # explicit run formatting beats the style
    path = _save(doc, tmp_path, "override.docx")

    result = normalize_docx(path, doc_id="job-1", asset_dir=str(tmp_path / "assets"))

    heading = next(b for b in result.pages[0].blocks if b.text == "Overridden Heading")
    assert heading.typography.is_bold is False


def test_title_style_outranks_heading_one(tmp_path):
    doc = Document()
    doc.add_paragraph("Document Title", style="Title")
    doc.add_heading("Section", level=1)
    path = _save(doc, tmp_path, "title.docx")

    result = normalize_docx(path, doc_id="job-1b", asset_dir=str(tmp_path / "assets"))

    title_block, heading_block = result.pages[0].blocks[:2]
    assert title_block.type == BlockType.HEADING
    assert title_block.hierarchy_level == 0
    assert heading_block.hierarchy_level == 1


def test_list_style_classified_as_list(tmp_path):
    doc = Document()
    doc.add_paragraph("First bullet", style="List Bullet")
    doc.add_paragraph("Second bullet", style="List Bullet")
    path = _save(doc, tmp_path, "list.docx")

    result = normalize_docx(path, doc_id="job-1c", asset_dir=str(tmp_path / "assets"))

    types = [b.type for b in result.pages[0].blocks]
    assert types == [BlockType.LIST, BlockType.LIST]


def test_reading_order_is_sequential_and_unique(tmp_path):
    doc = Document()
    doc.add_heading("Title", level=1)
    for i in range(5):
        doc.add_paragraph(f"Paragraph number {i}.")
    path = _save(doc, tmp_path, "order.docx")

    result = normalize_docx(path, doc_id="job-2", asset_dir=str(tmp_path / "assets"))

    orders = [b.reading_order for page in result.pages for b in page.blocks]
    assert orders == sorted(orders)
    assert len(set(orders)) == len(orders)


def test_table_with_merged_cell_has_col_span_and_no_duplicate_text(tmp_path):
    doc = Document()
    doc.add_heading("Grade Sheet", level=1)
    table = doc.add_table(rows=3, cols=2)
    table.cell(0, 0).text = "Subject"
    table.cell(0, 1).text = "Grade"
    table.cell(1, 0).text = "Mathematics"
    table.cell(1, 1).text = "A"
    table.cell(2, 0).merge(table.cell(2, 1))
    table.cell(2, 0).text = "Signed by the registrar"
    path = _save(doc, tmp_path, "grades.docx")

    result = normalize_docx(path, doc_id="job-3", asset_dir=str(tmp_path / "assets"))

    validate_udm(result)
    table_blocks = [b for b in result.pages[0].blocks if b.type == BlockType.TABLE]
    assert len(table_blocks) == 1
    table_block = table_blocks[0]
    assert table_block.is_critical is True

    cells = table_block.table.cells
    merged_row_cells = [c for c in cells if c.row == 2]
    assert len(merged_row_cells) == 1
    assert merged_row_cells[0].col_span == 2
    assert merged_row_cells[0].text == "Signed by the registrar"

    cell_texts = [c.text for c in cells]
    assert cell_texts.count("Signed by the registrar") == 1

    tb = table_block.table.bbox
    for cell in cells:
        assert cell.bbox.x0 >= tb.x0 - 1.0
        assert cell.bbox.x1 <= tb.x1 + 1.0
        assert cell.bbox.y0 >= tb.y0 - 1.0
        assert cell.bbox.y1 <= tb.y1 + 1.0


def test_early_image_classified_as_image(tmp_path):
    doc = Document()
    doc.add_paragraph("Letterhead text.")
    doc.add_picture(io.BytesIO(_solid_png_bytes(80, 40, (10, 10, 200))), width=Inches(1))
    path = _save(doc, tmp_path, "logo.docx")

    result = normalize_docx(path, doc_id="job-4", asset_dir=str(tmp_path / "assets"))

    images = [b for b in result.pages[0].blocks if b.type == BlockType.IMAGE]
    signatures = [b for b in result.pages[0].blocks if b.type == BlockType.SIGNATURE]
    assert len(images) == 1
    assert len(signatures) == 0
    assert images[0].is_critical is False


def test_late_image_classified_as_signature(tmp_path):
    asset_dir = tmp_path / "assets"
    doc = Document()
    doc.add_heading("Official Letter", level=1)
    for i in range(40):
        doc.add_paragraph(f"Body paragraph number {i} of the official letter.")
    doc.add_picture(io.BytesIO(_solid_png_bytes(120, 50, (200, 10, 10))), width=Inches(1.5))
    path = _save(doc, tmp_path, "letter.docx")

    result = normalize_docx(path, doc_id="job-5", asset_dir=str(asset_dir))

    validate_udm(result)
    all_blocks = [b for page in result.pages for b in page.blocks]
    signatures = [b for b in all_blocks if b.type == BlockType.SIGNATURE]
    assert len(signatures) == 1
    assert signatures[0].is_critical is True

    asset_file = asset_dir / signatures[0].image_asset_id
    assert asset_file.exists()
    assert asset_file.stat().st_size > 0


def test_long_document_forces_multiple_pages(tmp_path):
    doc = Document()
    doc.add_heading("Long Document", level=1)
    for i in range(120):
        doc.add_paragraph(f"This is repeated body paragraph number {i} to force pagination.")
    path = _save(doc, tmp_path, "long.docx")

    result = normalize_docx(path, doc_id="job-6", asset_dir=str(tmp_path / "assets"))

    validate_udm(result)
    assert len(result.pages) > 1
    for page in result.pages:
        assert page.width > 0
        assert page.height > 0


def test_empty_document_produces_single_empty_page(tmp_path):
    doc = Document()
    path = _save(doc, tmp_path, "empty.docx")

    result = normalize_docx(path, doc_id="job-7", asset_dir=str(tmp_path / "assets"))

    validate_udm(result)
    assert len(result.pages) == 1
    assert result.pages[0].blocks == []


def test_corrupt_docx_raises(tmp_path):
    path = tmp_path / "corrupt.docx"
    path.write_bytes(b"not a real docx file at all")

    with pytest.raises(PackageNotFoundError):
        normalize_docx(str(path), doc_id="job-8", asset_dir=str(tmp_path / "assets"))


def test_creates_asset_dir_if_missing(tmp_path):
    doc = Document()
    doc.add_paragraph("Some text.")
    path = _save(doc, tmp_path, "plain.docx")
    asset_dir = tmp_path / "does" / "not" / "exist"

    normalize_docx(path, doc_id="job-9", asset_dir=str(asset_dir))

    assert asset_dir.exists()


def test_blank_paragraphs_do_not_produce_blocks(tmp_path):
    doc = Document()
    doc.add_paragraph("First paragraph.")
    doc.add_paragraph("")
    doc.add_paragraph("Second paragraph.")
    path = _save(doc, tmp_path, "blanks.docx")

    result = normalize_docx(path, doc_id="job-10", asset_dir=str(tmp_path / "assets"))

    texts = [b.text for b in result.pages[0].blocks]
    assert texts == ["First paragraph.", "Second paragraph."]
