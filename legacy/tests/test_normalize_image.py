"""Unit tests for Phase 2 standalone-image normalization
(app.pipeline.normalize.image).

Fixtures are built by rendering real vector text via reportlab and
rasterizing it through PyMuPDF, then saved as real PNG files on disk --
this produces properly anti-aliased, OCR-legible glyphs.
"""

import io

import fitz
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.platypus import Table, TableStyle

from app.models.udm import BlockType, validate_udm
from app.pipeline.normalize.image import normalize_image


def _render_page_to_image(build_canvas, dpi=200) -> Image.Image:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    build_canvas(c)
    c.showPage()
    c.save()
    doc = fitz.open(stream=buf.getvalue(), filetype="pdf")
    pix = doc[0].get_pixmap(dpi=dpi)
    return Image.open(io.BytesIO(pix.tobytes("png")))


def _save_heading_and_paragraph_png(path, dpi=200) -> None:
    def build(c):
        c.setFont("Helvetica-Bold", 22)
        c.drawString(72, 720, "Certificate of Completion")
        text = c.beginText(72, 670)
        text.setFont("Helvetica", 13)
        for i in range(6):
            text.textLine(f"This is body paragraph line {i} of a scanned certificate document.")
        c.drawText(text)

    _render_page_to_image(build, dpi=dpi).save(path, format="PNG", dpi=(dpi, dpi))


def _save_table_png(path, dpi=200) -> None:
    def build(c):
        c.setFont("Helvetica-Bold", 16)
        c.drawString(72, 740, "Grade Sheet")
        data = [["Subject", "Grade"], ["Mathematics", "A"], ["Physics", "B"]]
        table = Table(data, colWidths=[150, 80])
        table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 1, colors.black), ("FONTSIZE", (0, 0), (-1, -1), 12)]))
        table.wrapOn(c, 400, 200)
        table.drawOn(c, 72, 600)

    _render_page_to_image(build, dpi=dpi).save(path, format="PNG")


def _save_signature_png(path, dpi=200) -> None:
    def build(c):
        text = c.beginText(72, 700)
        text.setFont("Helvetica", 12)
        for i in range(6):
            text.textLine(f"Official body text line {i} of the letter.")
        c.drawText(text)
        path_obj = c.beginPath()
        path_obj.moveTo(100, 100)
        path_obj.lineTo(150, 130)
        path_obj.lineTo(180, 90)
        path_obj.lineTo(220, 120)
        path_obj.lineTo(250, 80)
        path_obj.lineTo(250, 60)
        path_obj.lineTo(100, 60)
        path_obj.close()
        c.setFillColor(colors.black)
        c.drawPath(path_obj, fill=1, stroke=0)

    _render_page_to_image(build, dpi=dpi).save(path, format="PNG")


def test_heading_and_paragraph_classified(tmp_path):
    path = tmp_path / "cert.png"
    _save_heading_and_paragraph_png(path)

    doc = normalize_image(str(path), doc_id="img-1", asset_dir=str(tmp_path / "assets"))

    validate_udm(doc)
    assert doc.doc_id == "img-1"
    assert doc.source_type == "image"
    assert doc.source_language == "en"
    assert len(doc.pages) == 1

    blocks = doc.pages[0].blocks
    types = [b.type for b in blocks]
    assert BlockType.HEADING in types
    assert BlockType.PARAGRAPH in types

    heading = next(b for b in blocks if b.type == BlockType.HEADING)
    assert "Certificate" in heading.text
    assert heading.hierarchy_level == 1


def test_page_geometry_derived_from_dpi_metadata(tmp_path):
    path = tmp_path / "cert.png"
    _save_heading_and_paragraph_png(path, dpi=200)

    doc = normalize_image(str(path), doc_id="img-2", asset_dir=str(tmp_path / "assets"))

    page = doc.pages[0]
    # 1700x2200 px at 200 dpi -> 612x792 pt (Letter)
    assert abs(page.width - 612.0) < 1.0
    assert abs(page.height - 792.0) < 1.0


def test_page_size_is_inferred_when_the_image_states_no_dpi(tmp_path):
    """Regression, from a real scanned letter.

    A PNG usually carries no DPI metadata, and the normalizer used to assume
    200 DPI. A letter scanned at ~72 DPI (604x802px) therefore became a
    217x289pt page -- a 3x4 inch document. It looks perfectly correct on
    screen, because everything scales together, and prints as a miniature.

    Aspect ratio is a property of the scan; resolution is a guess about the
    scanner. So the paper is inferred from the shape.
    """
    path = tmp_path / "letter-no-dpi.png"
    image = _render_page_to_image(
        lambda c: (c.setFont("Helvetica", 12), c.drawString(72, 700, "Scanned letter body text here.")),
        dpi=72,
    )
    image.save(path, format="PNG")  # deliberately no dpi=(...) metadata
    assert "dpi" not in Image.open(path).info  # fixture sanity

    doc = normalize_image(str(path), doc_id="img-dpi", asset_dir=str(tmp_path / "assets"))

    page = doc.pages[0]
    assert abs(page.width - 612.0) < 1.0, f"page is {page.width:.0f}pt wide, not Letter"
    assert abs(page.height - 792.0) < 1.0


def test_an_a4_shaped_scan_is_inferred_as_a4(tmp_path):
    path = tmp_path / "a4.png"
    Image.new("RGB", (595, 842), "white").save(path, format="PNG")

    doc = normalize_image(str(path), doc_id="img-a4", asset_dir=str(tmp_path / "assets"))

    page = doc.pages[0]
    assert abs(page.width - 595.28) < 2.0
    assert abs(page.height - 841.89) < 2.0


def test_implausible_dpi_metadata_is_overridden(tmp_path):
    """A thumbnail tagged 600 DPI is not a 1-inch page. Metadata that implies
    an absurd sheet is metadata that is lying."""
    path = tmp_path / "bogus.png"
    Image.new("RGB", (612, 792), "white").save(path, format="PNG", dpi=(600, 600))

    doc = normalize_image(str(path), doc_id="img-bogus", asset_dir=str(tmp_path / "assets"))

    page = doc.pages[0]
    assert page.width > 500  # not the 73x95pt page 600 DPI would imply
    assert abs(page.width - 612.0) < 1.0


def test_stated_dpi_is_honoured_when_plausible(tmp_path):
    """A scan that says it is 300 DPI is believed -- inference is the fallback,
    not a policy of ignoring the file."""
    path = tmp_path / "300dpi.png"
    Image.new("RGB", (2550, 3300), "white").save(path, format="PNG", dpi=(300, 300))

    doc = normalize_image(str(path), doc_id="img-300", asset_dir=str(tmp_path / "assets"))

    page = doc.pages[0]
    assert abs(page.width - 612.0) < 1.0  # 2550/300*72
    assert abs(page.height - 792.0) < 1.0


def test_aspect_ratio_is_never_distorted(tmp_path):
    """Squeezing a scan onto paper of a slightly different shape would stretch
    every glyph and the signature image with them."""
    path = tmp_path / "odd.png"
    Image.new("RGB", (800, 1000), "white").save(path, format="PNG")  # 0.80, between Letter and A4

    doc = normalize_image(str(path), doc_id="img-odd", asset_dir=str(tmp_path / "assets"))

    page = doc.pages[0]
    # The page is a standard sheet, and the content was scaled uniformly to fit
    # inside it -- so it never exceeds the sheet in either axis.
    assert (page.width, page.height) in {(612.0, 792.0), (595.28, 841.89)}


def test_reading_order_is_sequential_and_unique(tmp_path):
    path = tmp_path / "cert.png"
    _save_heading_and_paragraph_png(path)

    doc = normalize_image(str(path), doc_id="img-3", asset_dir=str(tmp_path / "assets"))

    orders = [b.reading_order for b in doc.pages[0].blocks]
    assert orders == sorted(orders)
    assert len(set(orders)) == len(orders)


def test_table_extracted(tmp_path):
    path = tmp_path / "grades.png"
    _save_table_png(path)

    doc = normalize_image(str(path), doc_id="img-4", asset_dir=str(tmp_path / "assets"))

    validate_udm(doc)
    table_blocks = [b for b in doc.pages[0].blocks if b.type == BlockType.TABLE]
    assert len(table_blocks) == 1
    assert table_blocks[0].is_critical is True
    assert len(table_blocks[0].table.cells) > 0


def test_signature_detected_and_asset_saved(tmp_path):
    asset_dir = tmp_path / "assets"
    path = tmp_path / "letter.png"
    _save_signature_png(path)

    doc = normalize_image(str(path), doc_id="img-5", asset_dir=str(asset_dir))

    validate_udm(doc)
    signatures = [b for b in doc.pages[0].blocks if b.type == BlockType.SIGNATURE]
    assert len(signatures) == 1
    assert signatures[0].is_critical is True
    asset_file = asset_dir / signatures[0].image_asset_id
    assert asset_file.exists()
    assert asset_file.stat().st_size > 0


def test_creates_asset_dir_if_missing(tmp_path):
    path = tmp_path / "cert.png"
    _save_heading_and_paragraph_png(path)
    asset_dir = tmp_path / "does" / "not" / "exist"

    normalize_image(str(path), doc_id="img-6", asset_dir=str(asset_dir))

    assert asset_dir.exists()
