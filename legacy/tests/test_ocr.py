"""Unit tests for the shared OCR pipeline (app.pipeline.normalize.ocr).

Fixtures are built by rendering real vector text via reportlab and
rasterizing it through PyMuPDF at a fixed DPI -- this produces properly
anti-aliased, OCR-legible glyphs, unlike drawing text directly with
PIL's default bitmap font (verified, during development, to produce
garbled OCR results).
"""

import io

import cv2
import fitz
import numpy as np
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.platypus import Table, TableStyle

from app.pipeline.normalize import ocr
from app.pipeline.normalize.table_detector import Img2TableDetector


def _render_page_to_image(build_canvas, dpi=200) -> Image.Image:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    build_canvas(c)
    c.showPage()
    c.save()
    doc = fitz.open(stream=buf.getvalue(), filetype="pdf")
    pix = doc[0].get_pixmap(dpi=dpi)
    return Image.open(io.BytesIO(pix.tobytes("png")))


def _heading_and_paragraph_image() -> Image.Image:
    def build(c):
        c.setFont("Helvetica-Bold", 22)
        c.drawString(72, 720, "Certificate of Completion")
        text = c.beginText(72, 670)
        text.setFont("Helvetica", 13)
        for i in range(6):
            text.textLine(f"This is body paragraph line {i} of a scanned certificate document.")
        c.drawText(text)

    return _render_page_to_image(build)


def _table_image() -> Image.Image:
    def build(c):
        c.setFont("Helvetica-Bold", 16)
        c.drawString(72, 740, "Grade Sheet")
        data = [["Subject", "Grade"], ["Mathematics", "A"], ["Physics", "B"]]
        table = Table(data, colWidths=[150, 80])
        table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 3, colors.black), ("FONTSIZE", (0, 0), (-1, -1), 12)]))
        table.wrapOn(c, 400, 200)
        table.drawOn(c, 72, 600)

    return _render_page_to_image(build)


def _signature_image() -> Image.Image:
    def build(c):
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

    return _render_page_to_image(build)


def test_preprocess_returns_binary_like_single_channel_array():
    img = _heading_and_paragraph_image()
    result = ocr.preprocess(img)

    assert result.ndim == 2
    assert result.dtype == np.uint8
    assert result.shape == (img.height, img.width)


def test_deskew_straightens_a_known_rotation():
    img = _heading_and_paragraph_image().convert("L")
    rotated = img.rotate(5, expand=True, fillcolor=255)

    corrected = ocr._deskew(np.array(rotated))

    ink_mask = corrected < 200
    coords = np.column_stack(np.where(ink_mask))
    angle = float(cv2.minAreaRect(coords.astype(np.float32))[-1])
    if angle > 45:
        angle -= 90
    assert abs(angle) < 1.0


def test_detect_script_identifies_latin():
    preprocessed = ocr.preprocess(_heading_and_paragraph_image())

    assert ocr.detect_script(preprocessed) == "latin"


def test_detect_precise_language_identifies_english():
    lang = ocr.detect_precise_language(
        "This is a clear English sentence used purely for language detection testing.",
        shortlist="eng+fra+deu",
    )

    assert lang == "eng"


def test_detect_precise_language_identifies_french():
    lang = ocr.detect_precise_language(
        "Ceci est une phrase claire en francais pour tester la detection de la langue.",
        shortlist="eng+fra+deu",
    )

    assert lang == "fra"


def test_detect_precise_language_falls_back_on_empty_text():
    lang = ocr.detect_precise_language("", shortlist="eng+fra+deu")

    assert lang == "eng"


def test_ocr_page_groups_heading_and_paragraph_blocks():
    result = ocr.ocr_page(_heading_and_paragraph_image(), table_detector=Img2TableDetector())

    assert result.language == "eng"
    assert result.script == "latin"
    assert len(result.blocks) >= 2

    heading = max(result.blocks, key=lambda b: b.avg_word_height)
    assert "Certificate" in heading.text
    body_blocks = [b for b in result.blocks if b is not heading]
    assert any("body paragraph" in b.text for b in body_blocks)
    assert result.signature is None


def test_ocr_page_extracts_table():
    result = ocr.ocr_page(_table_image(), table_detector=Img2TableDetector())

    assert len(result.tables) == 1
    table = result.tables[0]
    assert len(table.cells) > 0
    cell_texts = {cell.text for cell in table.cells}
    assert "Mathematics" in cell_texts or "Physics" in cell_texts


def test_ocr_page_detects_signature_region():
    result = ocr.ocr_page(_signature_image(), table_detector=Img2TableDetector())

    assert result.signature is not None
    x0, y0, x1, y1 = result.signature.bbox
    assert x1 > x0
    assert y1 > y0


def test_ocr_page_no_signature_when_absent():
    result = ocr.ocr_page(_heading_and_paragraph_image(), table_detector=Img2TableDetector())

    assert result.signature is None


def _bordered_letter_image() -> Image.Image:
    """A letter inside a printed border -- the shape that broke a real
    document. The frame's ink is not a word, so it survives the text mask."""

    def build(c):
        c.setLineWidth(1)
        c.rect(40, 40, 532, 712, stroke=1, fill=0)  # the printed frame

        text = c.beginText(72, 700)
        text.setFont("Helvetica", 12)
        for i in range(10):
            text.textLine(f"Body line {i} of a letter that sits inside a printed border.")
        text.textLine("")
        text.textLine("Quedo en espera de que mi solicitud sea vista favorablemente,")
        text.textLine("ya que seria un orgullo poder contribuir mis habilidades.")
        c.drawText(text)

        c.setFont("Helvetica", 12)
        c.drawString(72, 200, "Cordialmente,")

        path = c.beginPath()  # a compact scribble, low in the page
        path.moveTo(80, 140)
        path.lineTo(120, 175)
        path.lineTo(150, 135)
        path.lineTo(185, 170)
        path.lineTo(140, 130)
        c.setLineWidth(2)
        c.drawPath(path, fill=0, stroke=1)

        c.setFont("Helvetica", 12)
        c.drawString(72, 100, "James Hughes")

    return _render_page_to_image(build)


def test_a_box_too_big_to_be_a_word_is_discarded():
    """Regression, from a real scanned Hindi SOP.

    Tesseract read the page's printed border as a character: a single
    1386x2016px box on a 1700x2200px page, returned as the "word" 'ह्ः'. Left
    in, it dragged its block's bbox across the whole sheet and -- since font
    size comes from word height -- gave that block a 188pt font. The
    translated heading then needed 1125pt on a 792pt page, every word in it
    was wider than the sheet, and the page rendered clipped and overprinted.
    """
    page_w, page_h = 1700, 2200
    border = ocr.OcrWord(text="ह्ः", left=130, top=59, width=1386, height=2016, block_num=1, par_num=1, line_num=1)
    real_word = ocr.OcrWord(text="परिचय", left=789, top=202, width=112, height=42, block_num=1, par_num=1, line_num=1)
    full_width_rule = ocr.OcrWord(text="—", left=0, top=500, width=1690, height=6, block_num=1, par_num=1, line_num=2)

    assert not ocr._is_plausible_word(border, page_w, page_h)
    assert not ocr._is_plausible_word(full_width_rule, page_w, page_h)
    assert ocr._is_plausible_word(real_word, page_w, page_h)


def test_block_font_size_is_the_median_word_height_not_the_mean():
    """A mean lets one freak box set the font for the whole block. These are
    the four real boxes from the Hindi page: mean 524px, median 42px."""
    words = [
        ocr.OcrWord(text="ह्ः", left=130, top=59, width=1386, height=2016, block_num=1, par_num=1, line_num=1),
        ocr.OcrWord(text=".", left=665, top=237, width=7, height=7, block_num=1, par_num=1, line_num=1),
        ocr.OcrWord(text="राज्य", left=690, top=213, width=82, height=30, block_num=1, par_num=1, line_num=1),
        ocr.OcrWord(text="परिचय", left=789, top=202, width=112, height=42, block_num=1, par_num=1, line_num=1),
    ]

    block = ocr._group_words_into_blocks(words)[0]

    assert block.avg_word_height == 36.0  # median of (7, 30, 42, 2016) -- not the 523.8 mean
    assert block.avg_word_height < 100


def test_signature_detection_ignores_a_printed_page_border():
    """Regression, from a real scanned letter.

    The old detector ranked candidates by bounding-box area (w*h), so the
    page's printed frame -- one sprawling contour spanning the whole sheet --
    was crowned "the signature". Phase 2 then cropped that box into the asset
    folder, baking the body text into the signature image, and Phase 6 had to
    push a 100pt-tall block onto a second page, where the translated text was
    drawn straight over it.

    Note the frame ALSO wins on cv2.contourArea and on raw ink-pixel count
    (a long thin line carries a lot of ink), which is why the fix filters on
    plausibility -- a signature does not span the page -- before ranking.
    """
    result = ocr.ocr_page(_bordered_letter_image(), table_detector=Img2TableDetector())

    assert result.signature is not None
    x0, y0, x1, y1 = result.signature.bbox
    width, height = x1 - x0, y1 - y0

    # It must be a mark on the sheet, not the sheet itself.
    page_width = max(b.bbox[2] for b in result.blocks)
    assert width < 0.6 * page_width, f"the 'signature' is {width}px wide -- that is the page"

    # The decisive check: no body text may fall inside the cropped asset, or it
    # gets baked into the signature image.
    body = [b for b in result.blocks if "Body line" in b.text]
    assert body, "fixture sanity: the body text should have been OCR'd"
    for block in body:
        bx0, by0, bx1, by1 = block.bbox
        overlaps = not (bx1 <= x0 or bx0 >= x1 or by1 <= y0 or by0 >= y1)
        assert not overlaps, "the signature crop swallowed a body-text block"
