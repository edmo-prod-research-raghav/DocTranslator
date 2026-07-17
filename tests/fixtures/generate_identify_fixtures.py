"""Generates the Phase 1 identification edge-case fixtures checked into
this directory: pure_scan.pdf, ocr_scan.pdf, native_with_background.pdf.

Re-run this script (`python tests/fixtures/generate_identify_fixtures.py`)
to regenerate the fixtures from scratch if reportlab/PyMuPDF versions
change how they encode text render mode or images -- the committed PDFs
are the actual test input, this script is just how they were produced.
"""

import io
from pathlib import Path

from PIL import Image
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

FIXTURES_DIR = Path(__file__).parent

_PAGE_WIDTH, _PAGE_HEIGHT = letter


def _full_page_background_image() -> ImageReader:
    """A solid-color image sized to cover the entire page -- stands in
    for a scanned page image (pure_scan/ocr_scan) or a certificate's
    decorative full-bleed background (native_with_background)."""
    img = Image.new("RGB", (850, 1100), (235, 225, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return ImageReader(buf)


def _make_pure_scan() -> bytes:
    """A single full-page image with zero text -- the plainest possible
    scanned page."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.drawImage(_full_page_background_image(), 0, 0, width=_PAGE_WIDTH, height=_PAGE_HEIGHT)
    c.showPage()
    c.save()
    return buf.getvalue()


def _make_ocr_scan() -> bytes:
    """A full-page image plus an INVISIBLE text layer (render mode 3)
    over it -- what a real OCR engine produces to make a scan
    searchable/copyable without changing its visual appearance."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.drawImage(_full_page_background_image(), 0, 0, width=_PAGE_WIDTH, height=_PAGE_HEIGHT)

    text = c.beginText(72, 700)
    text.setTextRenderMode(3)  # invisible: neither fill nor stroke
    text.setFont("Helvetica", 11)
    for i in range(20):
        text.textLine(f"OCR-recognized line {i}: this text is not visibly rendered.")
    c.drawText(text)

    c.showPage()
    c.save()
    return buf.getvalue()


def _make_native_with_background() -> bytes:
    """A full-page background image (e.g. a certificate's decorative
    border) with perfectly normal, VISIBLE body text drawn on top --
    must still be classified NATIVE despite the full-page image."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.drawImage(_full_page_background_image(), 0, 0, width=_PAGE_WIDTH, height=_PAGE_HEIGHT)

    c.setFont("Helvetica-Bold", 20)
    c.drawCentredString(_PAGE_WIDTH / 2, 720, "Certificate of Achievement")

    text = c.beginText(100, 650)
    text.setFont("Helvetica", 12)
    for i in range(15):
        text.textLine(f"This certifies visible body text line {i} on a decorated page.")
    c.drawText(text)

    c.showPage()
    c.save()
    return buf.getvalue()


def main() -> None:
    fixtures = {
        "pure_scan.pdf": _make_pure_scan(),
        "ocr_scan.pdf": _make_ocr_scan(),
        "native_with_background.pdf": _make_native_with_background(),
    }
    for name, pdf_bytes in fixtures.items():
        path = FIXTURES_DIR / name
        path.write_bytes(pdf_bytes)
        print(f"wrote {path} ({len(pdf_bytes)} bytes)")


if __name__ == "__main__":
    main()
