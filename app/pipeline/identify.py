"""Phase 1 -- Input Identification: native vs. scanned PDF classification.

Classifies each page of a PDF as NATIVE (has a meaningful amount of
real, visible extractable text) or SCANNED (essentially image-only,
with no meaningful VISIBLE text layer), using a text-coverage threshold
-- characters of extractable text per unit page area -- rather than a
binary "any text at all" check. A binary check would misclassify a
native page that happens to embed a scanned image (e.g. a signature
block) the moment any image is present, and would also fail on scans
that carry a tiny stray text layer (e.g. a stamped page number) on an
otherwise fully scanned page.

A page with a high text density is not automatically native, though:
OCR engines commonly stamp an INVISIBLE text layer (PDF text render
mode 3, "neither fill nor stroke") over a scanned image so the page is
searchable/copyable -- that page is still a scan, just an OCR'd one.
Conversely, a genuinely native page can legitimately have a full-page
background image (e.g. a certificate's decorative border) behind real,
visible body text -- that page is still native. So render mode, not
image coverage, is what actually distinguishes the two: real content
is drawn with a visible fill/stroke, OCR text layers are drawn
invisibly. Classification therefore checks, among the characters that
make up a page's text density, whether the majority are visible or
invisible.

Classification happens PER PAGE, not once for the whole document,
because a real document can be hybrid -- e.g. mostly native pages plus
one attached scanned page -- and Phase 2 (normalization) needs to know
which extractor to run on each individual page.

Standalone images and DOCX files never need PDF classification: they
are already fully classified by upload validation
(app/services/upload_validation.py) and always route directly to the
image/DOCX normalizers.
"""

from dataclasses import dataclass
from enum import Enum

import fitz  # PyMuPDF

# Chars of extractable text per square point of page area, below which
# a page is classified as SCANNED. Calibrated against measured
# densities on generated pages: a full body-text page is ~0.004-0.006,
# a sparse title/cover page (large centered heading, mostly whitespace)
# is ~5e-5, a genuinely scanned page is 0, and a scanned page carrying
# only a stray stamped page number is ~4e-6. 1e-5 sits between the
# sparse-native and stray-stamp cases so both are classified correctly.
TEXT_COVERAGE_THRESHOLD = 1e-5

# Bits within PyMuPDF's per-span "char_flags" that mark a character as
# actually painted on the page (filled and/or stroked), mirroring the
# PDF content stream's `Tr` (text render mode) operator: mode 0 (fill)
# sets FILLED, mode 1 (stroke) sets STROKED, mode 3 (invisible -- the
# standard OCR text-layer mode) sets neither. A char with neither bit
# set was never actually drawn, regardless of how much of it there is.
_CHAR_FLAG_FILLED = 16
_CHAR_FLAG_STROKED = 32
_CHAR_FLAG_VISIBLE_MASK = _CHAR_FLAG_FILLED | _CHAR_FLAG_STROKED


class PageClassification(str, Enum):
    NATIVE = "native"
    SCANNED = "scanned"


@dataclass
class PdfClassification:
    pages: list[PageClassification]
    source_type: str  # "native_pdf" | "scanned_pdf" -- document-level summary

    @property
    def is_hybrid(self) -> bool:
        return len(set(self.pages)) > 1


def _visible_and_invisible_char_counts(page: fitz.Page) -> tuple[int, int]:
    """Counts characters of real page text, split by whether they were
    actually painted (visible) or drawn with render mode 3 (invisible,
    e.g. an OCR text layer)."""
    visible = 0
    invisible = 0
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:  # text blocks only, skip images
            continue
        for line in block["lines"]:
            for span in line["spans"]:
                length = len(span["text"])
                if length == 0:
                    continue
                if span.get("char_flags", 0) & _CHAR_FLAG_VISIBLE_MASK:
                    visible += length
                else:
                    invisible += length
    return visible, invisible


def classify_pdf_page(page: fitz.Page) -> PageClassification:
    """Classify a single already-open PyMuPDF page as native or scanned."""
    area = page.rect.width * page.rect.height
    if area <= 0:
        return PageClassification.SCANNED

    visible_chars, invisible_chars = _visible_and_invisible_char_counts(page)
    density = (visible_chars + invisible_chars) / area
    if density < TEXT_COVERAGE_THRESHOLD:
        return PageClassification.SCANNED

    # High text density alone isn't enough: an OCR'd scan has a high
    # density of INVISIBLE text stamped over the image. Only a page
    # whose text is predominantly visible is genuinely native -- a
    # full-page background image behind it doesn't change that.
    if invisible_chars > visible_chars:
        return PageClassification.SCANNED
    return PageClassification.NATIVE


def classify_pdf(file_path: str) -> PdfClassification:
    """Classify every page of a PDF as native or scanned.

    The document-level `source_type` is "native_pdf" if at least one
    page is native, else "scanned_pdf". This is a summary label only --
    Phase 2 must consult `.pages` to route each individual page through
    the matching extractor for hybrid documents.
    """
    with fitz.open(file_path) as doc:
        pages = [classify_pdf_page(page) for page in doc]

    if not pages:
        raise ValueError(f"PDF has no pages: {file_path}")

    source_type = "native_pdf" if PageClassification.NATIVE in pages else "scanned_pdf"
    return PdfClassification(pages=pages, source_type=source_type)


def identify(file_path: str, category: str) -> str:
    """Resolve an upload-validation category into a concrete source_type.

    `category` is the result of app.services.upload_validation.validate_upload
    ("pdf" | "image" | "docx"). Returns one of "native_pdf", "scanned_pdf",
    "image", "docx".
    """
    if category == "pdf":
        return classify_pdf(file_path).source_type
    if category in ("image", "docx"):
        return category
    raise ValueError(f"unrecognized upload-validation category: {category!r}")
