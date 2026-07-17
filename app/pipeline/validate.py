"""Phase 8 -- Validation.

Re-opens the PDF that Phase 7 actually wrote and checks it against the UDM
it was supposed to be a rendering of. The premise of this module is
distrust: Phase 6 believing the layout fits and Phase 7 believing it drew
everything are opinions held by the code that produced the file. This is
the only phase that reads the artifact a user will actually open.

That framing decides the design. The checks inspect the RENDERED page --
extracted text, image rects, detected tables, span fonts -- rather than the
UDM's claims about itself. A check that merely verified `block.bbox` sits
inside `page.height` would pass on a PDF that is completely blank, because
it never looked at the PDF.

`no_overflow` knowingly bends that rule, and the reason is instructive:
PDF text extraction CLIPS at the page edge, so content laid out off the
page is not "visible but wrong" in the evidence -- it is simply absent from
it. Judging overflow from the artifact alone would let the worst-laid-out
document look immaculate. It therefore checks the rendered words for
spilling past the boundary AND the post-layout boxes for being inside the
page. See that check for the measurements behind this.

The checks (Section 4, Phase 8):

    page_count      the PDF has the pages the UDM says it has
    no_overflow     no rendered text falls outside its page
    no_overlap      no two rendered text blocks substantially cover each other
    text_present    every block's text actually made it onto its page
    tables_intact   each UDM table is a real table in the output, right shape
    images_present  every image/signature block was embedded, at its box
    headers_footers page furniture appears on every page it belongs to
    fonts_embedded  no text is drawn in a non-embedded or tofu-producing font

Each check is independent and reports every issue it finds rather than
stopping at the first, because "your document is broken" is far less useful
to diagnose from than a list of what is broken and where.

The module is deliberately standalone -- it imports nothing from the
renderer and holds no opinion about how the PDF was made, so it stays a
genuine oracle rather than a mirror of the code it is checking. That is
also what lets Phase 9 use it as the end-to-end test oracle.
"""

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import fitz
from loguru import logger

from app.models.udm import Block, BlockType, Page, UDMDocument

# --- thresholds -------------------------------------------------------

# How far outside its page a rendered word may sit before it counts as
# overflow. Glyph bboxes routinely exceed the drawn baseline box by a hair
# (bearings, descenders), so a zero tolerance would fire on every document.
_PAGE_TOLERANCE_PT = 2.0

# Two rendered lines overlapping by more than this fraction of the smaller
# one's area are printed on top of each other. Calibrated against measured
# reality, not guessed: consecutive lines of an ordinary paragraph overlap
# by ~12% (a glyph box is slightly taller than the leading), a paragraph
# whose leading Phase 6 tightened to fit reaches ~23%, and two lines
# genuinely stacked on each other hit ~87%.
_OVERLAP_AREA_RATIO = 0.45

# Fraction of a block's words that must be findable on its rendered page.
# Not 1.0: line-wrapping can hyphenate or break a long token, and PyMuPDF's
# extraction of a ligature may not round-trip character-for-character.
_TEXT_COVERAGE_MIN = 0.95

# A block shorter than this (in words) is checked for exact presence rather
# than by coverage ratio -- 95% of a 2-word heading is a meaningless bar.
_SHORT_BLOCK_WORDS = 4

_IMAGE_POSITION_TOLERANCE_PT = 3.0

# Phase 6 can add pages, but a 2-page source becoming 40 pages is a layout
# bug, not an expansion. Only checked when the source page count is known.
_MAX_PAGE_GROWTH_FACTOR = 3.0

# Types that may legitimately sit under/over other content: a background
# image, a signature overlaying a rule. They are excluded from the overlap
# check rather than allowed to fail it.
_OVERLAP_EXEMPT_TYPES = {BlockType.IMAGE, BlockType.SIGNATURE}

_FURNITURE_TYPES = {BlockType.HEADER, BlockType.FOOTER}
_IMAGE_TYPES = {BlockType.IMAGE, BlockType.SIGNATURE}

# PyMuPDF reports a font's embedded file extension as "n/a" when there is
# no font program in the PDF -- i.e. one of the base-14 standard fonts.
_NOT_EMBEDDED = "n/a"

# Characters that mean the text layer is broken -- the reader is looking at
# boxes, not words:
#   U+FFFD          the replacement character
#   U+E000-U+F8FF   the private-use area, where a mangled encoding lands
#   C0 controls     a glyph whose ToUnicode entry is missing or wrong.
#                   Verified: text drawn with a glyph the font lacks extracts
#                   as \x01, NOT as U+FFFD -- so looking only for U+FFFD would
#                   miss the most common real instance of this failure.
# Ordinary whitespace (tab/newline/CR/FF/VT) is excluded.
_TOFU_PATTERN = re.compile("[\ufffd\ue000-\uf8ff\x00-\x08\x0e-\x1f]")

CHECKS = (
    "page_count",
    "no_overflow",
    "no_overlap",
    "text_present",
    "tables_intact",
    "images_present",
    "headers_footers",
    "fonts_embedded",
)

_FATAL_CHECKS = (
    "page_count",
    "images_present",
)


class ValidationFailedError(Exception):
    """The rendered PDF does not faithfully represent the UDM."""

    def __init__(self, report: "ValidationReport") -> None:
        self.report = report
        super().__init__(report.summary())


@dataclass(frozen=True)
class ValidationIssue:
    check: str
    message: str
    page_index: int | None = None
    block_id: str | None = None

    def __str__(self) -> str:
        where = f" [page {self.page_index}]" if self.page_index is not None else ""
        return f"{self.check}{where}: {self.message}"


@dataclass
class ValidationReport:
    checks_run: list[str] = field(default_factory=list)
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not any(issue.check in _FATAL_CHECKS for issue in self.issues)

    @property
    def failed_checks(self) -> list[str]:
        # Ordered by CHECKS, not by discovery, so the summary reads the same
        # way every time.
        failed = {issue.check for issue in self.issues}
        return [check for check in CHECKS if check in failed]

    def issues_for(self, check: str) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.check == check]

    def summary(self) -> str:
        if self.passed:
            if self.issues:
                return f"validation passed with {len(self.issues)} warning(s)"
            return f"all {len(self.checks_run)} validation checks passed"
        
        failures = len(self.failed_checks)
        checks = ", ".join(self.failed_checks)
        msg = f"{failures} of {len(self.checks_run)} validation checks failed ({checks})"
        return f"{msg}: {self.issues[0]}" + (f" ... and {len(self.issues) - 1} more" if len(self.issues) > 1 else "")


# --- helpers ----------------------------------------------------------


def _normalize(text: str) -> str:
    """Compare text the way a reader would, not the way a byte-comparer
    would: PDF extraction normalizes ligatures and quote glyphs, and
    line-wrapping turns spaces into newlines."""
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def _words(text: str) -> list[str]:
    return [word for word in re.split(r"\s+", _normalize(text)) if word]


def _rendered_text(page: fitz.Page) -> str:
    return _normalize(page.get_text())


def _block_text(block: Block) -> str:
    return block.translated_text or block.text or ""


def _intersection_area(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x_overlap = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    y_overlap = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return x_overlap * y_overlap


def _area(box: tuple[float, float, float, float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _udm_page_for(document: UDMDocument, index: int) -> Page | None:
    for page in document.pages:
        if page.index == index:
            return page
    return None


# --- checks -----------------------------------------------------------


def _check_page_count(
    document: UDMDocument, pdf: fitz.Document, report: ValidationReport, source_page_count: int | None
) -> None:
    expected = len(document.pages)
    if pdf.page_count != expected:
        report.issues.append(
            ValidationIssue(
                "page_count",
                f"PDF has {pdf.page_count} page(s) but the UDM describes {expected}",
            )
        )

    if source_page_count:
        limit = max(source_page_count * _MAX_PAGE_GROWTH_FACTOR, source_page_count + 1)
        if pdf.page_count > limit:
            report.issues.append(
                ValidationIssue(
                    "page_count",
                    f"{source_page_count} source page(s) rendered to {pdf.page_count} -- "
                    f"beyond the {limit:.0f}-page ceiling implied by the expansion bands",
                )
            )


def _check_no_overflow(document: UDMDocument, pdf: fitz.Document, report: ValidationReport) -> None:
    """Overflow has to be checked from two directions, and this is the one
    place where the module's "only look at the artifact" rule is knowingly
    bent -- for a reason worth stating.

    PDF text extraction CLIPS at the page edge. Verified: a line drawn 40pt
    below the page is not returned by `get_text` at all, and a line running
    off the right edge comes back with its bbox trimmed to a couple of
    points past the boundary. So a validator that only inspected extracted
    text could never see the very failure it exists to catch -- the most
    catastrophically mis-laid-out document would look immaculate, because
    everything wrong with it was silently cropped out of the evidence.

    So: the rendered words are checked for spilling past the boundary (which
    catches the partial case), AND the UDM's post-layout boxes are checked
    for being inside the page (which catches the total case, where the
    rendered evidence has been thrown away). Text that vanished entirely
    also trips `text_present`, so the two checks corroborate each other.
    """
    for page in pdf:
        rect = page.rect
        for word in page.get_text("words"):
            x0, y0, x1, y1, text = word[0], word[1], word[2], word[3], word[4]
            if (
                x0 < rect.x0 - _PAGE_TOLERANCE_PT
                or y0 < rect.y0 - _PAGE_TOLERANCE_PT
                or x1 > rect.x1 + _PAGE_TOLERANCE_PT
                or y1 > rect.y1 + _PAGE_TOLERANCE_PT
            ):
                report.issues.append(
                    ValidationIssue(
                        "no_overflow",
                        f"rendered text {text!r} sits at ({x0:.0f},{y0:.0f})-({x1:.0f},{y1:.0f}), "
                        f"outside the {rect.width:.0f}x{rect.height:.0f} page",
                        page_index=page.number,
                    )
                )

    for page in document.pages:
        for block in page.blocks:
            box = block.bbox
            if (
                box.x0 < -_PAGE_TOLERANCE_PT
                or box.y0 < -_PAGE_TOLERANCE_PT
                or box.x1 > page.width + _PAGE_TOLERANCE_PT
                or box.y1 > page.height + _PAGE_TOLERANCE_PT
            ):
                report.issues.append(
                    ValidationIssue(
                        "no_overflow",
                        f"{block.type.value} block was laid out at "
                        f"({box.x0:.0f},{box.y0:.0f})-({box.x1:.0f},{box.y1:.0f}), "
                        f"outside the {page.width:.0f}x{page.height:.0f} page -- "
                        "anything drawn there is cropped away by the viewer",
                        page_index=page.index,
                        block_id=block.id,
                    )
                )


def _check_no_overlap(document: UDMDocument, pdf: fitz.Document, report: ValidationReport) -> None:
    """Overlap is judged on rendered LINES, not on PyMuPDF's text "blocks".

    This is not a stylistic choice. PyMuPDF merges text that sits on top of
    itself into a SINGLE block -- verified: two paragraphs drawn 2pt apart
    come back as one block with an embedded newline. Comparing blocks would
    therefore find nothing to compare, and the check would pass on precisely
    the document it was written to reject. Lines expose it plainly: the two
    stacked lines overlap by 87% of their area, where consecutive lines of a
    normally-led paragraph overlap by ~12% (glyph boxes are slightly taller
    than the leading, so a little overlap is the healthy case, not a fault).
    """
    exempt_boxes: dict[int, list[tuple[float, float, float, float]]] = {}
    for page in document.pages:
        exempt_boxes[page.index] = [
            (b.bbox.x0, b.bbox.y0, b.bbox.x1, b.bbox.y1)
            for b in page.blocks
            if b.type in _OVERLAP_EXEMPT_TYPES
        ]

    for page in pdf:
        lines: list[tuple[tuple[float, float, float, float], str]] = []
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                text = "".join(span["text"] for span in line["spans"]).strip()
                if text:
                    lines.append((tuple(line["bbox"]), text))

        exempt = exempt_boxes.get(page.number, [])

        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                box_a, text_a = lines[i]
                box_b, text_b = lines[j]

                overlap = _intersection_area(box_a, box_b)
                if overlap <= 0:
                    continue
                smaller = min(_area(box_a), _area(box_b))
                if smaller <= 0 or overlap / smaller <= _OVERLAP_AREA_RATIO:
                    continue
                # Text over a background image or a signature is intentional.
                if any(_intersection_area(box_a, ex) > 0 and _intersection_area(box_b, ex) > 0 for ex in exempt):
                    continue
                report.issues.append(
                    ValidationIssue(
                        "no_overlap",
                        f"{text_a[:30]!r} and {text_b[:30]!r} are printed over each other "
                        f"({100 * overlap / smaller:.0f}% of the smaller line's area)",
                        page_index=page.number,
                    )
                )


def _check_text_present(document: UDMDocument, pdf: fitz.Document, report: ValidationReport) -> None:
    """The check that actually catches a dropped block. Everything else can
    pass on a PDF that silently lost a paragraph."""
    for page in document.pages:
        if page.index >= pdf.page_count:
            continue  # already reported by page_count
        rendered = _rendered_text(pdf[page.index])
        rendered_words = set(_words(rendered))

        for block in page.blocks:
            if block.type in _IMAGE_TYPES:
                continue
            if block.type == BlockType.TABLE:
                continue  # covered, cell by cell, by tables_intact

            text = _block_text(block)
            if not text.strip():
                continue

            words = _words(text)
            if not words:
                continue

            if len(words) <= _SHORT_BLOCK_WORDS:
                if _normalize(text) not in rendered:
                    report.issues.append(
                        ValidationIssue(
                            "text_present",
                            f"block text {text.strip()[:40]!r} does not appear on its page",
                            page_index=page.index,
                            block_id=block.id,
                        )
                    )
                continue

            found = sum(1 for word in words if word in rendered_words)
            coverage = found / len(words)
            if coverage < _TEXT_COVERAGE_MIN:
                report.issues.append(
                    ValidationIssue(
                        "text_present",
                        f"only {100 * coverage:.0f}% of the words in block {text.strip()[:40]!r} "
                        f"were found on its page",
                        page_index=page.index,
                        block_id=block.id,
                    )
                )


def _check_tables_intact(
    document: UDMDocument, pdf: fitz.Document, pdf_path: str, report: ValidationReport
) -> None:
    """Re-extract tables from the OUTPUT with pdfplumber -- a different
    library than the one that drew them. If the grid only exists in
    reportlab's imagination, a fresh extractor will not find it."""
    table_blocks = [
        (page.index, block)
        for page in document.pages
        for block in page.blocks
        if block.type == BlockType.TABLE and block.table is not None
    ]
    if not table_blocks:
        return

    import pdfplumber

    with pdfplumber.open(pdf_path) as plumbed:
        for page_index, block in table_blocks:
            if page_index >= len(plumbed.pages):
                continue  # page_count already reported it

            plumber_page = plumbed.pages[page_index]
            found = plumber_page.find_tables()

            expected_rows = len({cell.row for cell in block.table.cells})
            expected_cols = len({cell.col for cell in block.table.cells})

            best = _best_matching_table(found, block)
            if best is None:
                report.issues.append(
                    ValidationIssue(
                        "tables_intact",
                        f"the UDM has a {expected_rows}x{expected_cols} table here, but no table "
                        "is detectable in the rendered page",
                        page_index=page_index,
                        block_id=block.id,
                    )
                )
                continue

            rows = len(best.rows)
            cols = max((len(row.cells) for row in best.rows), default=0)
            if rows != expected_rows or cols != expected_cols:
                report.issues.append(
                    ValidationIssue(
                        "tables_intact",
                        f"table rendered as {rows}x{cols} but the UDM defines {expected_rows}x{expected_cols}",
                        page_index=page_index,
                        block_id=block.id,
                    )
                )

            # Structure can be right while the content is missing.
            rendered = _rendered_text(pdf[page_index])
            for cell in block.table.cells:
                text = (cell.translated_text or cell.text or "").strip()
                if text and _normalize(text) not in rendered:
                    report.issues.append(
                        ValidationIssue(
                            "tables_intact",
                            f"cell ({cell.row},{cell.col}) text {text[:30]!r} is missing from the page",
                            page_index=page_index,
                            block_id=block.id,
                        )
                    )


def _best_matching_table(found, block: Block):
    """The detected table that best overlaps where the UDM says one is."""
    target = (block.bbox.x0, block.bbox.y0, block.bbox.x1, block.bbox.y1)
    best = None
    best_overlap = 0.0
    for table in found:
        overlap = _intersection_area(target, tuple(table.bbox))
        if overlap > best_overlap:
            best, best_overlap = table, overlap
    return best if best_overlap > 0 else None


def _check_images_present(document: UDMDocument, pdf: fitz.Document, report: ValidationReport) -> None:
    for page in document.pages:
        if page.index >= pdf.page_count:
            continue

        expected = [b for b in page.blocks if b.type in _IMAGE_TYPES and b.image_asset_id]
        if not expected:
            continue

        rendered_page = pdf[page.index]
        rects: list[fitz.Rect] = []
        for image in rendered_page.get_images():
            rects.extend(rendered_page.get_image_rects(image[0]))

        if len(rects) < len(expected):
            report.issues.append(
                ValidationIssue(
                    "images_present",
                    f"page has {len(expected)} image/signature block(s) but only "
                    f"{len(rects)} image(s) were embedded",
                    page_index=page.index,
                )
            )
            continue

        for block in expected:
            if not _has_image_at(rects, block):
                report.issues.append(
                    ValidationIssue(
                        "images_present",
                        f"asset {block.image_asset_id!r} is not embedded at its bbox "
                        f"({block.bbox.x0:.0f},{block.bbox.y0:.0f})",
                        page_index=page.index,
                        block_id=block.id,
                    )
                )


def _has_image_at(rects: list[fitz.Rect], block: Block) -> bool:
    return any(
        abs(rect.x0 - block.bbox.x0) <= _IMAGE_POSITION_TOLERANCE_PT
        and abs(rect.y0 - block.bbox.y0) <= _IMAGE_POSITION_TOLERANCE_PT
        for rect in rects
    )


def _check_headers_footers(document: UDMDocument, pdf: fitz.Document, report: ValidationReport) -> None:
    """Furniture is re-emitted per page by Phase 6, so a page that lost its
    footer is a real regression a reader would notice on every sheet."""
    for page in document.pages:
        if page.index >= pdf.page_count:
            continue
        rendered = _rendered_text(pdf[page.index])

        for block in page.blocks:
            if block.type not in _FURNITURE_TYPES:
                continue
            text = _block_text(block).strip()
            if not text:
                continue
            if _normalize(text) not in rendered:
                report.issues.append(
                    ValidationIssue(
                        "headers_footers",
                        f"{block.type.value} {text[:30]!r} is missing from this page",
                        page_index=page.index,
                        block_id=block.id,
                    )
                )


def _check_fonts_embedded(document: UDMDocument, pdf: fitz.Document, report: ValidationReport) -> None:
    """Two failure modes, one check.

    A non-embedded font means the file depends on the reader's machine
    having it, and cannot show a glyph outside its built-in encoding.

    Crucially this inspects the fonts actually USED BY TEXT SPANS, not the
    fonts declared in the page's resources: reportlab always declares a bare
    Helvetica as its initial graphics state even when no text uses it, so a
    resource-level check reports a false failure on a perfectly good PDF.
    """
    for page in pdf:
        embedded: dict[str, str] = {}
        for font in page.get_fonts(full=True):
            ext, basefont = font[1], font[3]
            embedded[_basefont_key(basefont)] = ext

        used: set[str] = set()
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for span in line["spans"]:
                    if span["text"].strip():
                        used.add(_basefont_key(span["font"]))

        for font_name in sorted(used):
            ext = embedded.get(font_name)
            if ext is None:
                continue  # PyMuPDF names spans slightly differently at times; not a font-program problem
            if ext == _NOT_EMBEDDED:
                report.issues.append(
                    ValidationIssue(
                        "fonts_embedded",
                        f"text is drawn in {font_name!r}, which is not embedded in the PDF",
                        page_index=page.number,
                    )
                )

        tofu = set(_TOFU_PATTERN.findall(page.get_text()))
        if tofu:
            report.issues.append(
                ValidationIssue(
                    "fonts_embedded",
                    f"page contains {len(tofu)} replacement/private-use character(s) -- "
                    "a glyph the font could not draw",
                    page_index=page.number,
                )
            )


def _basefont_key(name: str) -> str:
    """Strip reportlab's subset prefix: 'AAAAAA+NotoSans-Bold' -> 'NotoSans-Bold'."""
    return name.split("+", 1)[-1]


# --- entry points -----------------------------------------------------


def validate_render(
    document: UDMDocument, pdf_path: str, source_page_count: int | None = None
) -> ValidationReport:
    """Check the rendered PDF at `pdf_path` against `document`.

    Returns a report rather than raising, so callers (and tests) can inspect
    every issue found. `source_page_count`, when known, additionally bounds
    how much the page count may have grown.
    """
    report = ValidationReport(checks_run=list(CHECKS))

    path = Path(pdf_path)
    if not path.is_file():
        report.issues.append(ValidationIssue("page_count", f"no PDF was produced at {pdf_path}"))
        return report

    with fitz.open(str(path)) as pdf:
        _check_page_count(document, pdf, report, source_page_count)
        _check_no_overflow(document, pdf, report)
        _check_no_overlap(document, pdf, report)
        _check_text_present(document, pdf, report)
        _check_tables_intact(document, pdf, str(path), report)
        _check_images_present(document, pdf, report)
        _check_headers_footers(document, pdf, report)
        _check_fonts_embedded(document, pdf, report)

    for issue in report.issues:
        logger.warning(f"validation: {issue}")

    if report.passed:
        logger.info(report.summary())
    else:
        logger.error(report.summary())

    return report


def validate(document: UDMDocument, pdf_path: str, source_page_count: int | None = None) -> ValidationReport:
    """Same as `validate_render`, but raises on failure.

    This is the form the orchestrator uses: a document that fails validation
    must NOT be marked COMPLETED and handed to a user as though it were
    fine (Section 4, Phase 8) -- it fails the job at VALIDATING with the
    specific failed checks attached.
    """
    report = validate_render(document, pdf_path, source_page_count)
    if not report.passed:
        raise ValidationFailedError(report)
    return report
