"""Validation for the edit-in-place path (the V2 shape of Phase 8).

V1's `app/pipeline/validate.py` is an oracle for a BLANK-CANVAS render: it
expects tables to be redrawn as detectable grids, furniture to be re-emitted
per page, images to be re-embedded as extracted assets, and the page count to
match the UDM exactly. NONE of those hold for edit-in-place -- the table grid
is the untouched original vector art, no asset is ever extracted, and
continuation pages legitimately push the page count past the UDM's. Run
as-is, it would FAIL good in-place documents. So V1's validator is left for
V1's path, and this is the gate for the in-place path.

It inverts V1's premise in one important way. The scariest failure in V2 is
`apply_redactions` QUIETLY eating a seal or a ruling line, so the first FATAL
check here is `originals_preserved`: every edited source page must still carry
at least as many images and vector drawings as the pristine source did. That is
asserted by comparing the untouched source PDF against the output -- not taken
on the renderer's word. Tofu is also fatal WHEN THE RENDER INTRODUCED IT
(Section 8.2b promotes the tofu check): V2 is Latin-only, so a replacement/PUA
glyph in text we drew is a broken render, not a curiosity -- but PUA glyphs
PRESERVED from the source (icon fonts) stay warnings, because preserving them
untouched is the contract. Everything else (degraded blocks, missing
translations) is surfaced as a warning, the same non-fatal footing V1 gives
its non-`_FATAL_CHECKS`.
"""

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import fitz
from loguru import logger

from app.models.udm import BlockType, UDMDocument

# Same tofu signature V1 uses (validate.py:105): replacement char, private-use
# area, and the C0 controls a mangled ToUnicode extracts as.
_TOFU_PATTERN = re.compile("[" + chr(0xfffd) + chr(0xe000) + "-" + chr(0xf8ff) + chr(0x00) + "-" + chr(0x08) + chr(0x0e) + "-" + chr(0x1f) + "]")

_TEXT_COVERAGE_MIN = 0.95
_SHORT_BLOCK_WORDS = 4

_FATAL_CHECK = "originals_preserved"


@dataclass(frozen=True)
class InPlaceIssue:
    check: str
    message: str
    fatal: bool
    page_index: int | None = None

    def __str__(self) -> str:
        where = f" [page {self.page_index}]" if self.page_index is not None else ""
        return f"{self.check}{where}: {self.message}"


@dataclass
class InPlaceReport:
    checks_run: list[str] = field(default_factory=list)
    issues: list[InPlaceIssue] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not any(issue.fatal for issue in self.issues)

    def summary(self) -> str:
        fatal = [i for i in self.issues if i.fatal]
        if not fatal:
            return (
                f"in-place validation passed with {len(self.issues)} warning(s)"
                if self.issues
                else "in-place validation passed"
            )
        return f"{len(fatal)} fatal issue(s): {fatal[0]}" + (
            f" ... and {len(fatal) - 1} more" if len(fatal) > 1 else ""
        )


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip().lower()


def _words(text: str) -> list[str]:
    return [w for w in re.split(r"\s+", _normalize(text)) if w]


def _drawings_count(page: fitz.Page) -> int:
    try:
        return len(page.get_drawings())
    except Exception:
        return 0


def _check_originals_preserved(
    document: UDMDocument, src: fitz.Document, out: fitz.Document, report: InPlaceReport
) -> None:
    """Every edited source page must retain its images and vector line-art.

    Uses ">=" not "==": the output legitimately gains drawings (scanned cover
    rects) and never loses artwork. Image xrefs survive PDF_REDACT_IMAGE_NONE,
    so the source xref set should remain a subset; a build that renumbers them
    is tolerated as long as the count did not drop.
    """
    seen: set[int] = set()
    for page in document.pages:
        si = page.source_index if page.source_index is not None else page.index
        if si is None or not (0 <= si < src.page_count) or not (0 <= si < out.page_count):
            continue
        if si in seen:
            continue
        seen.add(si)

        src_page, out_page = src[si], out[si]
        src_xrefs = {img[0] for img in src_page.get_images(full=True)}
        out_xrefs = {img[0] for img in out_page.get_images(full=True)}
        if not src_xrefs.issubset(out_xrefs) and len(out_xrefs) < len(src_xrefs):
            report.issues.append(
                InPlaceIssue(
                    _FATAL_CHECK,
                    f"artwork destroyed: {len(src_xrefs)} image(s) in source, {len(out_xrefs)} in output",
                    fatal=True,
                    page_index=si,
                )
            )

        src_draw, out_draw = _drawings_count(src_page), _drawings_count(out_page)
        if out_draw < src_draw:
            report.issues.append(
                InPlaceIssue(
                    _FATAL_CHECK,
                    f"line-art redacted: {src_draw} drawing(s) in source, {out_draw} in output",
                    fatal=True,
                    page_index=si,
                )
            )


def _check_text_and_tofu(
    document: UDMDocument, src: fitz.Document, out: fitz.Document, report: InPlaceReport
) -> None:
    """Missing-text warnings, plus the tofu check -- FATAL when WE introduced it
    (Section 8.2b).

    Tofu found in the output but absent from the matching source page can only
    have come from text this renderer drew -- V2 is Latin-only and Noto covers
    it, so an introduced replacement/PUA glyph means a genuinely broken render
    and the job must not reach COMPLETED. Tofu that was ALREADY in the source
    (icon fonts -- Wingdings and friends -- legitimately map glyphs into the
    private-use area) is not ours to fail on: preserved-untouched is exactly
    what the in-place contract promises, so it stays a warning. A continuation
    page has no source counterpart -- everything on it is ours -- so any tofu
    there is fatal. Missing-text stays a warning: a block that legitimately
    spilled to a continuation page shows only its head here."""
    for page in document.pages:
        si = page.source_index if page.source_index is not None else page.index
        if si is None or not (0 <= si < out.page_count):
            continue
        rendered = _normalize(out[si].get_text())
        rendered_words = set(rendered.split())
        for block in page.blocks:
            if block.protected or block.type in (BlockType.IMAGE, BlockType.SIGNATURE, BlockType.TABLE):
                continue
            text = block.translated_text or block.text or ""
            words = _words(text)
            if not words:
                continue
            if len(words) <= _SHORT_BLOCK_WORDS:
                if _normalize(text) not in rendered and not block.degraded:
                    report.issues.append(
                        InPlaceIssue(
                            "text_present",
                            f"block text {text.strip()[:40]!r} not found on its page",
                            fatal=False,
                            page_index=si,
                        )
                    )
                continue
            coverage = sum(1 for w in words if w in rendered_words) / len(words)
            if coverage < _TEXT_COVERAGE_MIN and not block.degraded:
                report.issues.append(
                    InPlaceIssue(
                        "text_present",
                        f"only {100 * coverage:.0f}% of block {text.strip()[:40]!r} found on its page",
                        fatal=False,
                        page_index=si,
                    )
                )

    for page in out:
        tofu = set(_TOFU_PATTERN.findall(page.get_text()))
        if not tofu:
            continue
        source_tofu: set[str] = set()
        if page.number < src.page_count:
            source_tofu = set(_TOFU_PATTERN.findall(src[page.number].get_text()))
        introduced = tofu - source_tofu
        if introduced:
            report.issues.append(
                InPlaceIssue(
                    "no_tofu",
                    f"{len(introduced)} replacement/private-use character(s) INTRODUCED by the render "
                    "-- a glyph the font could not draw",
                    fatal=True,
                    page_index=page.number,
                )
            )
        if tofu & source_tofu:
            report.issues.append(
                InPlaceIssue(
                    "no_tofu",
                    f"{len(tofu & source_tofu)} private-use character(s) preserved from the source "
                    "(an icon font, most likely) -- untouched, as the in-place contract promises",
                    fatal=False,
                    page_index=page.number,
                )
            )


def verify_inplace(document: UDMDocument, source_pdf: str, output_pdf: str) -> InPlaceReport:
    """Validate the in-place render at `output_pdf` against its pristine
    `source_pdf`. Returns a report; the caller decides whether to raise."""
    report = InPlaceReport(checks_run=[_FATAL_CHECK, "text_present", "no_tofu"])

    if not Path(output_pdf).is_file():
        report.issues.append(InPlaceIssue(_FATAL_CHECK, f"no PDF produced at {output_pdf}", fatal=True))
        return report

    with fitz.open(source_pdf) as src, fitz.open(output_pdf) as out:
        _check_originals_preserved(document, src, out, report)
        _check_text_and_tofu(document, src, out, report)

    for issue in report.issues:
        log = logger.error if issue.fatal else logger.warning
        log(f"in-place validation: {issue}")
    logger.info(report.summary()) if report.passed else logger.error(report.summary())
    return report
