"""The non-Latin ingest gate (Section 8.1).

V2 reads the six Latin-script languages Amazon Textract supports
(en/es/fr/de/it/pt). Anything predominantly Devanagari, CJK, Arabic, Cyrillic,
Hebrew, Greek or Thai must be REJECTED, honestly and early -- never silently
garbled. (Greek and Cyrillic are rejected too: Textract does not read them even
though the bundled Noto fonts happen to carry their glyphs, so a "successful"
render would be plausible nonsense -- the worst outcome.)

Two arms, because the evidence differs by input:

  * NATIVE text (a real text layer, or the converted DOCX): the script is
    readable directly from the characters. `unsupported_script` decides, and
    `assert_document_supported` gates a normalized UDM. This is free and needs
    no spend -- native non-Latin can even be caught synchronously at upload
    (`detect_unsupported_pdf`), returning an honest 422.

  * SCANNED pages: the script is unknown until after a Textract call. If
    Textract returns almost no text on a page that CLEARLY HAS INK, the page is
    almost certainly an unreadable script, so the scanned gate rejects it. Two
    defences keep this heuristic honest:

      - PHOTOGRAPHS ARE EXEMPT. A full-page photo is also inky-and-textless,
        but its GREY DISTRIBUTION is nothing like a text page's: printed text
        is bimodal (bright paper + very dark ink, few mid-tones) while a photo
        is dominated by mid-tones. A page whose mid-tone fraction is high is
        treated as imagery, not as an unreadable script -- it simply carries
        nothing to translate and is preserved untouched.

      - THE DECISION IS DOCUMENT-LEVEL (`assert_scanned_document_readable`).
        One wordless inky page inside a document that READS FINE elsewhere
        (a photo cover, a dense diagram) never rejects the document; the page
        is preserved as-is. Only a document with NO readable text anywhere and
        at least one text-like unreadable page is rejected. The per-wave early
        check in analyze_pages still caps spend on an all-unreadable document.

`test_docs/hindi_sop.pdf` (a scanned Devanagari document) is the regression: it
must fail CLEANLY here, not produce garbage.
"""

import io
from collections import Counter
from dataclasses import dataclass

from loguru import logger

from app.core.exceptions import UnsupportedLanguageError

# (name, first, last) codepoint ranges for scripts Textract cannot read.
_UNSUPPORTED_RANGES: list[tuple[str, int, int]] = [
    ("Cyrillic", 0x0400, 0x04FF),
    ("Greek", 0x0370, 0x03FF),
    ("Hebrew", 0x0590, 0x05FF),
    ("Arabic", 0x0600, 0x06FF),
    ("Devanagari", 0x0900, 0x097F),
    ("Bengali", 0x0980, 0x09FF),
    ("Gurmukhi", 0x0A00, 0x0A7F),
    ("Gujarati", 0x0A80, 0x0AFF),
    ("Tamil", 0x0B80, 0x0BFF),
    ("Telugu", 0x0C00, 0x0C7F),
    ("Kannada", 0x0C80, 0x0CFF),
    ("Malayalam", 0x0D00, 0x0D7F),
    ("Thai", 0x0E00, 0x0E7F),
    ("Lao", 0x0E80, 0x0EFF),
    ("Tibetan", 0x0F00, 0x0FFF),
    ("Myanmar", 0x1000, 0x109F),
    ("Hangul Jamo", 0x1100, 0x11FF),
    ("CJK", 0x2E80, 0x9FFF),  # radicals, Kangxi, Kana, CJK Unified Ideographs
    ("Hangul", 0xAC00, 0xD7A3),
]

# A document is rejected when more than this fraction of its ALPHABETIC
# characters are in an unsupported script -- so a Latin document that merely
# carries a foreign name (a few percent) passes, while a genuinely non-Latin one
# (nearly all of it) is caught.
_NON_LATIN_RATIO = 0.5

# Scanned-page heuristic: a page with at least this many recognized words is
# readable; below it, this much dark-pixel coverage means "clearly has ink".
_MIN_SCANNED_WORDS = 3
_MIN_INK_FRACTION = 0.05
_INK_LUMINANCE = 128  # a pixel darker than this counts as ink

# Photograph detection: printed text is BIMODAL (paper ~white, ink ~black,
# little in between); continuous-tone imagery lives in the middle. A page whose
# mid-tone share exceeds this is imagery, not an unreadable script.
_MID_TONE_LO = 96
_MID_TONE_HI = 200
_PHOTO_MIDTONE_FRACTION = 0.35


def unsupported_script(text: str) -> str | None:
    """The dominant unsupported script in `text`, or None if it is Latin enough
    to process. Counts only alphabetic characters (digits/punctuation are
    script-neutral)."""
    counts: Counter[str] = Counter()
    latin = 0
    for char in text:
        if not char.isalpha():
            continue
        code = ord(char)
        name = _range_name(code)
        if name is None:
            latin += 1
        else:
            counts[name] += 1

    total = latin + sum(counts.values())
    if total == 0:
        return None
    if sum(counts.values()) / total > _NON_LATIN_RATIO:
        return counts.most_common(1)[0][0]
    return None


def _range_name(code: int) -> str | None:
    for name, low, high in _UNSUPPORTED_RANGES:
        if low <= code <= high:
            return name
    return None


def detect_unsupported_pdf(file_path: str) -> str | None:
    """The dominant unsupported script across a PDF's NATIVE text, or None.

    Used synchronously at upload to reject native non-Latin PDFs with an honest
    422 before any pipeline work. A purely scanned PDF has no text here and
    returns None -- it is gated later, after Textract."""
    import fitz  # local import: the upload path should not pay for PyMuPDF unless it reaches here

    try:
        with fitz.open(file_path) as doc:
            text = "\n".join(page.get_text() for page in doc)
    except Exception as exc:
        logger.debug(f"language gate could not read {file_path} ({exc}); deferring to the pipeline")
        return None
    return unsupported_script(text)


def assert_document_supported(document) -> None:
    """Reject a normalized UDMDocument whose text is predominantly non-Latin.

    Covers native PDFs, converted DOCX, and any hybrid -- one place, after
    normalization. A scanned non-Latin document has almost no text here (Textract
    returned little), so it is caught by `assert_scanned_readable` instead."""
    parts: list[str] = []
    for page in document.pages:
        for block in page.blocks:
            if block.text:
                parts.append(block.text)
            if block.table is not None:
                parts.extend(cell.text for cell in block.table.cells if cell.text)
    script = unsupported_script("\n".join(parts))
    if script is not None:
        raise UnsupportedLanguageError(
            f"document is predominantly {script}; DocFlow processes only Latin-script "
            "languages (English, Spanish, French, German, Italian, Portuguese)"
        )


@dataclass(frozen=True)
class ScannedPageReport:
    """The gate-relevant facts about one analyzed scanned page."""

    page_index: int
    words: int
    ink: float
    photographic: bool

    @property
    def readable(self) -> bool:
        return self.words >= _MIN_SCANNED_WORDS

    @property
    def unreadable_text(self) -> bool:
        """Inky, wordless, and NOT imagery: the signature of an unsupported
        script. Photographs/diagram-heavy imagery are exempt -- they carry
        nothing to translate and are preserved untouched."""
        return not self.readable and self.ink >= _MIN_INK_FRACTION and not self.photographic


def scanned_page_report(ocr_page, raster) -> ScannedPageReport:
    """Measure one scanned page for the document-level readability decision."""
    words = sum(1 for b in ocr_page.blocks if b.block_type == "WORD" and (b.text or "").strip())
    if words >= _MIN_SCANNED_WORDS:
        # Readable -- skip the raster maths entirely.
        return ScannedPageReport(page_index=raster.page_index, words=words, ink=0.0, photographic=False)
    ink, midtones = _gray_stats(raster.image_bytes)
    return ScannedPageReport(
        page_index=raster.page_index,
        words=words,
        ink=ink,
        photographic=midtones >= _PHOTO_MIDTONE_FRACTION,
    )


def assert_scanned_readable(ocr_page, raster) -> None:
    """PER-PAGE strict variant: reject a scanned page that clearly has TEXT-LIKE
    ink but Textract could not read (Section 8.1). Photographs are exempt.

    Prefer the document-level `assert_scanned_document_readable` (which this
    single-page path cannot provide) when normalizing a whole document; this
    remains for one-page-at-a-time callers."""
    report = scanned_page_report(ocr_page, raster)
    if report.unreadable_text:
        raise UnsupportedLanguageError(
            f"scanned page {report.page_index} has {report.ink:.0%} text-like ink coverage but "
            f"Textract recognized only {report.words} word(s) -- almost certainly an unsupported "
            "(non-Latin) script"
        )


def assert_scanned_document_readable(reports: list[ScannedPageReport], has_other_text: bool) -> None:
    """The DOCUMENT-level readability decision over every scanned page's report.

    Reject ONLY a document with no readable text anywhere (`has_other_text`
    covers native/converted pages the reports cannot see) and at least one
    text-like unreadable page. A document that reads fine elsewhere keeps its
    wordless inky pages -- a photo cover or a dense diagram is preserved
    untouched, not grounds for a 422 (the false-positive the per-page gate had).
    """
    unreadable = [r for r in reports if r.unreadable_text]
    if not unreadable:
        return
    if has_other_text or any(r.readable for r in reports):
        for r in unreadable:
            logger.warning(
                f"scanned page {r.page_index}: {r.ink:.0%} ink, {r.words} word(s) recognized -- "
                "unreadable to Textract; preserving the page untouched (document reads fine elsewhere)"
            )
        return
    worst = max(unreadable, key=lambda r: r.ink)
    raise UnsupportedLanguageError(
        f"no readable text anywhere in the document: {len(unreadable)} page(s) have ink Textract "
        f"cannot read (e.g. page {worst.page_index}: {worst.ink:.0%} ink, {worst.words} words) -- "
        "almost certainly an unsupported (non-Latin) script"
    )


def _gray_stats(image_bytes: bytes) -> tuple[float, float]:
    """(ink_fraction, midtone_fraction) of a rasterized page.

    Ink = dark pixels (how much is printed). Mid-tones = the photograph
    signature -- printed text pages are bimodal and have very few."""
    try:
        import numpy as np
        from PIL import Image

        with Image.open(io.BytesIO(image_bytes)) as image:
            gray = np.asarray(image.convert("L"))
        ink = float((gray < _INK_LUMINANCE).mean())
        midtones = float(((gray > _MID_TONE_LO) & (gray < _MID_TONE_HI)).mean())
        return ink, midtones
    except Exception as exc:
        logger.debug(f"ink measurement failed ({exc}); treating page as low-ink")
        return 0.0, 0.0
