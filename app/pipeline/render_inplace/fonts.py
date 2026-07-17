"""The font authority for the in-place renderer -- ported to PyMuPDF.

Section 5.7 of the V2 plan is emphatic: the module that MEASURES a fit and the
module that DRAWS the text must use the SAME shaper and the SAME metrics, or
Phase 6 certifies a fit in one font's widths and Phase 7 overflows the box in
another's. V1 enforced that with a single ReportLab-based `font_manager`. The
in-place renderer draws with `Page.insert_htmlbox`, which shapes with MuPDF's
own HarfBuzz-backed engine -- so its measuring authority must be MuPDF too.

This module is therefore a fitz-native sibling of `app/services/font_manager`,
NOT an edit of it: V1 still measures and draws with ReportLab and must keep
working untouched. Here we hand out two things, both derived from the same
eight bundled Noto faces:

  * a (fitz.Archive, CSS) pair -- the `@font-face` rules `insert_htmlbox`
    needs to SUBSET-EMBED the faces into the output PDF (so validate.py's
    fonts_embedded check keeps passing), and
  * a `fitz.Font` per style -- for MEASURING, used by the placement engine to
    decide whether a block fits before it commits a draw.

Noto Sans/Serif cover Latin, Greek and Cyrillic. V2 is Latin-only by decision
(section 1), so a missing glyph means a genuinely out-of-scope document, and
`unsupported_chars` reports it rather than letting a .notdef box ship silently.
"""

from functools import lru_cache
from pathlib import Path

import fitz

from app.models.udm import Typography

# render_inplace/ -> pipeline/ -> app/ -> repo root
FONT_DIR = Path(__file__).resolve().parents[3] / "assets" / "fonts"

# CSS family names the HTML fragments reference. Each maps to FOUR faces via
# @font-face weight/style rules, so `<b>`/`<i>` inside a fragment resolve to
# the real bold/italic TTF rather than a synthesized (faux) slant.
SANS_FAMILY = "dfsans"
SERIF_FAMILY = "dfserif"

# (is_serif, is_bold, is_italic) -> filename
_FILES: dict[tuple[bool, bool, bool], str] = {
    (False, False, False): "NotoSans-Regular.ttf",
    (False, True, False): "NotoSans-Bold.ttf",
    (False, False, True): "NotoSans-Italic.ttf",
    (False, True, True): "NotoSans-BoldItalic.ttf",
    (True, False, False): "NotoSerif-Regular.ttf",
    (True, True, False): "NotoSerif-Bold.ttf",
    (True, False, True): "NotoSerif-Italic.ttf",
    (True, True, True): "NotoSerif-BoldItalic.ttf",
}

# The source font's family NAME is all Phase 2 records -- there is no file to
# introspect -- so serif-vs-sans is inferred from it, exactly as V1 does.
_SERIF_HINTS = (
    "times", "serif", "georgia", "garamond", "book", "minion",
    "cambria", "roman", "palatino", "baskerville", "song", "ming",
)


def _style_key(typography: Typography | None) -> tuple[bool, bool, bool]:
    if typography is None:
        return (False, False, False)
    family = (typography.font_family or "").lower()
    is_serif = any(hint in family for hint in _SERIF_HINTS)
    return (is_serif, bool(typography.is_bold), bool(typography.is_italic))


def css_family(typography: Typography | None) -> str:
    """The `@font-face` family the HTML fragment for this block should use."""
    is_serif = _style_key(typography)[0]
    return SERIF_FAMILY if is_serif else SANS_FAMILY


@lru_cache(maxsize=1)
def archive_and_css() -> tuple[fitz.Archive, str]:
    """The (Archive, CSS) pair passed to every `insert_htmlbox` call.

    The Archive carries the raw TTF bytes; the CSS declares one `@font-face`
    rule per (family, weight, style). MuPDF resolves `font-family: dfsans`
    plus `font-weight`/`font-style` against these and subset-embeds only the
    glyphs actually drawn. Built once per process -- the bytes never change.
    """
    archive = fitz.Archive()
    rules: list[str] = []
    for (is_serif, is_bold, is_italic), filename in _FILES.items():
        path = FONT_DIR / filename
        if not path.is_file():
            continue
        archive.add(path.read_bytes(), filename)
        family = SERIF_FAMILY if is_serif else SANS_FAMILY
        rules.append(
            f"@font-face{{font-family:{family};src:url({filename});"
            f"font-weight:{'bold' if is_bold else 'normal'};"
            f"font-style:{'italic' if is_italic else 'normal'};}}"
        )
    return archive, "\n".join(rules)


def fonts_available() -> bool:
    """True when the bundled TTFs are present, i.e. the output will embed real
    font programs. False means a checkout that skipped the font-asset step; the
    renderer still runs (MuPDF falls back to a base font) but nothing embeds."""
    return all((FONT_DIR / f).is_file() for f in _FILES.values())


@lru_cache(maxsize=16)
def _font_for_key(key: tuple[bool, bool, bool]) -> fitz.Font:
    path = FONT_DIR / _FILES[key]
    if path.is_file():
        return fitz.Font(fontfile=str(path))
    # Degraded: measure with a base font. Latin widths are close enough that a
    # missing-asset checkout still lays out, it just cannot embed.
    return fitz.Font("helv")


def font_for(typography: Typography | None) -> fitz.Font:
    """The `fitz.Font` a block is MEASURED with -- the same face
    `insert_htmlbox` will draw it with (identical widths by construction)."""
    return _font_for_key(_style_key(typography))


def text_width(typography: Typography | None, text: str, size: float) -> float:
    """Rendered width of `text` in points, in the block's own face."""
    if not text:
        return 0.0
    return font_for(typography).text_length(text, fontsize=size)


def unsupported_chars(typography: Typography | None, text: str) -> set[str]:
    """Characters the block's face cannot draw -- these WILL come out as blanks
    or tofu, and are exactly what the non-Latin ingest gate exists to reject
    before they get here. Whitespace is never flagged."""
    font = font_for(typography)
    return {ch for ch in text if not ch.isspace() and font.has_glyph(ord(ch)) == 0}


def wrap_lines(
    text: str, width: float, typography: Typography | None, size: float
) -> list[str]:
    """Greedy, token-atomic word wrap of `text` to `width` points.

    A word too wide for the box is placed on its own line and allowed to bleed
    rather than being chopped mid-token: breaking "Gentlemen" into
    "Gentle"/"men" destroys a word and, when the token is a preserved entity,
    corrupts it. V2 is Latin-only, so the space-less-script wrapping V1 needed
    does not arise here.

    This drives the continuation SPLIT (which lines go on the origin page,
    which spill) and the routing estimate that precedes it. The ACTUAL fit is
    still confirmed by `insert_htmlbox`'s own return value -- this only has to
    be close enough to pick the right branch.
    """
    if not text.strip():
        return []
    if width <= 0:
        return text.split("\n")

    font = font_for(typography)
    lines: list[str] = []
    for paragraph in text.split("\n"):
        words = paragraph.split()
        if not words:
            lines.append("")
            continue
        current = ""
        for word in words:
            candidate = f"{current} {word}" if current else word
            if font.text_length(candidate, fontsize=size) <= width:
                current = candidate
                continue
            if current:
                lines.append(current)
            current = word  # a lone over-wide word occupies its own line and bleeds
        if current:
            lines.append(current)
    return lines or [""]


def wrap_line_count(
    text: str, width: float, typography: Typography | None, size: float
) -> int:
    """Number of lines `text` needs when wrapped to `width` points -- the
    routing estimate that decides whether to trust `insert_htmlbox` to fit the
    text or to spill it to a continuation page."""
    if not text.strip():
        return 0
    return max(1, len(wrap_lines(text, width, typography, size)))
