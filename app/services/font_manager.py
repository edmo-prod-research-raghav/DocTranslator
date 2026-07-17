"""Font selection, registration and coverage (Section 5.2).

This module is the single authority on "which font renders this block" --
and that centralization is load-bearing, not tidiness. Phase 6 decides a
block's text FITS its box by measuring rendered width; Phase 7 draws it. If
those two steps disagreed about the font, Phase 6 would prove a fit in
Helvetica metrics and Phase 7 would overflow the box in Noto ones. So both
call `font_for()`, and the widths they compute are the same widths by
construction.

Why bundle Noto at all: reportlab's built-in base-14 fonts (Helvetica,
Times) cannot render most non-Latin glyphs, and they are not embedded in
the output PDF. A preserved entity that kept its original script -- or any
source language beyond Western Europe -- would come out as blanks or
tofu. Noto Sans/Serif cover Latin, Greek and Cyrillic, are SIL OFL
licensed, and get subset-embedded into the PDF by reportlab.

If the font files are absent (a fresh checkout that skipped the asset
step), everything still works: selection degrades to the base-14 names and
coverage narrows to WinAnsi. It degrades; it does not crash.
"""

from functools import lru_cache
from pathlib import Path

from loguru import logger
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

from app.models.udm import Typography

FONT_DIR = Path(__file__).resolve().parents[2] / "assets" / "fonts"

# (is_serif, is_bold, is_italic) -> (registered name, file)
_BUNDLED: dict[tuple[bool, bool, bool], tuple[str, str]] = {
    (False, False, False): ("NotoSans", "NotoSans-Regular.ttf"),
    (False, True, False): ("NotoSans-Bold", "NotoSans-Bold.ttf"),
    (False, False, True): ("NotoSans-Italic", "NotoSans-Italic.ttf"),
    (False, True, True): ("NotoSans-BoldItalic", "NotoSans-BoldItalic.ttf"),
    (True, False, False): ("NotoSerif", "NotoSerif-Regular.ttf"),
    (True, True, False): ("NotoSerif-Bold", "NotoSerif-Bold.ttf"),
    (True, False, True): ("NotoSerif-Italic", "NotoSerif-Italic.ttf"),
    (True, True, True): ("NotoSerif-BoldItalic", "NotoSerif-BoldItalic.ttf"),
}

# Used only when the bundled files are missing. These are NOT embedded in
# the PDF and cover only WinAnsi.
_BASE14: dict[tuple[bool, bool, bool], str] = {
    (False, False, False): "Helvetica",
    (False, True, False): "Helvetica-Bold",
    (False, False, True): "Helvetica-Oblique",
    (False, True, True): "Helvetica-BoldOblique",
    (True, False, False): "Times-Roman",
    (True, True, False): "Times-Bold",
    (True, False, True): "Times-Italic",
    (True, True, True): "Times-BoldItalic",
}

# The original font's family name is all Phase 2 gives us -- there is no
# font file to introspect -- so serif-vs-sans is classified from the name.
_SERIF_HINTS = (
    "times", "serif", "georgia", "garamond", "book", "minion",
    "cambria", "roman", "palatino", "baskerville", "song", "ming",
)

_BASE14_ENCODING = "cp1252"

_registered = False
_fonts_available = False


def register_fonts() -> bool:
    """Register the bundled faces with reportlab. Idempotent, and called
    once per process rather than once per block -- registering a 600KB TTF
    for every block would dominate render time.

    Returns True if the real fonts are in play, False if we degraded to
    base-14.
    """
    global _registered, _fonts_available
    if _registered:
        return _fonts_available

    _registered = True
    missing = [f for _, f in _BUNDLED.values() if not (FONT_DIR / f).is_file()]
    if missing:
        logger.warning(
            f"bundled fonts missing from {FONT_DIR} ({len(missing)} file(s)); "
            "falling back to base-14 -- non-Latin glyphs will not render and "
            "fonts will not be embedded in the output PDF"
        )
        _fonts_available = False
        return False

    for name, filename in _BUNDLED.values():
        pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / filename)))

    # So reportlab resolves bold/italic variants of a family correctly.
    for serif, family in ((False, "NotoSans"), (True, "NotoSerif")):
        pdfmetrics.registerFontFamily(
            family,
            normal=_BUNDLED[(serif, False, False)][0],
            bold=_BUNDLED[(serif, True, False)][0],
            italic=_BUNDLED[(serif, False, True)][0],
            boldItalic=_BUNDLED[(serif, True, True)][0],
        )

    _fonts_available = True
    logger.info(f"registered {len(_BUNDLED)} bundled fonts from {FONT_DIR}")
    return True


def fonts_are_embedded() -> bool:
    """True when rendering will embed real font programs (Phase 8 asserts
    this -- a base-14 render is a silently degraded one)."""
    return register_fonts()


def _style_key(typography: Typography | None) -> tuple[bool, bool, bool]:
    if typography is None:
        return (False, False, False)
    family = (typography.font_family or "").lower()
    is_serif = any(hint in family for hint in _SERIF_HINTS)
    return (is_serif, bool(typography.is_bold), bool(typography.is_italic))


def font_for(typography: Typography | None) -> str:
    """The registered font name to both MEASURE and DRAW this block with."""
    key = _style_key(typography)
    if register_fonts():
        return _BUNDLED[key][0]
    return _BASE14[key]


@lru_cache(maxsize=16)
def _coverage(font_name: str) -> frozenset[int] | None:
    """The set of codepoints a font can actually render, read from its cmap.

    None means "base-14": coverage is WinAnsi, checked by encoding instead.
    """
    for _, (name, filename) in _BUNDLED.items():
        if name == font_name:
            from fontTools.ttLib import TTFont as FTFont

            path = FONT_DIR / filename
            if not path.is_file():
                return None
            with FTFont(str(path), fontNumber=0) as font:
                return frozenset(font.getBestCmap().keys())
    return None


def supports(font_name: str, char: str) -> bool:
    """Can `font_name` actually draw `char`?

    This must be asked explicitly, because neither reportlab nor the PDF
    format will tell us: an unsupported character is silently rendered as a
    blank or a .notdef box, and `stringWidth` happily returns a number for
    it. Measuring a glyph the font cannot draw is how a layout ends up
    looking computed and being wrong.
    """
    coverage = _coverage(font_name)
    if coverage is None:
        try:
            char.encode(_BASE14_ENCODING)
        except UnicodeEncodeError:
            return False
        return True
    return ord(char) in coverage


def supports_all(font_name: str, text: str) -> bool:
    return all(supports(font_name, char) for char in text)


def unsupported_chars(font_name: str, text: str) -> set[str]:
    return {char for char in text if not char.isspace() and not supports(font_name, char)}


def _reset_for_tests() -> None:
    """Force re-registration. Tests use this to exercise the degraded path."""
    global _registered, _fonts_available
    _registered = False
    _fonts_available = False
    _coverage.cache_clear()
