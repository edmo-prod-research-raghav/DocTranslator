"""Rendered-text measurement (Section 5.2 / Phase 6).

Phase 6 decides layout from how wide text actually *renders*, not from how
many characters it has -- character count is a poor proxy across scripts
and fonts, and "the translation is 12% longer" is a claim about points on
a page, not about len().

Measurement asks app/services/font_manager.py which font a block uses, and
that is the SAME font Phase 7 draws with. This matters more than it looks:
if Phase 6 proved a fit using Helvetica's widths and Phase 7 rendered in
Noto's, the text would overflow the box Phase 6 had just certified. One
font authority, one set of widths.

There is one trap, verified empirically: `pdfmetrics.stringWidth` does NOT
raise on text the font cannot render -- it silently returns a meaningless
number. Five CJK characters measure as 45.7pt at 12pt under Helvetica,
where the truth is nearer 60pt. A silently wrong width is worse than an
exception, because it produces a layout that looks computed and is simply
wrong. So a glyph the font doesn't have is never handed to stringWidth; it
is measured by a script-aware em-fraction estimate instead.
"""

from reportlab.pdfbase import pdfmetrics

from app.models.udm import Typography
from app.services import font_manager

# Em fractions for characters the chosen font cannot render at all. Full-width
# scripts (CJK, Kana, Hangul) occupy roughly one em per glyph; most other
# scripts average around half an em.
_WIDE_EM = 1.0
_DEFAULT_EM = 0.55

_WIDE_RANGES = (
    (0x1100, 0x115F),  # Hangul Jamo
    (0x2E80, 0xA4CF),  # CJK radicals, Kangxi, Kana, CJK Unified Ideographs
    (0xAC00, 0xD7A3),  # Hangul syllables
    (0xF900, 0xFAFF),  # CJK compatibility ideographs
    (0xFF00, 0xFF60),  # Fullwidth forms
    (0x20000, 0x2FFFD),  # CJK extension B+
)

# Scripts that do not put spaces between words. For these, breaking a run of
# characters across lines IS the correct typography -- it is how the script is
# set. For every other script it is mutilation: "Gentlemen" becomes "Gentle" /
# "men", which is not a word, is not searchable, and (when the token is a
# preserved URL or date) silently destroys an entity Phase 5 went to great
# lengths to protect.
_NO_SPACE_RANGES = _WIDE_RANGES + (
    (0x0E00, 0x0E7F),  # Thai
    (0x0E80, 0x0EFF),  # Lao
    (0x1000, 0x109F),  # Myanmar
    (0x1780, 0x17FF),  # Khmer
    (0x0F00, 0x0FFF),  # Tibetan
)

DEFAULT_LEADING_RATIO = 1.2


def metric_font(typography: Typography | None) -> str:
    """The font a block is measured with -- which is, deliberately, the exact
    same font Phase 7 will draw it with (app/services/font_manager.py)."""
    return font_manager.font_for(typography)


def _is_wide(char: str) -> bool:
    code = ord(char)
    return any(low <= code <= high for low, high in _WIDE_RANGES)


def _is_space_less_script(char: str) -> bool:
    code = ord(char)
    return any(low <= code <= high for low, high in _NO_SPACE_RANGES)


def breaks_between_characters(word: str) -> bool:
    """Is this token from a script that legitimately breaks mid-token?

    True for CJK/Thai/Khmer and friends, which have no spaces and MUST wrap by
    character. False for anything space-delimited, where a mid-word break is a
    typographic error, not a line-breaking strategy.
    """
    return any(_is_space_less_script(char) for char in word)


def horizontal_limit(right_edge: float, x0: float) -> float:
    """The hard right boundary for text starting at `x0`.

    Both Phase 6 and Phase 7 derive line breaks from this identically -- if
    they disagreed about where a line ends, the layout Phase 6 certified is
    not the layout Phase 7 draws.
    """
    return max(right_edge - x0, 1.0)


def string_width(text: str, font: str, size: float) -> float:
    """Rendered width of `text` in points.

    Exact for characters the font can actually render; a script-aware
    estimate for the rest. stringWidth is never asked about a glyph the font
    doesn't have -- it does not raise, it just returns a plausible-looking
    wrong number, and a silently wrong width produces a layout that looks
    computed and is simply wrong.
    """
    if not text:
        return 0.0
    if font_manager.supports_all(font, text):
        return pdfmetrics.stringWidth(text, font, size)

    width = 0.0
    for char in text:
        if font_manager.supports(font, char):
            width += pdfmetrics.stringWidth(char, font, size)
        else:
            width += size * (_WIDE_EM if _is_wide(char) else _DEFAULT_EM)
    return width


def wrap_lines(
    text: str, width: float, font: str, size: float, max_width: float | None = None
) -> list[str]:
    """Greedy word wrap at `width` points.

    A single token too wide for `width` is NOT chopped up. It is placed on its
    own line and allowed to bleed past the right edge of its box. This looks
    slightly untidy; the alternative is worse in every way that matters. A
    translated word is an atom: "Gentlemen" broken to fit a box sized for the
    Spanish "Señores" renders as "Gentle" / "men", which is not a word, is not
    findable in the text layer, and -- when the token happens to be a URL or a
    date that Phase 5 preserved verbatim -- destroys the entity it spent a
    placeholder round-trip protecting. Boxes are estimates; words are not.

    Two exceptions, in order:

    * Scripts with no spaces (CJK, Thai, ...) wrap BY character, because that
      is how those scripts are set. Refusing to break them would produce one
      unbounded line, not a paragraph.
    * `max_width`, when given, is a hard boundary (the page edge, or a table's
      right edge). A token too wide even for that has nowhere to bleed TO --
      letting it run would push it off the page, where the viewer crops it and
      the content is simply lost. Breaking is then the least-bad option, and a
      token wider than an entire page is pathological anyway.
    """
    if not text:
        return []
    if width <= 0:
        return [text]

    lines: list[str] = []
    for paragraph in text.split("\n"):
        words = paragraph.split()
        if not words:
            lines.append("")
            continue

        current = ""
        for word in words:
            candidate = f"{current} {word}" if current else word
            if string_width(candidate, font, size) <= width:
                current = candidate
                continue

            if current:
                lines.append(current)
                current = ""

            word_width = string_width(word, font, size)
            if word_width <= width:
                current = word
                continue

            # The token alone is wider than the box.
            if breaks_between_characters(word):
                limit = width  # a space-less script: breaking is correct
            elif max_width is not None and word_width > max_width:
                limit = max_width  # nowhere left to bleed: break or lose it
            else:
                lines.append(word)  # let it bleed past the box, intact
                continue

            chunks = _break_word(word, limit, font, size)
            lines.extend(chunks[:-1])
            current = chunks[-1] if chunks else ""

        if current:
            lines.append(current)

    return lines or [""]


def _break_word(word: str, width: float, font: str, size: float) -> list[str]:
    chunks: list[str] = []
    current = ""
    for char in word:
        candidate = current + char
        if current and string_width(candidate, font, size) > width:
            chunks.append(current)
            current = char
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def line_count(
    text: str, width: float, font: str, size: float, max_width: float | None = None
) -> int:
    if not text:
        return 0
    return max(1, len(wrap_lines(text, width, font, size, max_width)))


def text_height(
    text: str,
    width: float,
    font: str,
    size: float,
    leading: float,
    max_width: float | None = None,
) -> float:
    """Height in points needed to render `text` wrapped to `width`."""
    return line_count(text, width, font, size, max_width) * leading
