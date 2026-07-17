"""Phase 6 -- Adaptive Layout.

English translations are rarely the same length as their source. This
phase decides, per block, what to do about that: leave it alone, shrink it
to fit, grow its box and push the rest of the page down, or spill onto a
new page. It rewrites every block's bbox (and, where it chose to, the
font size and leading) so Phase 7 can draw each block at absolute
coordinates without making a single layout decision of its own.

Expansion is measured in *rendered points*, via reportlab metrics -- not
in characters. "The translation is 12% longer" is a claim about how much
room it takes on the page, and character count is a poor proxy for that
across scripts and fonts (app/services/text_metrics.py).

The four bands (Section 4, Phase 6), by expansion ratio:

    <5%    keep the box as-is.
    5-15%  shrink the font in 0.5pt steps (bounded) and tighten leading
           before considering reflow.
    15-30% let the box grow taller and push subsequent blocks down.
    >30%   as above, and let the page count grow.

Two invariants hold regardless of band, and they are the ones worth
stating plainly because they are what the phase is really for:

  1. **Text never overflows its box.** Whatever band a block lands in, its
     final box is big enough for its final text at its final font size. A
     band only decides *how* the fit is achieved (shrink vs grow), never
     whether it is.

  2. **A block is atomic.** It is never split across a page boundary. This
     falls out of the UDM itself -- a block has exactly one bbox and one
     id, and translation output is keyed by that id -- and it is what makes
     the plan's hard rules true by construction rather than by special
     case: a table or signature that doesn't fit moves *entirely* to the
     next page, and a paragraph can never be left as a single widowed line
     at a page break because it cannot be broken at all.

A page is never spent before the whitespace on it is. Growth anywhere on a
page pushes everything below it down, so a paragraph that re-wraps to one
extra line can knock a document's closing line onto a page of its own --
while the page it left behind still carries a hundred points of blank space
between its paragraphs. So before any block is allowed to spill, the gaps
between blocks are closed up by exactly as much as the overflow requires
(_reclaim_whitespace). A new page is what happens when the content genuinely
does not fit, not when it merely moved.

Signatures and images are never resized -- only moved. Headers and footers
are page furniture: they keep their coordinates and are re-emitted on each
continuation page rather than flowed.
"""

import uuid
from dataclasses import dataclass, field

from loguru import logger

from app.models.udm import Block, BlockType, BoundingBox, Page, Table, UDMDocument, validate_udm
from app.services.text_metrics import (
    DEFAULT_LEADING_RATIO,
    horizontal_limit,
    line_count,
    metric_font,
    text_height,
)

# Expansion-ratio band edges (Section 4, Phase 6).
_BAND_MINOR = 0.05
_BAND_MODERATE = 0.15
_BAND_MAJOR = 0.30

# Font shrinking is bounded per band: shrinking is a cheap way to absorb a
# little expansion, but a document whose body text has been quietly reduced
# by 4pt to avoid a reflow is a worse outcome than one extra page.
_FONT_STEP = 0.5
_MAX_SHRINK_BY_BAND = {
    "minor": 0.0,
    "moderate": 2.0,
    "major": 1.0,
    "extreme": 1.0,
}
_MIN_FONT_SIZE = 6.0

# Used when a block carries no typography at all (an image, or a table whose
# cells never had a font recorded).
_DEFAULT_FONT_SIZE = 10.0

# No block's font may exceed this fraction of the page height. This is a
# backstop against a broken extraction, not a typographic opinion: on a real
# scanned page, Tesseract read the printed border as a character and Phase 2
# derived a 188pt font for a heading whose true size was 15pt. At that size a
# five-word heading needed 1125pt on a 792pt page and every word in it was
# wider than the sheet, so the render came out clipped and overprinted. A
# fitting algorithm cannot rescue a font size that is simply wrong, so it is
# clamped here -- loudly -- before it can reach the page.
# 8% of Letter is ~63pt: larger than any real body or heading type, small
# enough that nonsense cannot survive it.
_MAX_FONT_RATIO = 0.08

# Leading is tightened only in the moderate band, where the whole point is
# to absorb the expansion without touching the page geometry.
_TIGHT_LEADING_RATIO = 1.05

# Blocks that are page furniture: they keep their coordinates and take no
# part in the vertical flow.
_FURNITURE_TYPES = {BlockType.HEADER, BlockType.FOOTER}

# Blocks whose box is never resized, only moved (Section 4, Phase 6 hard
# rules). A signature is an image of a human being's signature -- scaling
# it is a misrepresentation, not a layout choice.
_FIXED_SIZE_TYPES = {BlockType.IMAGE, BlockType.SIGNATURE}

_CELL_PADDING = 2.0

# How far content may encroach into the unused strip below the source's last
# line before a new page is spawned, as a fraction of page height. This exists
# because the bottom limit is otherwise inferred from where the source content
# happened to end -- which on a densely-filled page is exactly zero slack.
# Small enough to be invisible, large enough to absorb re-measurement drift.
#
# Note what it CANNOT do: it is clamped to the page height, so on a page whose
# source content already runs to the bottom edge it yields nothing at all.
# There is no room below the last line to lend. Room has to come from
# somewhere else -- see _reclaim_whitespace.
_SPILL_TOLERANCE_RATIO = 0.02

# The most of a gap between two blocks that may be closed up to keep a page
# from overflowing. Vertical whitespace is the one resource a page has that
# costs nothing to spend: a letter whose paragraph spacing is tightened by a
# few points reads as the same letter, while one whose closing line has been
# exiled to a second, otherwise-empty page does not.
#
# Half is a deliberate ceiling, not a target. Only as much slack as the
# overflow actually requires is ever taken (usually a small fraction of it),
# and the gaps that are consumed shrink in proportion to their size, so the
# page's rhythm is preserved even as it tightens. A block is never moved above
# the one before it, because a gap can never be compressed past zero.
_MAX_GAP_COMPRESSION = 0.5

# Fallback page margin when a page has no blocks to infer one from.
_DEFAULT_MARGIN = 72.0


@dataclass
class _Margins:
    top: float
    bottom: float  # the y beyond which no flowed content may extend


@dataclass
class _Placed:
    """A block with its required height resolved, waiting to be positioned.

    `source_height` is captured before anything moves: growth has to be
    measured against the block's ORIGINAL height, and by the time a block is
    positioned its bbox has already been overwritten.
    """

    block: Block
    height: float
    source_y0: float
    source_height: float
    row_heights: list[float] = field(default_factory=list)  # tables only


def _text_of(block: Block) -> str:
    """What Phase 6 lays out is the *translated* text -- that's the whole
    reason the box may no longer fit. Untranslated blocks (a document that
    somehow reached layout unprocessed) fall back to the source text so this
    phase degrades rather than crashes."""
    return block.translated_text or block.text or ""


def _leading_of(block: Block) -> float:
    if block.typography is None:
        return 0.0
    if block.typography.leading:
        return block.typography.leading
    return block.typography.font_size * DEFAULT_LEADING_RATIO


# --- expansion measurement -------------------------------------------


def _expansion_ratio(original: str, translated: str, font: str, size: float) -> float:
    from app.services.text_metrics import string_width

    original_width = string_width(original, font, size)
    if original_width <= 0:
        return 0.0
    return (string_width(translated, font, size) - original_width) / original_width


def _band(ratio: float) -> str:
    if ratio < _BAND_MINOR:
        return "minor"
    if ratio < _BAND_MODERATE:
        return "moderate"
    if ratio < _BAND_MAJOR:
        return "major"
    return "extreme"


def _sane_font_size(block: Block, page_height: float) -> tuple[float, bool]:
    """The block's font size, clamped to something a page can actually hold.
    Returns (size, was_clamped).

    Phase 6's job is to make text fit; it cannot do that if the size it was
    handed is nonsense. A font a twelfth of the page tall is not a heading, it
    is a broken extraction -- and left alone it yields words wider than the
    sheet, which get chopped, clipped and overprinted. Clamp it, and say so,
    rather than faithfully laying out garbage.

    `was_clamped` matters downstream: a block whose font was fabricated got its
    BOX from the same fabrication (both derive from the same OCR word boxes), so
    neither number deserves to be trusted.
    """
    typography = block.typography
    if typography is None:
        return _DEFAULT_FONT_SIZE, False

    ceiling = max(page_height * _MAX_FONT_RATIO, _MIN_FONT_SIZE)
    if typography.font_size <= ceiling:
        return typography.font_size, False

    logger.warning(
        f"block {block.id} ({block.type.value}) has a font size of {typography.font_size:.0f}pt on a "
        f"{page_height:.0f}pt page -- that is not type, it is a broken extraction; clamping to "
        f"{ceiling:.0f}pt and re-deriving its box from its text"
    )
    typography.font_size = ceiling
    return ceiling, True


def _fit_text_block(
    block: Block, band: str, page_width: float, page_height: float, fabricated: bool = False
) -> float:
    """Choose a font size and leading for `block`, and return the height its
    text needs at that choice.

    Two different questions are being asked here, and conflating them was a
    real bug that Phase 8 caught:

    *Should the font shrink?* is judged in LINES, against how many lines the
    SOURCE text needed under the same model. That calibration matters: a
    single-line heading's bbox is often just the glyph height, shorter than
    one modelled line, so judging "does it fit the box" would declare every
    heading in the document overflowing and shrink it for no reason. The
    honest question is whether the translation needs MORE lines than the
    original did.

    *How tall must the box be?* is answered in POINTS, and must be at least
    what the text actually needs -- `max(original, required)`. It cannot be
    calibrated against the model's opinion of the source, because that
    opinion can exceed the real box: we render in Noto, which is wider than
    a source PDF's Helvetica, so 20 extracted lines can re-wrap to 40. The
    earlier version grew the box only by (required - modelled_source), which
    left a 266pt box holding 541pt of text -- a fit that was arithmetically
    impossible in Phase 6's own metric, and which Phase 7 duly clipped.
    """
    typography = block.typography
    width = block.bbox.x1 - block.bbox.x0
    original_height = block.bbox.y1 - block.bbox.y0

    if typography is None or width <= 0:
        return original_height

    # NOTE: the caller has already run _sane_font_size (the clamp is idempotent,
    # so asking again here would report "not clamped" and lose the flag).
    font = metric_font(typography)
    base_size = typography.font_size
    translated = _text_of(block)

    # A word too wide for its box bleeds to the right rather than being chopped
    # mid-token; the page edge is the boundary it may not cross. Phase 7 derives
    # the same limit from the same numbers, so the two agree on where every line
    # breaks -- if they didn't, the layout certified here is not the one drawn.
    limit = horizontal_limit(page_width, block.bbox.x0)

    source_lines = line_count(block.text or "", width, font, base_size, limit)
    max_shrink = 0.0 if block.is_critical else _MAX_SHRINK_BY_BAND[band]
    leading_ratio = _TIGHT_LEADING_RATIO if (band == "moderate" and not block.is_critical) else DEFAULT_LEADING_RATIO

    size = base_size
    floor = max(_MIN_FONT_SIZE, base_size - max_shrink)
    lines = line_count(translated, width, font, size, limit)

    # Step the font down only while the translation still spills onto more
    # lines than the source occupied -- as far as the band allows, and never
    # further than it takes.
    while lines > source_lines and size - _FONT_STEP >= floor:
        size -= _FONT_STEP
        lines = line_count(translated, width, font, size, limit)

    typography.font_size = size
    typography.leading = size * leading_ratio

    # The box is whatever the text genuinely needs, never less. If shrinking
    # got the translation back into the source's line count, this is the
    # original height and nothing moves; otherwise the box grows and the
    # reflow pushes the page down -- the higher bands' answer.
    required = lines * typography.leading

    if fabricated:
        # The box came from the same broken extraction as the font: on the
        # scanned page that surfaced this, the phantom word dragged the
        # heading's box across the entire sheet, so it "contained" every
        # paragraph below it. Keeping that box would leave the block claiming
        # ground it does not occupy. Re-derive it from the text instead.
        return required

    return max(original_height, required)


# --- tables -----------------------------------------------------------


def _cell_limit(block: Block, cell) -> float:
    """A cell's text may bleed past its own column rather than be chopped
    mid-word, but never past the table's right edge -- a word crossing the
    outer rule would read as belonging to nothing at all."""
    return horizontal_limit(block.bbox.x1, cell.bbox.x0 + _CELL_PADDING)


def _fit_table_block(block: Block) -> tuple[float, list[float]]:
    """Return (table height, per-row heights) after fitting translated cell
    text. Rows only ever grow: shrinking a row to fit a shorter translation
    would misalign the grid against the ruling lines Phase 7 draws.

    A table is critical, so its font is never reduced -- the alternative to
    a taller table is an unreadable one.
    """
    table = block.table
    original_height = block.bbox.y1 - block.bbox.y0
    if table is None or not table.cells:
        return original_height, []

    font = metric_font(block.typography)
    size = block.typography.font_size if block.typography else _DEFAULT_FONT_SIZE
    leading = _leading_of(block) or size * DEFAULT_LEADING_RATIO

    row_indexes = sorted({cell.row for cell in table.cells})
    row_position = {row: i for i, row in enumerate(row_indexes)}
    heights = [0.0] * len(row_indexes)

    # Baseline: whatever each row already was.
    for cell in table.cells:
        if cell.row_span == 1:
            i = row_position[cell.row]
            heights[i] = max(heights[i], cell.bbox.y1 - cell.bbox.y0)
    for i, height in enumerate(heights):
        if height <= 0:  # a row made entirely of spanning cells
            heights[i] = original_height / max(len(row_indexes), 1)

    # Single-row cells grow their own row.
    for cell in table.cells:
        if cell.row_span != 1:
            continue
        width = (cell.bbox.x1 - cell.bbox.x0) - 2 * _CELL_PADDING
        needed = (
            text_height(
                cell.translated_text or cell.text,
                width,
                font,
                size,
                leading,
                _cell_limit(block, cell),
            )
            + 2 * _CELL_PADDING
        )
        i = row_position[cell.row]
        heights[i] = max(heights[i], needed)

    # Spanning cells only grow their LAST spanned row, and only if the rows
    # they cover don't already give them enough room.
    for cell in table.cells:
        if cell.row_span <= 1:
            continue
        width = (cell.bbox.x1 - cell.bbox.x0) - 2 * _CELL_PADDING
        needed = (
            text_height(
                cell.translated_text or cell.text,
                width,
                font,
                size,
                leading,
                _cell_limit(block, cell),
            )
            + 2 * _CELL_PADDING
        )
        start = row_position[cell.row]
        end = min(start + cell.row_span, len(heights))
        spanned = sum(heights[start:end])
        if needed > spanned and end > start:
            heights[end - 1] += needed - spanned

    return sum(heights), heights


def _reposition_table_cells(block: Block, row_heights: list[float]) -> None:
    """Rewrite every cell's bbox to match the table's new origin and row
    heights. Cells keep their columns; only the vertical grid moves."""
    table: Table | None = block.table
    if table is None or not row_heights:
        return

    row_indexes = sorted({cell.row for cell in table.cells})
    row_position = {row: i for i, row in enumerate(row_indexes)}

    tops = [block.bbox.y0]
    for height in row_heights:
        tops.append(tops[-1] + height)

    for cell in table.cells:
        start = row_position[cell.row]
        end = min(start + max(cell.row_span, 1), len(row_heights))
        cell.bbox.page_index = block.bbox.page_index
        cell.bbox.y0 = tops[start]
        cell.bbox.y1 = tops[end] if end > start else tops[start] + row_heights[start]

    table.bbox = BoundingBox(
        page_index=block.bbox.page_index,
        x0=block.bbox.x0,
        y0=block.bbox.y0,
        x1=block.bbox.x1,
        y1=block.bbox.y1,
    )


# --- page geometry ----------------------------------------------------


def _margins_for(page: Page) -> _Margins:
    """Infer the usable vertical band from the page's own content.

    Deriving margins from the document beats assuming a constant: a
    certificate and an A4 letter have nothing in common except that neither
    wants its body text printed over its footer.
    """
    flowed = [b for b in page.blocks if b.type not in _FURNITURE_TYPES]
    header_bottom = max((b.bbox.y1 for b in page.blocks if b.type == BlockType.HEADER), default=None)
    footer_top = min((b.bbox.y0 for b in page.blocks if b.type == BlockType.FOOTER), default=None)

    top = header_bottom if header_bottom is not None else min((b.bbox.y0 for b in flowed), default=_DEFAULT_MARGIN)

    if footer_top is not None:
        # A footer is a hard floor. Body text may never encroach on it, so
        # there is no slack to give here.
        bottom = footer_top
    else:
        # Assume a bottom margin mirroring the top one, but never push the
        # limit above content the source document already placed lower.
        symmetric = page.height - top
        bottom = max(symmetric, max((b.bbox.y1 for b in flowed), default=0.0))

        # ...then allow a little encroachment into the unused strip below.
        # Without it, a page whose source content runs close to the bottom
        # edge has ZERO slack -- the limit lands exactly where the last line
        # ended -- so a block that grows by one point when re-measured in Noto
        # spills onto a page of its own. Observed on a real scanned letter: a
        # ~1pt overshoot exiled the closing name to a second, near-empty page.
        # A rounding error should not cost a page; a genuine expansion still
        # does, because it exceeds this by far.
        bottom = min(page.height, bottom + page.height * _SPILL_TOLERANCE_RATIO)

    return _Margins(top=max(top, 0.0), bottom=min(bottom, page.height))


def _clone_furniture(block: Block, page_index: int) -> Block:
    """Copy a header/footer onto a continuation page.

    It gets a fresh id: block ids are unique across the document and
    translation output is keyed by them, so re-using one would create two
    blocks claiming the same translation. The copy keeps the already-
    translated text, so nothing is re-sent to the LLM.
    """
    clone = block.model_copy(deep=True)
    clone.id = str(uuid.uuid4())
    clone.bbox.page_index = page_index
    return clone


# --- flow -------------------------------------------------------------


def _new_page(source: Page, index: int) -> Page:
    return Page(index=index, width=source.width, height=source.height, blocks=[])


def _overflow(placed: list[_Placed], margins: _Margins) -> float:
    """How far past the bottom limit this page's content would run, in points,
    if it were flowed exactly as the source positioned it.

    This is the same arithmetic _flow_document does -- source position plus the
    growth of everything above -- asked as a question instead of acted on, so
    the answer can be used to decide whether a page is needed at all.
    """
    shift = 0.0
    worst = 0.0
    for item in placed:
        worst = max(worst, item.source_y0 + shift + item.height - margins.bottom)
        shift += max(0.0, item.height - item.source_height)
    return worst


def _reclaim_whitespace(placed: list[_Placed], margins: _Margins) -> None:
    """Close up the gaps between blocks, just enough to keep the page from
    overflowing. Pulls blocks up in place (via `source_y0`); a page that
    already fits is left untouched.

    This is what stops a page being spent on almost nothing. A block's height
    is re-measured in the fonts we actually render with, which are wider than
    the ones the source was set in, so a paragraph that occupied five lines can
    genuinely need six -- and because blocks hold their absolute positions,
    every one of those extra points is pushed onto whatever sits below. On a
    document whose last line sits near the bottom edge (a letter's closing
    name, a certificate's serial number -- exactly the content that ends a
    page), a dozen points of growth four paragraphs up is enough to exile it to
    a page of its own. The source page meanwhile is carrying a hundred points
    of blank space between its paragraphs.

    Spending that blank space is strictly the better trade, and it is the one a
    typesetter would make without hesitating. Only the overflow is reclaimed,
    never more; each gap gives up the same fraction of its slack, so the page
    tightens evenly rather than having one gap collapsed to nothing; and no gap
    yields more than _MAX_GAP_COMPRESSION of itself, so blocks cannot touch,
    let alone cross. If the page still overflows afterwards, the growth is real
    and _flow_document spills it onto a new page as before -- the whitespace
    was simply never the reason.
    """
    overflow = _overflow(placed, margins)
    if overflow <= 0 or len(placed) < 2:
        return

    # Slack lives in the SOURCE gaps: what the page looked like before anything
    # grew. A gap is the blank band between one block's bottom and the next
    # block's top; blocks that overlap or touch offer nothing.
    slack = [0.0]  # the first block keeps its position -- there is no gap above it
    for previous, item in zip(placed, placed[1:], strict=False):
        gap = item.source_y0 - (previous.source_y0 + previous.source_height)
        slack.append(max(0.0, gap) * _MAX_GAP_COMPRESSION)

    available = sum(slack)
    if available <= 0:
        return

    taken = min(overflow, available)
    factor = taken / available

    # Every gap above a block that closes up moves that block -- and everything
    # below it -- up by that much, so the pull accumulates down the page.
    pull = 0.0
    for item, gap_slack in zip(placed, slack, strict=False):
        pull += gap_slack * factor
        item.source_y0 -= pull

    logger.info(
        f"reclaimed {taken:.0f}pt of {available:.0f}pt of inter-block whitespace to absorb "
        f"{overflow:.0f}pt of overflow"
        + ("" if taken >= overflow else " -- still short, the page will spill")
    )


def _place(placed: _Placed, page_index: int, y0: float) -> None:
    block = placed.block
    height = placed.height
    block.bbox.page_index = page_index
    block.bbox.y0 = y0
    block.bbox.y1 = y0 + height
    if block.type == BlockType.TABLE:
        _reposition_table_cells(block, placed.row_heights)


def _flow_document(document: UDMDocument) -> list[Page]:
    """Position every block, spilling onto new pages when the current one
    runs out of room.

    Blocks keep their original vertical position unless something above them
    grew -- this is an absolutely-positioned document being adjusted, not a
    word processor reflowing from the top. `shift` carries that accumulated
    growth down the page, and _reclaim_whitespace absorbs as much of it as the
    page's own blank space can pay for before any of it costs a page.
    """
    output: list[Page] = []
    overflow_count = 0

    for source_page in document.pages:
        margins = _margins_for(source_page)
        furniture = [b for b in source_page.blocks if b.type in _FURNITURE_TYPES]
        flowed = [b for b in source_page.blocks if b.type not in _FURNITURE_TYPES]

        page = _new_page(source_page, len(output))
        output.append(page)
        for block in furniture:
            block.bbox.page_index = page.index
            page.blocks.append(block)

        placements = _resolve_heights(flowed, source_page.width, source_page.height)

        # Spend the page's blank space before spending a whole new page.
        _reclaim_whitespace(placements, margins)

        shift = 0.0
        for placed in placements:
            y0 = placed.source_y0 + shift

            if y0 + placed.height > margins.bottom:
                # Doesn't fit in what's left of this page. The block is
                # atomic, so the WHOLE block moves to a fresh page -- which
                # is exactly the plan's never-split rule for tables and
                # signatures, and incidentally makes widowed lines
                # impossible.
                page = _new_page(source_page, len(output))
                output.append(page)
                for block in furniture:
                    page.blocks.append(_clone_furniture(block, page.index))

                shift = margins.top - placed.source_y0
                y0 = margins.top

                if y0 + placed.height > margins.bottom:
                    # Taller than an entire empty page. Nothing can make this
                    # fit; clamp it to the page and say so, rather than emit
                    # a bbox that escapes the page and fails validation.
                    overflow_count += 1
                    logger.warning(
                        f"block {placed.block.id} ({placed.block.type.value}) needs "
                        f"{placed.height:.0f}pt but a full page offers only "
                        f"{margins.bottom - margins.top:.0f}pt; clamping -- its text will be clipped"
                    )
                    placed.height = margins.bottom - margins.top
                    if placed.row_heights:
                        placed.row_heights = _scale_rows(placed.row_heights, placed.height)

            _place(placed, page.index, y0)
            page.blocks.append(placed.block)

            # Anything this block gained pushes everything below it down.
            shift += max(0.0, placed.height - placed.source_height)

    if overflow_count:
        logger.warning(f"{overflow_count} block(s) exceeded a full page and were clamped")
    return output


def _scale_rows(row_heights: list[float], total: float) -> list[float]:
    current = sum(row_heights)
    if current <= 0:
        return row_heights
    factor = total / current
    return [height * factor for height in row_heights]


def _resolve_heights(blocks: list[Block], page_width: float, page_height: float) -> list[_Placed]:
    """Work out how tall every block needs to be, before anything is moved."""
    resolved: list[_Placed] = []

    for block in sorted(blocks, key=lambda b: b.reading_order):
        source_y0 = block.bbox.y0
        original_height = block.bbox.y1 - block.bbox.y0

        if block.type in _FIXED_SIZE_TYPES:
            resolved.append(
                _Placed(
                    block=block,
                    height=original_height,
                    source_y0=source_y0,
                    source_height=original_height,
                )
            )
            continue

        if block.type == BlockType.TABLE:
            _sane_font_size(block, page_height)  # a table's type can be broken too
            height, row_heights = _fit_table_block(block)
            resolved.append(
                _Placed(
                    block=block,
                    height=max(height, original_height),
                    source_y0=source_y0,
                    source_height=original_height,
                    row_heights=row_heights,
                )
            )
            continue

        font = metric_font(block.typography)
        size, fabricated = _sane_font_size(block, page_height)
        ratio = _expansion_ratio(block.text or "", _text_of(block), font, size)
        height = _fit_text_block(block, _band(ratio), page_width, page_height, fabricated)
        resolved.append(
            _Placed(
                block=block,
                height=height,
                source_y0=source_y0,
                source_height=original_height,
            )
        )

    return resolved


def _renumber(document: UDMDocument) -> None:
    order = 0
    for page in document.pages:
        page.blocks.sort(key=lambda b: b.reading_order)
        for block in page.blocks:
            block.reading_order = order
            order += 1


def adapt_layout(document: UDMDocument) -> UDMDocument:
    """Re-lay-out `document` for its translated text (mutated in place)."""
    original_page_count = len(document.pages)

    # Record the pre-layout page count before a single page can be added --
    # this is the last moment it is knowable, and Phase 8 uses it to tell an
    # honest expansion from a layout bug that ballooned the document.
    # Only stamped once: on a re-run over an already-laid-out UDM, len(pages)
    # is the GROWN count, and overwriting would quietly launder the very
    # runaway pagination the field exists to expose.
    if document.source_page_count is None:
        document.source_page_count = original_page_count

    for page in document.pages:
        for block in page.blocks:
            if block.origin is None:
                block.origin = block.bbox.model_copy()

    document.pages = _flow_document(document)
    _renumber(document)

    validate_udm(document)

    added = len(document.pages) - original_page_count
    logger.info(
        f"layout complete: {original_page_count} source page(s) -> {len(document.pages)} "
        f"({'+' if added >= 0 else ''}{added})"
    )
    return document
