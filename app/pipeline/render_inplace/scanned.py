"""Scanned pages: COVER the source text, then INSERT the translation (5.3).

A scanned page is one big image XObject, so the native trick does not apply:
redacting an image blanks and RE-ENCODES the whole page, degrading it
everywhere and voiding the "untouched" guarantee. So we never redact here. We
paint over each source-text rect in its own sampled paper colour (a vector
rectangle when the background is flat, a synthesized patch when it is textured
or ruled -- see background.py), which leaves the page image itself untouched,
and then draw the translation on top.

Each cover rect is DILATED slightly before painting: without it a grey
anti-alias ghost of the original glyphs survives around every patch, and it is
very visible.

The one case we must REFUSE (section 5.4): text sitting ON a PHOTOGRAPH. No
background estimate is right there -- inpainting a face is a lie, and an opaque
scar across a photo is worse than an untranslated caption. But "on" must be
GEOMETRICALLY HONEST: Textract groups the lines that WRAP AROUND a photo into
one region, and that region's rectangular bbox necessarily spans the photo too,
even though the glyphs never touch it. So the decision is by AREA FRACTION, not
intersection -- a block mostly INSIDE a figure is a caption printed on it and
is refused; a block merely overlapping one is a wrap-around, and its FREE
REGION (rect minus the figure rects) is covered and re-drawn while the figure's
pixels are never painted at all. Tables decide PER CELL, so one cell under a
photo no longer refuses a whole otherwise-clean table.
"""

import fitz
from loguru import logger

from app.models.udm import Block, BlockType, Page
from app.pipeline.render_inplace import background, common

# Dilation of a cover rect, in points, to swallow the anti-alias fringe of the
# glyphs beneath. (The plan suggests ~2.5pt for JPEG page images; 1.5pt is the
# safe default for the lossless case and is widened where needed.)
_DILATE_PT = 1.5

_ON_FIGURE_NOTE = "text over a figure/photograph; left untouched and not translated"


def _dilate(rect: fitz.Rect, pad: float) -> fitz.Rect:
    return fitz.Rect(rect.x0 - pad, rect.y0 - pad, rect.x1 + pad, rect.y1 + pad)


def _cover_free_pieces(
    fpage: fitz.Page, arr, scale: float, rect: fitz.Rect, figure_rects: list[fitz.Rect]
) -> None:
    """Cover `rect` (already dilated) EXCEPT where it overlaps a figure: paint
    each free sub-rect in its own sampled background. A protected figure's
    pixels are never painted, whatever the block geometry claims."""
    for piece in common.subtract_rects(rect, figure_rects):
        bg, sigma = background.estimate(arr, piece, scale)
        background.cover_rect(fpage, piece, arr, scale, bg, sigma)


def render_scanned_page(ctx: common.RenderContext, fpage: fitz.Page, udm_page: Page) -> None:
    blocks = sorted(udm_page.blocks, key=lambda b: b.reading_order)
    arr, scale = background.page_raster(fpage, ctx.dpi)
    # SOURCE artwork only: an editor-inserted image is new pixels drawn on
    # top, not a photograph on the scan that covering could scar.
    figure_rects = [
        common.origin_rect(b) for b in blocks if common.is_protected(b) and not b.inserted
    ]

    refused_blocks: set[str] = set()
    refused_cells: dict[str, set[tuple[int, int]]] = {}

    # --- pass 1: cover the source text (free region only) --------------
    for block in blocks:
        # An INSERTED block has no source ink on the scan -- there is nothing
        # to cover, and painting its rect would scar whatever the user placed
        # it over.
        if common.is_protected(block) or block.inserted:
            continue

        if block.type == BlockType.TABLE and block.table is not None:
            # PER CELL: a cell genuinely under a photo is skipped (its original
            # pixels stay); every other cell is covered and translated normally.
            skipped: set[tuple[int, int]] = set()
            for cell in block.table.cells:
                cell_rect = common.rect_of(cell.bbox)
                if common.figure_overlap_fraction(cell_rect, figure_rects) >= common.ON_FIGURE_FRACTION:
                    skipped.add((cell.row, cell.col))
                    continue
                _cover_free_pieces(fpage, arr, scale, _dilate(cell_rect, _DILATE_PT), figure_rects)
            if skipped:
                refused_cells[block.id] = skipped
                note = f"{len(skipped)} table cell(s) over a figure/photograph; left untouched"
                block.degraded = note if not block.degraded else f"{block.degraded}; {note}"
                logger.warning(f"block {block.id}: {note}")
            continue

        rect = common.origin_rect(block)
        if common.figure_overlap_fraction(rect, figure_rects) >= common.ON_FIGURE_FRACTION:
            # Mostly INSIDE the artwork: a caption printed on the photo. The
            # source pixels cannot be honestly erased either way. If the HUMAN
            # moved the block, still draw the translation at its new position
            # (pass 2); only an unmoved block is refused outright.
            if common.is_user_positioned(block):
                block.degraded = (
                    "source text sits on a figure/photograph and was not erased; "
                    "translation drawn at the moved position"
                )
                logger.warning(f"block {block.id}: {block.degraded}")
            else:
                block.degraded = _ON_FIGURE_NOTE
                logger.error(f"block {block.id}: {block.degraded}")
                refused_blocks.add(block.id)
            continue
        _cover_free_pieces(fpage, arr, scale, _dilate(rect, _DILATE_PT), figure_rects)

    # --- pass 2: draw the translations ---------------------------------
    obstacles = common.occupancy(fpage, udm_page)
    for block in blocks:
        # User-inserted image: the one kind of new pixels this renderer adds.
        # Must run BEFORE the protected skip (is_protected is True for every
        # IMAGE block, inserted or not).
        if block.inserted and block.type == BlockType.IMAGE:
            common.draw_inserted_image(ctx, fpage, block)
            continue
        if common.is_protected(block) or block.id in refused_blocks:
            continue
        if block.type == BlockType.TABLE and block.table is not None:
            skipped = refused_cells.get(block.id, set())
            for cell in block.table.cells:
                if (cell.row, cell.col) in skipped:
                    continue
                text = cell.translated_text or cell.text or ""
                cell_rect = common.rect_of(cell.bbox)
                free = common.largest_free_rect(cell_rect, figure_rects) or cell_rect
                common.place_cell(ctx, fpage, block, text, free)
            # Covering the source text also painted over this scanned table's
            # ruling (raster, not vector); redraw the lines the original page
            # actually had, so the table reads as a table and not loose text.
            common.draw_table_grid(fpage, block, arr, scale, skipped)
            continue

        rect = common.place_rect(block)
        # A block the HUMAN moved or inserted draws exactly where the user put
        # it -- the figure juggling and whitespace extension below keep an
        # AUTOMATIC placement honest; a deliberate placement IS the decision.
        if common.is_user_positioned(block):
            common.place_text_block(ctx, fpage, udm_page, block, rect)
            continue
        free = common.largest_free_rect(rect, figure_rects)
        if free is None:
            # No sub-rect a text line could live in survived the subtraction.
            block.degraded = _ON_FIGURE_NOTE
            logger.error(f"block {block.id}: {block.degraded}")
            continue
        rect = common.extend_down(free, obstacles, fpage.rect)
        common.place_text_block(ctx, fpage, udm_page, block, rect)
