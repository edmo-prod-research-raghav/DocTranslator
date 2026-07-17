"""Unit tests for scanned-table grid reconstruction (common.draw_table_grid).

A scanned table's ruling is raster pixels, not vector art -- covering the source
text paints over it and nothing redraws it, so the table renders as loose
floating text (observed on a real Azure job). draw_table_grid rebuilds the grid
by stroking ONLY the cell edges the ORIGINAL raster actually ruled.

These tests drive the detector directly with a synthetic raster (dpi=72 ->
scale=1, so 1pt == 1px, keeping the geometry trivial to reason about): a 2x2
table whose cell bboxes tile a region, and an `arr` in which we paint the ruling
ourselves. No PDF rasterization, no OCR, no cost.
"""

import fitz
import numpy as np

from app.models.udm import Block, BlockType, BoundingBox, Table, TableCell
from app.pipeline.render_inplace import common


def _table_block() -> Block:
    """A 2x2 table over x in [20,120], y in [20,80]; cells tile it exactly."""
    def bb(x0, y0, x1, y1):
        return BoundingBox(page_index=0, x0=x0, y0=y0, x1=x1, y1=y1)

    cells = [
        TableCell(row=0, col=0, row_span=1, col_span=1, text="a", bbox=bb(20, 20, 70, 50)),
        TableCell(row=0, col=1, row_span=1, col_span=1, text="b", bbox=bb(70, 20, 120, 50)),
        TableCell(row=1, col=0, row_span=1, col_span=1, text="c", bbox=bb(20, 50, 70, 80)),
        TableCell(row=1, col=1, row_span=1, col_span=1, text="d", bbox=bb(70, 50, 120, 80)),
    ]
    tbbox = bb(20, 20, 120, 80)
    return Block(
        id="t", type=BlockType.TABLE, bbox=tbbox, reading_order=0, hierarchy_level=0,
        table=Table(bbox=tbbox, cells=cells),
    )


def _blank_page(w=160, h=100) -> fitz.Page:
    doc = fitz.open()
    return doc.new_page(width=w, height=h)


def _white_raster(w=160, h=100) -> np.ndarray:
    return np.full((h, w, 3), 255, dtype=np.uint8)


def _paint_hline(arr, y, x0, x1):
    arr[y - 1:y + 2, x0:x1] = 10  # a 3px-thick near-black rule


def _paint_vline(arr, x, y0, y1):
    arr[y0:y1, x - 1:x + 2] = 10


def _stroke_count(page: fitz.Page) -> int:
    return sum(1 for d in page.get_drawings() if d.get("type") in ("s", "fs"))


def test_fully_ruled_table_redraws_its_grid():
    page, arr = _blank_page(), _white_raster()
    # Full grid: outer box + the shared inner cross.
    for y in (20, 50, 80):
        _paint_hline(arr, y, 20, 120)
    for x in (20, 70, 120):
        _paint_vline(arr, x, 20, 80)

    common.draw_table_grid(page, _table_block(), arr, scale=1.0, refused_cells=set())

    # 3 horizontals + 3 verticals were ruled and shared edges dedup to 6 lines.
    assert _stroke_count(page) == 6


def test_borderless_table_draws_nothing():
    """A key-value layout the OCR classed as a table has no ruling -> no strokes,
    so we never invent borders that were not there."""
    page, arr = _blank_page(), _white_raster()  # all paper, no rules
    common.draw_table_grid(page, _table_block(), arr, scale=1.0, refused_cells=set())
    assert _stroke_count(page) == 0


def test_partially_ruled_table_draws_only_real_rules():
    """The real-world case: only SOME cell boundaries are ruled (the rest are
    OCR line-grouping artifacts). Only the ruled ones are drawn."""
    page, arr = _blank_page(), _white_raster()
    # Outer box + the vertical divider are ruled; the inner HORIZONTAL split is
    # NOT (paper between the two rows).
    for y in (20, 80):
        _paint_hline(arr, y, 20, 120)
    for x in (20, 70, 120):
        _paint_vline(arr, x, 20, 80)

    common.draw_table_grid(page, _table_block(), arr, scale=1.0, refused_cells=set())

    # 2 horizontals + 3 verticals = 5 lines; the unruled inner y=50 is skipped.
    assert _stroke_count(page) == 5


def test_refused_cell_edges_are_skipped():
    """A cell left untouched under a photo keeps its original raster borders;
    draw_table_grid must not stroke that cell's edges (no double-rule, no paint
    over preserved artwork). The right column is refused, so only left-column
    ruling is drawn -- and no line reaches the refused far-right edge x=120."""
    page, arr = _blank_page(), _white_raster()
    for y in (20, 50, 80):
        _paint_hline(arr, y, 20, 120)
    for x in (20, 70, 120):
        _paint_vline(arr, x, 20, 80)

    refused = {(0, 1), (1, 1)}
    common.draw_table_grid(page, _table_block(), arr, scale=1.0, refused_cells=refused)

    xs_touched = set()
    for d in page.get_drawings():
        for it in d["items"]:
            if it[0] == "l":
                xs_touched.add(round(it[1].x)); xs_touched.add(round(it[2].x))
    # Left column ruled (x=20, x=70) but never the refused right edge x=120.
    assert 120 not in xs_touched
    assert 20 in xs_touched and 70 in xs_touched


def test_dark_fill_draws_no_internal_grid():
    """A solid dark region (inked on BOTH sides of an INTERNAL edge) is not a
    thin rule; the thinness guard rejects the internal cross so a dark block
    never sprouts a full grid. (Its outer boundary -- paper on one side -- may
    read as a border, which is faithful for a filled cell.)"""
    page = _blank_page()
    arr = _white_raster()
    arr[20:80, 20:120] = 15  # the whole table region is a solid dark block
    common.draw_table_grid(page, _table_block(), arr, scale=1.0, refused_cells=set())

    positions = set()
    for d in page.get_drawings():
        for it in d["items"]:
            if it[0] == "l":
                positions.add(("x", round(it[1].x))) if abs(it[1].x - it[2].x) < 1 else None
                positions.add(("y", round(it[1].y))) if abs(it[1].y - it[2].y) < 1 else None
    # The internal divider (x=70) and internal row split (y=50) must NOT appear.
    assert ("x", 70) not in positions
    assert ("y", 50) not in positions
    assert _stroke_count(page) < 6  # no full grid
