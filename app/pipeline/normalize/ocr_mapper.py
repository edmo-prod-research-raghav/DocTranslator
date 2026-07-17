"""Phase 2 -- Textract OcrPage -> UDM Blocks (Section 4.4-4.6).

This is the seam between the provider-neutral OCR layer (app/services/ocr, which
knows nothing about the UDM) and the document model. It turns one analyzed page
into UDM Blocks in reading order. It lives in pipeline/, NOT services/, exactly
so the service seam stays UDM-free.

What Textract gives us, and how it maps:

  * READING ORDER COMES FREE. With LAYOUT enabled, the PAGE block's CHILD
    relationship lists the LAYOUT regions ALREADY in reading order (multi-column
    handled), so we walk that list rather than re-sorting geometrically.

  * TYPE MAPPING (Section 4.4): LAYOUT_TITLE/SECTION_HEADER -> HEADING,
    LAYOUT_TEXT/KEY_VALUE -> PARAGRAPH, LAYOUT_LIST -> LIST, LAYOUT_HEADER/
    FOOTER -> HEADER/FOOTER, LAYOUT_PAGE_NUMBER -> FOOTER(critical),
    LAYOUT_FIGURE -> IMAGE(protected), SIGNATURE -> SIGNATURE(protected,
    critical), TABLE+CELL+MERGED_CELL -> TABLE(critical). A LAYOUT_TABLE region
    is dropped and matched to a real TABLE by IoU, transplanting the table into
    the right reading position; an unmatched LAYOUT_TABLE is demoted to
    PARAGRAPH so its text is never lost.

  * COMPLETENESS SWEEP: any LINE not reachable from a LAYOUT parent (LAYOUT drops
    ~1-3% on messy scans) is emitted as a synthetic PARAGRAPH, sorted by (y,x)
    and appended -- silently losing text is not an option.

  * TYPOGRAPHY (Section 4.6): Textract reports NO fonts, so on a scanned page we
    derive font size geometrically from the MEDIAN word-box height (median, not
    mean -- a comma or a cap skews a mean), clamped at the source (>=6pt,
    <=8% of page height) so a phantom border-glyph cannot inject a 188pt font.
    Colour is sampled from the raster's darkest decile inside the region when a
    sampler is supplied (recovers red stamps / blue headings); else #000000.
    A region that is >50% HANDWRITING is marked critical and gets a verbatim
    Entity, because a handwritten value is a name or a date.

Geometry always goes through app.services.ocr.to_absolute_bbox (the one DPI-safe
conversion) and is then clamped to the page, mirroring the PDF normalizers.
"""

import statistics
import uuid
from collections.abc import Callable

from app.models.udm import (
    Block,
    BlockType,
    BoundingBox,
    Entity,
    Table,
    TableCell,
    Typography,
)
from app.services.ocr import OcrBlock, OcrGeometry, OcrPage, to_absolute_bbox

# Word-box height -> font size. Textract includes ascender/descender padding, so
# the visible cap/x span is a fraction of the reported box. 0.75 is the middle of
# the plan's expected 0.70-0.80; CALIBRATE against a native PDF of known sizes
# rendered at 200 DPI and Textract'd before trusting it at volume (Section 4.6).
_CALIBRATION_RATIO = 0.75

_MIN_FONT_PT = 6.0
_MAX_FONT_RATIO = 0.08  # of page height -- a backstop against a broken box, not a style
_DEFAULT_FONT_FAMILY = "Helvetica"
_DEFAULT_COLOR_HEX = "#000000"
_DEFAULT_SCRIPT = "latin"  # V2 is Latin-only (the 6 Textract languages)

_HANDWRITING_RATIO = 0.5  # >this share of HANDWRITING words -> critical + verbatim
_MIN_IOU_MATCH = 0.10  # LAYOUT_TABLE must overlap a TABLE at least this much to match

# A LINE belongs to a table when at least this fraction of ITS OWN area falls
# inside the (dilated) table box -- overlap, not strict containment, because
# Textract boxes spill a few points on real scans. Mirrors pdf_native's
# _TABLE_OVERLAP_THRESHOLD for the same problem on the native path.
_TABLE_LINE_OVERLAP = 0.5
_TABLE_DILATION_PT = 3.0

# LAYOUT region type -> (UDM type, hierarchy level, is_bold, is_critical).
# LAYOUT_FIGURE and LAYOUT_TABLE are handled specially (protected image / IoU
# match) and are deliberately absent here.
_LAYOUT_MAP: dict[str, tuple[BlockType, int, bool, bool]] = {
    "LAYOUT_TITLE": (BlockType.HEADING, 1, True, False),
    "LAYOUT_SECTION_HEADER": (BlockType.HEADING, 2, True, False),
    "LAYOUT_TEXT": (BlockType.PARAGRAPH, 0, False, False),
    "LAYOUT_LIST": (BlockType.LIST, 0, False, False),
    "LAYOUT_HEADER": (BlockType.HEADER, 0, False, False),
    "LAYOUT_FOOTER": (BlockType.FOOTER, 0, False, False),
    "LAYOUT_PAGE_NUMBER": (BlockType.FOOTER, 0, False, True),
    "LAYOUT_KEY_VALUE": (BlockType.PARAGRAPH, 0, False, False),
}
_LAYOUT_TABLE_TYPE = "LAYOUT_TABLE"
_LAYOUT_FIGURE_TYPE = "LAYOUT_FIGURE"
_ALL_LAYOUT_TYPES = set(_LAYOUT_MAP) | {_LAYOUT_TABLE_TYPE, _LAYOUT_FIGURE_TYPE}

_ColorSampler = Callable[[tuple[float, float, float, float]], str]


def map_ocr_page(
    ocr_page: OcrPage,
    *,
    calibration_ratio: float = _CALIBRATION_RATIO,
    color_sampler: _ColorSampler | None = None,
) -> list[Block]:
    """Map one analyzed page to UDM Blocks IN READING ORDER.

    `reading_order` is set locally (0..n within the page); the normalizer that
    assembles a multi-page document renumbers it globally. `color_sampler`, when
    given, maps an absolute bbox to a hex colour (see pdf_textract.py)."""
    ctx = _Ctx(
        page_index=ocr_page.page_index,
        page_width=ocr_page.page_width_pt,
        page_height=ocr_page.page_height_pt,
        by_id=ocr_page.by_id(),
        calibration_ratio=calibration_ratio,
        color_sampler=color_sampler,
        consumed_lines=set(),
    )

    # 1. Build every real TABLE up front, so a LAYOUT_TABLE can be matched to one.
    tables = [(tb, _build_table(tb, ctx)) for tb in ocr_page.blocks if tb.block_type == "TABLE"]

    # 1b. Pre-consume every LINE that substantially overlaps a real TABLE: its
    #     text already lives in that table's cells (CELL -> WORD). Without this,
    #     the same words are emitted TWICE -- once as cell text and once as a
    #     paragraph (via a LAYOUT region or the completeness sweep) -- and the
    #     renderer draws a paragraph on top of the table grid.
    #
    #     Membership is BY AREA OVERLAP against a slightly DILATED table box,
    #     not strict containment: Textract boxes are imperfect, and a cell line
    #     whose box spills a few points past the table edge is still the
    #     table's line. A title/footer line sitting mostly OUTSIDE stays
    #     unconsumed and is emitted as a paragraph (Section 4.4).
    table_boxes = [
        (
            tb_block.bbox.x0 - _TABLE_DILATION_PT,
            tb_block.bbox.y0 - _TABLE_DILATION_PT,
            tb_block.bbox.x1 + _TABLE_DILATION_PT,
            tb_block.bbox.y1 + _TABLE_DILATION_PT,
        )
        for _, tb_block in tables
    ]
    if table_boxes:
        for line in ocr_page.blocks:
            if line.block_type != "LINE":
                continue
            line_box = _abs(line, ctx)
            if any(_overlap_frac(line_box, tb) >= _TABLE_LINE_OVERLAP for tb in table_boxes):
                ctx.consumed_lines.add(line.id)

    # 2. Reading-order LAYOUT ids (from the PAGE's children; document order as a
    #    fallback if LAYOUT children are not exposed there).
    layout_ids = _reading_order_layout_ids(ocr_page, ctx.by_id)

    # 3. Match each LAYOUT_TABLE to its best-IoU real TABLE.
    matched_table: dict[str, Block] = {}
    used_tables: set[int] = set()
    for layout_id in layout_ids:
        region = ctx.by_id.get(layout_id)
        if region is None or region.block_type != _LAYOUT_TABLE_TYPE:
            continue
        best = _best_iou_table(region, tables, ctx)
        if best is not None and id(best) not in used_tables:
            matched_table[layout_id] = best
            used_tables.add(id(best))

    blocks: list[Block] = []

    # 4. Walk the layout in reading order.
    for layout_id in layout_ids:
        region = ctx.by_id.get(layout_id)
        if region is None:
            continue

        if region.block_type == _LAYOUT_TABLE_TYPE:
            table_block = matched_table.get(layout_id)
            if table_block is not None:
                blocks.append(table_block)
                # The region's lines INSIDE the grid were pre-consumed (their
                # text lives in the cells). Lines the region holds OUTSIDE the
                # grid are the table's title/footer (Section 4.4: TABLE_TITLE /
                # TABLE_FOOTER map to PARAGRAPH -- their geometry sits outside
                # the TABLE bbox, so they cannot be cells). Emit each as its
                # own paragraph, here, so it keeps its reading position.
                for caption in _unconsumed_region_lines(region, ctx):
                    ctx.consumed_lines.add(caption.id)
                    if (caption.text or "").strip():
                        blocks.append(
                            _text_block(caption, BlockType.PARAGRAPH, caption.text or "", 0, False, False, ctx)
                        )
            else:
                # No real TABLE overlaps it -- demote to a paragraph rather than
                # drop the text it holds.
                text = _region_text(region, ctx)
                if text.strip():
                    blocks.append(_text_block(region, BlockType.PARAGRAPH, text, 0, False, False, ctx))
            continue

        if region.block_type == _LAYOUT_FIGURE_TYPE:
            # A figure's pixels are PROTECTED -- never redacted, never covered.
            # Its LINE children (text Textract read INSIDE the artwork) must be
            # consumed WITHOUT being emitted: an emitted block would make the
            # renderer redact/cover a rect inside the very artwork the figure
            # block exists to preserve.
            for line_id in region.child_ids():
                child = ctx.by_id.get(line_id)
                if child is not None and child.block_type == "LINE":
                    ctx.consumed_lines.add(line_id)
            blocks.append(_protected_block(region, BlockType.IMAGE, is_critical=False, ctx=ctx))
            continue

        mapping = _LAYOUT_MAP.get(region.block_type)
        if mapping is None:
            continue  # an unknown/irrelevant LAYOUT type
        udm_type, level, is_bold, is_critical = mapping
        text = _region_text(region, ctx)
        if not text.strip():
            continue
        blocks.append(_text_block(region, udm_type, text, level, is_bold, is_critical, ctx))

    # 5. Any real TABLE that no LAYOUT_TABLE claimed -- append it (rare; usually
    #    every table has a LAYOUT_TABLE giving it a reading position).
    for _, table_block in tables:
        if id(table_block) not in used_tables:
            blocks.append(table_block)

    # 6. Signatures -- their own block type, not part of the LAYOUT flow. Appended
    #    in position order; they are protected, so exact reading order matters less.
    signatures = [b for b in ocr_page.blocks if b.block_type == "SIGNATURE"]
    for sig in sorted(signatures, key=lambda b: _pos(b, ctx)):
        blocks.append(_protected_block(sig, BlockType.SIGNATURE, is_critical=True, ctx=ctx))

    # 7. Completeness sweep: LINEs never consumed by a region or a table.
    orphans = [
        b
        for b in ocr_page.blocks
        if b.block_type == "LINE" and b.id not in ctx.consumed_lines and (b.text or "").strip()
    ]
    for line in sorted(orphans, key=lambda b: _pos(b, ctx)):
        blocks.append(_text_block(line, BlockType.PARAGRAPH, line.text or "", 0, False, False, ctx))

    for order, block in enumerate(blocks):
        block.reading_order = order
    return blocks


# --- context -----------------------------------------------------------


class _Ctx:
    """Everything the per-block helpers need, so their signatures stay short."""

    __slots__ = (
        "page_index", "page_width", "page_height", "by_id",
        "calibration_ratio", "color_sampler", "consumed_lines",
    )

    def __init__(self, page_index, page_width, page_height, by_id, calibration_ratio, color_sampler, consumed_lines):
        self.page_index = page_index
        self.page_width = page_width
        self.page_height = page_height
        self.by_id = by_id
        self.calibration_ratio = calibration_ratio
        self.color_sampler = color_sampler
        self.consumed_lines = consumed_lines


# --- geometry ----------------------------------------------------------


def _abs(block: OcrBlock, ctx: _Ctx) -> tuple[float, float, float, float]:
    if block.geometry is None:
        return _clamp(0.0, 0.0, 0.1, 0.1, ctx.page_width, ctx.page_height)
    x0, y0, x1, y1 = to_absolute_bbox(block.geometry, ctx.page_width, ctx.page_height)
    return _clamp(x0, y0, x1, y1, ctx.page_width, ctx.page_height)


def _pos(block: OcrBlock, ctx: _Ctx) -> tuple[float, float]:
    box = _abs(block, ctx)
    return (box[1], box[0])  # (y0, x0)


def _overlap_frac(inner: tuple, outer: tuple) -> float:
    """Fraction of `inner`'s area that falls inside `outer`."""
    ix0, iy0 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix1, iy1 = min(inner[2], outer[2]), min(inner[3], outer[3])
    overlap = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area = max(0.0, inner[2] - inner[0]) * max(0.0, inner[3] - inner[1])
    return overlap / area if area > 0 else 0.0


def _clamp(x0, y0, x1, y1, pw, ph) -> tuple[float, float, float, float]:
    x0 = max(0.0, min(x0, pw))
    x1 = max(0.0, min(x1, pw))
    y0 = max(0.0, min(y0, ph))
    y1 = max(0.0, min(y1, ph))
    if x1 - x0 < 0.1:
        x0 = max(0.0, min(x0, pw - 0.1))
        x1 = x0 + 0.1
    if y1 - y0 < 0.1:
        y0 = max(0.0, min(y0, ph - 0.1))
        y1 = y0 + 0.1
    return (x0, y0, x1, y1)


def _clamp_inside(cell: tuple, table: tuple) -> tuple[float, float, float, float]:
    """Keep a cell strictly inside its table bbox (UDM invariant, udm.py:189)."""
    cx0, cy0, cx1, cy1 = cell
    tx0, ty0, tx1, ty1 = table
    x0 = max(cx0, tx0)
    y0 = max(cy0, ty0)
    x1 = min(cx1, tx1)
    y1 = min(cy1, ty1)
    if x1 - x0 < 0.1:
        x0 = max(tx0, min(x0, tx1 - 0.1))
        x1 = x0 + 0.1
    if y1 - y0 < 0.1:
        y0 = max(ty0, min(y0, ty1 - 0.1))
        y1 = y0 + 0.1
    return (x0, y0, x1, y1)


def _iou(a: tuple, b: tuple) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _best_iou_table(region: OcrBlock, tables: list[tuple[OcrBlock, Block]], ctx: _Ctx) -> Block | None:
    region_box = _abs(region, ctx)
    best: Block | None = None
    best_iou = _MIN_IOU_MATCH
    for _, table_block in tables:
        table_box = (table_block.bbox.x0, table_block.bbox.y0, table_block.bbox.x1, table_block.bbox.y1)
        score = _iou(region_box, table_box)
        if score > best_iou:
            best_iou = score
            best = table_block
    return best


# --- reading order -----------------------------------------------------


def _reading_order_layout_ids(ocr_page: OcrPage, by_id: dict[str, OcrBlock]) -> list[str]:
    """LAYOUT region ids in reading order.

    Preferred source: the PAGE block's CHILD ids that resolve to LAYOUT regions
    (Textract emits these in reading order). Fallback: LAYOUT regions in the
    order they appear in the response, which Textract also emits in reading
    order -- so a build that does not surface them under PAGE still works.
    """
    page_block = next((b for b in ocr_page.blocks if b.block_type == "PAGE"), None)
    if page_block is not None:
        ids = [cid for cid in page_block.child_ids() if _is_layout(by_id.get(cid))]
        if ids:
            return ids
    return [b.id for b in ocr_page.blocks if b.block_type in _ALL_LAYOUT_TYPES]


def _is_layout(block: OcrBlock | None) -> bool:
    return block is not None and block.block_type in _ALL_LAYOUT_TYPES


# --- text --------------------------------------------------------------


def _region_text(region: OcrBlock, ctx: _Ctx) -> str:
    """Join the LINE text under a LAYOUT region, marking those lines consumed so
    the completeness sweep does not re-emit them.

    A line ALREADY consumed is skipped: it either belongs to a real TABLE (its
    text lives in the cells -- emitting it again would draw a paragraph over the
    grid) or was claimed by an earlier region (regions can share a line on messy
    scans; first in reading order wins)."""
    parts: list[str] = []
    for child_id in region.child_ids():
        child = ctx.by_id.get(child_id)
        if child is None:
            continue
        if child.block_type == "LINE" and child_id not in ctx.consumed_lines:
            ctx.consumed_lines.add(child_id)
            if child.text:
                parts.append(child.text)
    return "\n".join(parts)


def _unconsumed_region_lines(region: OcrBlock, ctx: _Ctx) -> list[OcrBlock]:
    """The region's LINE children not yet consumed -- for a matched LAYOUT_TABLE
    these are exactly the lines OUTSIDE the table grid (titles/footers), because
    the in-grid ones were pre-consumed against the TABLE bbox."""
    lines: list[OcrBlock] = []
    for child_id in region.child_ids():
        child = ctx.by_id.get(child_id)
        if child is not None and child.block_type == "LINE" and child_id not in ctx.consumed_lines:
            lines.append(child)
    return lines


def _cell_text(cell: OcrBlock, ctx: _Ctx) -> str:
    """A cell's text: WORDs verbatim, SELECTION_ELEMENTs as [X]/[ ] (NOT the
    Unicode ballot boxes, which Noto lacks and Phase 8's tofu check would fire
    on), and, for a MERGED_CELL, the text of its constituent CELLs."""
    parts: list[str] = []
    for child_id in cell.child_ids():
        child = ctx.by_id.get(child_id)
        if child is None:
            continue
        if child.block_type == "WORD":
            if child.text:
                parts.append(child.text)
        elif child.block_type == "SELECTION_ELEMENT":
            parts.append("[X]" if child.selection_status == "SELECTED" else "[ ]")
        elif child.block_type in ("CELL", "LINE"):
            nested = _cell_text(child, ctx) if child.block_type == "CELL" else (child.text or "")
            if nested:
                parts.append(nested)
    return " ".join(p for p in parts if p).strip()


# --- typography --------------------------------------------------------


def _font_size(region: OcrBlock, ctx: _Ctx) -> float:
    """Median WORD-box height * calibration ratio, clamped at the source."""
    heights: list[float] = []
    for line_id in region.child_ids():
        line = ctx.by_id.get(line_id)
        if line is None or line.block_type != "LINE":
            continue
        for word_id in line.child_ids():
            word = ctx.by_id.get(word_id)
            if word is not None and word.block_type == "WORD" and word.geometry is not None:
                heights.append(word.geometry.height * ctx.page_height)

    if heights:
        raw = statistics.median(heights) * ctx.calibration_ratio
    elif region.geometry is not None:
        raw = region.geometry.height * ctx.page_height  # single-line region, no words
    else:
        raw = _MIN_FONT_PT
    ceiling = max(ctx.page_height * _MAX_FONT_RATIO, _MIN_FONT_PT)
    return max(_MIN_FONT_PT, min(raw, ceiling))


def _is_handwriting(region: OcrBlock, ctx: _Ctx) -> bool:
    total = 0
    handwriting = 0
    for line_id in region.child_ids():
        line = ctx.by_id.get(line_id)
        if line is None or line.block_type != "LINE":
            continue
        for word_id in line.child_ids():
            word = ctx.by_id.get(word_id)
            if word is not None and word.block_type == "WORD":
                total += 1
                if word.text_type == "HANDWRITING":
                    handwriting += 1
    return total > 0 and (handwriting / total) > _HANDWRITING_RATIO


# --- block builders ----------------------------------------------------


def _text_block(
    region: OcrBlock,
    udm_type: BlockType,
    text: str,
    level: int,
    is_bold: bool,
    is_critical: bool,
    ctx: _Ctx,
) -> Block:
    box = _abs(region, ctx)
    color = ctx.color_sampler(box) if ctx.color_sampler is not None else _DEFAULT_COLOR_HEX
    typography = Typography(
        font_family=_DEFAULT_FONT_FAMILY,
        font_size=_font_size(region, ctx),
        is_bold=is_bold,
        is_italic=False,
        color_hex=color,
        script=_DEFAULT_SCRIPT,
    )
    entities: list[Entity] = []
    if _is_handwriting(region, ctx):
        # A handwritten value is a name or a date: freeze the shrink budget and
        # protect it from translation.
        is_critical = True
        entities = [Entity(type="HANDWRITING", original_value=text, preserve_verbatim=True)]

    return Block(
        id=str(uuid.uuid4()),
        type=udm_type,
        bbox=_bbox(box, ctx.page_index),
        typography=typography,
        reading_order=0,
        hierarchy_level=level,
        is_critical=is_critical,
        text=text,
        entities=entities,
    )


def _protected_block(region: OcrBlock, udm_type: BlockType, is_critical: bool, ctx: _Ctx) -> Block:
    """A FIGURE or SIGNATURE: original pixels, never redacted/covered/moved."""
    return Block(
        id=str(uuid.uuid4()),
        type=udm_type,
        bbox=_bbox(_abs(region, ctx), ctx.page_index),
        reading_order=0,
        hierarchy_level=0,
        is_critical=is_critical,
        protected=True,
    )


def _build_table(table: OcrBlock, ctx: _Ctx) -> Block:
    """A TABLE block: merged cells emitted with their spans, their constituent
    CELLs dropped (invariant 1: no two cells share a row/col), every cell clamped
    inside the table bbox (invariant 2)."""
    table_box = _abs(table, ctx)
    table_bbox = _bbox(table_box, ctx.page_index)

    merged = [ctx.by_id[c] for c in table.child_ids() if _typed(ctx, c, "MERGED_CELL")]
    plain = [ctx.by_id[c] for c in table.child_ids() if _typed(ctx, c, "CELL")]

    consumed: set[str] = set()
    for m in merged:
        consumed.update(m.child_ids())

    cells: list[TableCell] = []
    for source in (*merged, *plain):
        if source.block_type == "CELL" and source.id in consumed:
            continue  # a constituent of a merged cell -- dropped
        row = (source.row_index or 1) - 1  # Textract is 1-based; UDM 0-based
        col = (source.column_index or 1) - 1
        cell_box = _clamp_inside(_abs(source, ctx), table_box)
        cells.append(
            TableCell(
                row=max(0, row),
                col=max(0, col),
                row_span=max(1, source.row_span or 1),
                col_span=max(1, source.column_span or 1),
                text=_cell_text(source, ctx),
                bbox=_bbox(cell_box, ctx.page_index),
            )
        )

    return Block(
        id=str(uuid.uuid4()),
        type=BlockType.TABLE,
        bbox=table_bbox,
        reading_order=0,
        hierarchy_level=0,
        is_critical=True,
        table=Table(bbox=table_bbox, cells=cells),
    )


def _typed(ctx: _Ctx, block_id: str, block_type: str) -> bool:
    block = ctx.by_id.get(block_id)
    return block is not None and block.block_type == block_type


def _bbox(box: tuple[float, float, float, float], page_index: int) -> BoundingBox:
    return BoundingBox(page_index=page_index, x0=box[0], y0=box[1], x1=box[2], y1=box[3])
