"""Shared geometry and the fit-in-place text engine (section 5.5).

Both page paths (native redact-then-insert, scanned cover-then-insert) reduce
to the same final act: draw a block's translated text into a rectangle on the
ORIGINAL page. This module owns that act, and the three degrees of freedom the
V2 layout contract allows -- in order, cheapest first:

  (1) EXTEND into provably-empty space. Per page we build an OCCUPANCY MAP (the
      union of every block's origin, every vector drawing, every image). A
      text block may grow its BOTTOM edge down to the nearest obstacle beneath
      it, minus a guard. This has NO cascade: each block's growth is bounded by
      its own local obstacle, so nothing is ever pushed down and no hole is
      ever opened. This is where most of the budget lives.

  (2) FONT SCALE. `insert_htmlbox(scale_low=s_min)` shrinks the text (uniformly,
      width AND leading) until it fits, and reports the scale it settled on.
      Area scales as s^2, so an s_min of 0.78 absorbs a 64% expansion in place
      -- and DocFlow translates INTO English, which usually CONTRACTS. So most
      blocks never leave freedom (1).

  (3) CONTINUATION. Only when (1) and (2) both fail. A TEXT block is split: as
      many lines as fit at s_min stay in the origin box, the remainder flows
      onto APPENDED pages, prefixed "(continued from page N)". A TABLE CELL is
      never split and never moved -- the grid ruling it is immovable vector art
      on the original page -- so it shrinks to 0.60 and, failing that, CLIPS
      and is marked degraded. There is no honest alternative.

Blocks are NEVER moved by the PIPELINE and never repaged (section 5.5): an
automatic move leaves a redacted hole or a painted scar mid-document, and
divorces a form value from the ruling line it sat on. That is why V1's
cascading reflow is not ported. The one actor allowed to move a block is the
HUMAN RESULT EDITOR: it updates `bbox` (where the translation is drawn) while
`origin` keeps marking the source rect to erase -- so a user move means
"erase the source there, draw the translation here", deliberately.
"""

from dataclasses import dataclass, field
from pathlib import Path

import fitz
from loguru import logger

from app.models.udm import Block, BlockType, Page
from app.pipeline.render_inplace import fonts, html

_DEFAULT_FONT_SIZE = 10.0
_DEFAULT_LEADING_RATIO = 1.2

# Whitespace-extension guard: never grow to within this of the obstacle below.
_EXTEND_GUARD_PT = 2.0

# Continuation-page margin.
_CONT_MARGIN_PT = 54.0

# s_min by block class (section 5.5).
_S_MIN_CRITICAL = 0.90
_S_MIN_BODY = 0.78
_S_MIN_CELL = 0.60

_CELL_PADDING_PT = 2.0

# --- scanned-table grid reconstruction (section 5.5) -----------------------
# A scanned page's table grid is RASTER pixels, not vector art: covering the
# source text (background.cover_rect) paints over the ruling too, and nothing
# redraws it -- so the table renders as loose floating text. We rebuild the grid
# by stroking, over the sampled cover, ONLY the cell edges the ORIGINAL raster
# actually ruled (detected against the pristine page raster). This keeps a
# genuinely borderless "table" (a key-value layout the OCR classed as a table)
# borderless, and reproduces a partially-ruled table faithfully.
_GRID_DARK = 170          # mean-gray (0-255) at/below which a pixel is "ink"
_GRID_RULE_COVER = 0.55   # fraction of an edge that must be inked to count as a rule
_GRID_SEARCH_PT = 3.5     # ± offset (pt) searched for the rule near an OCR edge
_GRID_SNAP_PT = 2.5       # cluster tolerance (pt) collapsing near-coincident edges
_GRID_MIN_EDGES = 2       # fewer ruled edges than this -> treat the table as borderless
_GRID_LINE_WIDTH_PT = 0.6
_GRID_LINE_COLOR = (0.10, 0.10, 0.10)  # near-black default when no colour is sampled


@dataclass
class RenderContext:
    """Everything the placement engine needs that outlives a single block: the
    open document (so continuation pages can be appended), and the font Archive
    and CSS shared by every `insert_htmlbox` call.

    `pending_continuations` is the crucial detail: appending a page with
    `new_page` INVALIDATES every existing fitz.Page handle (MuPDF reloads the
    page tree), which would leave the source page we are mid-way through
    editing as a dangling reference. So continuation spills are QUEUED here
    during the page loop and materialized once, by `flush_continuations`, after
    every source page has been fully edited and no live handle remains.
    """

    fdoc: fitz.Document
    archive: fitz.Archive
    css: str
    dpi: int
    # Where the job's image assets live -- user-inserted image blocks name a
    # file here via `image_asset_id` (draw_inserted_image reads it).
    asset_dir: str = ""
    continuation_page_numbers: list[int] = field(default_factory=list)
    pending_continuations: list[dict] = field(default_factory=list)

    def new_continuation_page(self, width: float, height: float) -> fitz.Page:
        page = self.fdoc.new_page(-1, width=width, height=height)
        self.continuation_page_numbers.append(page.number)
        return page


def is_protected(block: Block) -> bool:
    """A block whose ORIGINAL pixels/vectors must survive verbatim: an explicit
    protected flag, or any image/signature. Its region is never redacted, never
    covered, never redrawn -- the original art is the point of the SIGNATURES
    feature, and an image's pixels are already on the page."""
    return block.protected or block.type in (BlockType.IMAGE, BlockType.SIGNATURE)


def rect_of(bbox) -> fitz.Rect:
    return fitz.Rect(bbox.x0, bbox.y0, bbox.x1, bbox.y1)


def origin_rect(block: Block) -> fitz.Rect:
    """Where the SOURCE text sat -- the rect to redact/cover. Falls back to
    `bbox` for a V1 UDM the layout phase never split origin from bbox in."""
    return rect_of(block.origin or block.bbox)


def place_rect(block: Block) -> fitz.Rect:
    """Where the TRANSLATION goes: `bbox`.

    For everything the pipeline produces this is identical to the source rect
    -- Phase 2 stamps `origin` as a copy of `bbox` and the in-place path skips
    V1's layout, so the two never diverge on their own. They diverge only when
    the HUMAN RESULT EDITOR moves a block: the editor updates `bbox` and never
    touches `origin`, so `origin_rect` keeps erasing the source location while
    the translation lands where the user put it."""
    return rect_of(block.bbox)


# Two rects closer than this on every edge are "the same place" -- float noise
# from JSON round-trips must not make an untouched block look user-moved.
_POSITION_EPSILON_PT = 0.01


def _same_rect(a: fitz.Rect, b: fitz.Rect) -> bool:
    return (
        abs(a.x0 - b.x0) <= _POSITION_EPSILON_PT
        and abs(a.y0 - b.y0) <= _POSITION_EPSILON_PT
        and abs(a.x1 - b.x1) <= _POSITION_EPSILON_PT
        and abs(a.y1 - b.y1) <= _POSITION_EPSILON_PT
    )


def is_user_positioned(block: Block) -> bool:
    """Placed by the human result editor rather than by the pipeline: either
    inserted outright, or moved (bbox no longer matches the stamped origin).

    The fit heuristics -- whitespace extension, the wrap-around/figure-overlap
    juggling -- are BYPASSED for these blocks: they were built to keep an
    AUTOMATIC placement honest, and a deliberate human placement IS the layout
    decision. Auto-shrink to s_min and continuation spill still apply."""
    if block.inserted:
        return True
    if block.origin is None:
        return False  # a pure V1 UDM: origin was never stamped, nothing moved
    return not _same_rect(rect_of(block.origin), rect_of(block.bbox))


def draw_inserted_image(ctx: RenderContext, fpage: fitz.Page, block: Block) -> None:
    """Draw a user-inserted IMAGE block at its bbox.

    The in-place model never draws pipeline images (their pixels are already
    on the source page); an INSERTED image is the one kind of new pixels the
    renderer adds. Failure is surfaced as `degraded` rather than raised -- one
    missing asset must not take the whole re-render down."""
    try:
        if not block.image_asset_id:
            raise ValueError("inserted image block has no image_asset_id")
        asset = Path(ctx.asset_dir) / block.image_asset_id
        if not asset.is_file():
            raise FileNotFoundError(str(asset))
        fpage.insert_image(rect_of(block.bbox), filename=str(asset), keep_proportion=True)
    except Exception as exc:
        block.degraded = f"inserted image could not be drawn: {exc}"
        logger.warning(f"block {block.id}: {block.degraded}")


def font_size_of(block: Block) -> float:
    if block.typography and block.typography.font_size > 0:
        return block.typography.font_size
    return _DEFAULT_FONT_SIZE


def leading_of(block: Block) -> float:
    if block.typography and block.typography.leading:
        return block.typography.leading
    return font_size_of(block) * _DEFAULT_LEADING_RATIO


def s_min_for(block: Block) -> float:
    if block.protected:
        return 1.0
    if block.is_critical:
        return _S_MIN_CRITICAL
    return _S_MIN_BODY


# A block whose rect is at least this covered by protected figures is treated
# as genuinely ON the artwork (a caption printed over a photo), not merely
# wrapping around it. Below the threshold the block's text physically lives in
# the L-shaped free region beside/around the figure -- Textract groups wrapped
# lines into ONE region whose rectangular bbox must span the figure too, so a
# mere intersects() test misreads every wrap-around layout as text-on-photo.
ON_FIGURE_FRACTION = 0.5

# Sub-rectangles thinner than this (in points) are dropped from placement
# candidates -- no line of text fits in them. Cover pieces keep a smaller floor
# so ghost fringes right at a figure's edge are still painted over.
_MIN_PLACE_DIM_PT = 12.0
_MIN_COVER_DIM_PT = 1.0


def subtract_rects(rect: fitz.Rect, holes: list[fitz.Rect], min_dim: float = _MIN_COVER_DIM_PT) -> list[fitz.Rect]:
    """`rect` minus every rect in `holes`, as a list of DISJOINT sub-rects.

    Guillotine split: each hole cuts a piece into up to four slabs (above,
    below, left, right of the hole's intersection). Pieces stay disjoint by
    construction, so their summed area IS the free area -- which is what makes
    `figure_overlap_fraction` exact. Slivers thinner than `min_dim` on either
    side are dropped."""
    pieces = [fitz.Rect(rect)]
    for hole in holes:
        next_pieces: list[fitz.Rect] = []
        for piece in pieces:
            ix0, iy0 = max(piece.x0, hole.x0), max(piece.y0, hole.y0)
            ix1, iy1 = min(piece.x1, hole.x1), min(piece.y1, hole.y1)
            if ix0 >= ix1 or iy0 >= iy1:  # no overlap
                next_pieces.append(piece)
                continue
            candidates = (
                fitz.Rect(piece.x0, piece.y0, piece.x1, iy0),  # above the hole
                fitz.Rect(piece.x0, iy1, piece.x1, piece.y1),  # below the hole
                fitz.Rect(piece.x0, iy0, ix0, iy1),            # left of the hole
                fitz.Rect(ix1, iy0, piece.x1, iy1),            # right of the hole
            )
            next_pieces.extend(c for c in candidates if c.width >= min_dim and c.height >= min_dim)
        pieces = next_pieces
    return pieces


def figure_overlap_fraction(rect: fitz.Rect, figures: list[fitz.Rect]) -> float:
    """Fraction of `rect`'s area covered by `figures` (0.0 when clear of them).
    Overlapping figures are not double-counted -- the free pieces are disjoint."""
    area = rect.width * rect.height
    if area <= 0:
        return 0.0
    free = sum(p.width * p.height for p in subtract_rects(rect, figures))
    return max(0.0, min(1.0, 1.0 - free / area))


def largest_free_rect(rect: fitz.Rect, figures: list[fitz.Rect]) -> fitz.Rect | None:
    """The biggest sub-rect of `rect` clear of every figure, or None if nothing
    a text line could live in remains. This is where a wrap-around block's
    translation goes: the text physically sat in the free region, so that is
    where it is drawn back."""
    pieces = subtract_rects(rect, figures, min_dim=_MIN_PLACE_DIM_PT)
    if not pieces:
        return None
    return max(pieces, key=lambda p: p.width * p.height)


def occupancy(fpage: fitz.Page, udm_page: Page) -> list[fitz.Rect]:
    """Every rectangle a growing block must not overrun: source block origins,
    editor-moved placements (bbox where it differs from origin), vector
    drawings, and embedded images. Its complement is provably empty."""
    rects: list[fitz.Rect] = []
    for b in udm_page.blocks:
        o = origin_rect(b)
        rects.append(o)
        p = rect_of(b.bbox)
        if not _same_rect(o, p):
            # The block was moved/inserted by the editor: its NEW position is
            # occupied too, or another block's extend_down would grow into it.
            rects.append(p)
    try:
        for drawing in fpage.get_drawings():
            r = fitz.Rect(drawing["rect"])
            if not r.is_empty:
                rects.append(r)
    except Exception:  # get_drawings is best-effort context, never fatal
        pass
    try:
        for img in fpage.get_images(full=True):
            rects.extend(fpage.get_image_rects(img[0]))
    except Exception:
        pass
    return rects


def extend_down(rect: fitz.Rect, obstacles: list[fitz.Rect], page_rect: fitz.Rect) -> fitz.Rect:
    """Grow `rect`'s bottom edge into empty space below it (freedom 1).

    An obstacle counts only if it starts at or below the box and its x-range
    overlaps -- so a block in the left column is not blocked by one in the
    right. The box's own origin rect (which starts above its own bottom) is
    naturally excluded.
    """
    bottom = page_rect.y1
    for o in obstacles:
        if o.y0 < rect.y1 - 0.5:
            continue  # not strictly below
        if o.x1 <= rect.x0 + 0.5 or o.x0 >= rect.x1 - 0.5:
            continue  # no horizontal overlap
        bottom = min(bottom, o.y0)
    new_y1 = max(rect.y1, bottom - _EXTEND_GUARD_PT)
    return fitz.Rect(rect.x0, rect.y0, rect.x1, new_y1)


def insert_html(ctx: RenderContext, fpage: fitz.Page, rect: fitz.Rect, fragment: str, scale_low: float) -> tuple[float, float]:
    """`insert_htmlbox` with this build's return shape normalized.

    1.25.2 returns (spare, scale); other builds return a bare spare float. We
    accept both. spare >= 0 means the text fit (at the returned scale); spare
    < 0 is the unfilled height, i.e. it overflowed even at `scale_low`.
    """
    out = fpage.insert_htmlbox(rect, fragment, css=ctx.css, archive=ctx.archive, scale_low=scale_low)
    if isinstance(out, (tuple, list)):
        return float(out[0]), float(out[1])
    return float(out), 1.0


def place_text_block(ctx: RenderContext, fpage: fitz.Page, udm_page: Page, block: Block, rect: fitz.Rect) -> None:
    """Draw a text/heading/list block into `rect`, spilling to continuation
    pages if it cannot fit even at s_min (freedoms 2 then 3)."""
    text = html.text_of(block)
    if not text.strip():
        return

    missing = fonts.unsupported_chars(block.typography, text)
    if missing:
        logger.warning(
            f"block {block.id}: font cannot render {sorted(missing)[:8]} "
            "-- these glyphs will be dropped (the non-Latin gate should have caught this)"
        )

    size = font_size_of(block)
    leading = leading_of(block)
    s_min = s_min_for(block)

    # Would it fit at s_min in this rect? (routing estimate; insert_htmlbox
    # confirms the real fit)
    lines_min = fonts.wrap_line_count(text, rect.width, block.typography, size * s_min)
    needed = lines_min * leading * s_min
    if needed <= rect.height + 0.5:
        fragment = html.fragment(block, size, leading)
        spare, scale = insert_html(ctx, fpage, rect, fragment, s_min)
        block.fit_scale = round(scale, 3)
        if spare < 0:
            block.degraded = f"overflowed box even at scale {scale:.2f}"
            logger.warning(f"block {block.id}: {block.degraded}")
        return

    _flow_continuation(ctx, fpage, udm_page, block, rect, size, leading, s_min)


def _flow_continuation(
    ctx: RenderContext,
    fpage: fitz.Page,
    udm_page: Page,
    block: Block,
    rect: fitz.Rect,
    size: float,
    leading: float,
    s_min: float,
) -> None:
    """Fill the origin box at s_min, then QUEUE the remainder for a continuation
    page. The queued tail is materialized later by `flush_continuations` --
    appending a page here would invalidate the live `fpage` handle mid-render.
    Near-dead-code for the EN target (section 5.6), but the honest failure
    path, so it is real rather than a clip."""
    lines = fonts.wrap_lines(html.text_of(block), rect.width, block.typography, size * s_min)
    per_line = leading * s_min
    head_count = max(1, int(rect.height // per_line))
    head, tail = lines[:head_count], lines[head_count:]

    fragment = html.fragment(block, size, leading, text="\n".join(head))
    insert_html(ctx, fpage, rect, fragment, s_min)
    block.fit_scale = round(s_min, 3)
    block.degraded = "text too long for its box; spilled to a continuation page"
    logger.warning(f"block {block.id}: {block.degraded}")

    if not tail:
        return
    src_label = (udm_page.source_index if udm_page.source_index is not None else udm_page.index) + 1
    ctx.pending_continuations.append(
        {
            "block": block,
            "tail": tail,
            "size": size,
            "leading": leading,
            "s_min": s_min,
            "src_label": src_label,
            "width": fpage.rect.width,
            "height": fpage.rect.height,
        }
    )


def flush_continuations(ctx: RenderContext) -> None:
    """Materialize every queued continuation spill onto appended pages.

    Called once, after all source pages are edited, so the `new_page` calls
    here cannot invalidate a source-page handle still in use. Pages are
    appended at the end of the document, never interleaved (section 5.5).
    """
    for job in ctx.pending_continuations:
        block = job["block"]
        tail = list(job["tail"])
        size, leading, s_min = job["size"], job["leading"], job["s_min"]
        width, height = job["width"], job["height"]
        per_line = leading * s_min
        content = fitz.Rect(
            _CONT_MARGIN_PT, _CONT_MARGIN_PT, width - _CONT_MARGIN_PT, height - _CONT_MARGIN_PT
        )
        lines_per_page = max(1, int(content.height // per_line))
        while tail:
            cpage = ctx.new_continuation_page(width, height)
            chunk = tail[: max(1, lines_per_page - 1)]  # reserve a line for the prefix
            tail = tail[len(chunk):]
            body = f"(continued from page {job['src_label']})\n" + "\n".join(chunk)
            cfrag = html.fragment(block, size, leading, text=body)
            insert_html(ctx, cpage, content, cfrag, s_min)


def place_cell(ctx: RenderContext, fpage: fitz.Page, block: Block, text: str, cell_rect: fitz.Rect) -> None:
    """Draw one table cell. Cells never move and never spill: the vector rules
    around them are immovable, so a cell shrinks to 0.60 and, failing that,
    clips and is marked degraded (section 5.5)."""
    if not text.strip():
        return
    inner = fitz.Rect(
        cell_rect.x0 + _CELL_PADDING_PT,
        cell_rect.y0 + _CELL_PADDING_PT,
        cell_rect.x1 - _CELL_PADDING_PT,
        cell_rect.y1 - _CELL_PADDING_PT,
    )
    if inner.is_empty:
        inner = cell_rect
    size = font_size_of(block)
    leading = leading_of(block)
    fragment = html.cell_fragment(block, text, size, leading)
    spare, _ = insert_html(ctx, fpage, inner, fragment, _S_MIN_CELL)
    if spare < 0:
        note = "a table cell clipped at scale 0.60"
        block.degraded = note if not block.degraded else f"{block.degraded}; {note}"
        logger.warning(f"block {block.id}: {note}")


# --- scanned-table grid reconstruction ---------------------------------


def _cluster(values: list[float], tol: float) -> dict[float, float]:
    """Map each value to the centroid of its cluster (values within `tol` of a
    running group). Collapses the small OCR divergence between edges that are
    really the same gridline (e.g. one cell's x1 == the next cell's x0)."""
    out: dict[float, float] = {}
    for group_vals in _groups(sorted(set(values)), tol):
        centroid = sum(group_vals) / len(group_vals)
        for v in group_vals:
            out[v] = centroid
    return out


def _groups(ordered: list[float], tol: float) -> list[list[float]]:
    groups: list[list[float]] = []
    for v in ordered:
        if groups and v - groups[-1][-1] <= tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    return groups


def draw_table_grid(
    fpage: fitz.Page,
    block: Block,
    arr,
    scale: float,
    refused_cells: set[tuple[int, int]],
) -> None:
    """Redraw a SCANNED table's ruling that covering erased.

    Only for the scanned path: a native table's ruling is vector art the redact
    pass leaves alone, but a scanned table's ruling is raster pixels the cover
    pass painted over. We rebuild the grid by stroking, over the sampled cover,
    ONLY the cell edges the ORIGINAL raster actually ruled -- detected against
    `arr` (the pristine page raster; covering draws on the PAGE, never on `arr`).
    A genuinely borderless table (a key-value layout the OCR classed as a table)
    has no ruled edges and gets nothing; a partially-ruled table is reproduced
    faithfully, line for line.
    """
    if block.table is None or arr is None or scale <= 0:
        return
    try:
        import numpy as np
    except Exception:  # numpy is a hard dep of the scanned path, but never crash a render over it
        return

    # 1. Candidate edges from every NON-refused cell (a refused cell's original
    #    pixels -- borders included -- are still on the page; do not touch it).
    #    The cells tile the table, so their outer edges already ARE the table
    #    border -- no separate outer rect, which is also what makes a refused
    #    cell's border drop out cleanly. An edge is (orientation, fixed, lo, hi).
    edges: list[tuple[str, float, float, float]] = []
    for cell in block.table.cells:
        if (cell.row, cell.col) in refused_cells:
            continue
        r = rect_of(cell.bbox)
        edges.append(("h", r.y0, r.x0, r.x1))
        edges.append(("h", r.y1, r.x0, r.x1))
        edges.append(("v", r.x0, r.y0, r.y1))
        edges.append(("v", r.x1, r.y0, r.y1))
    if not edges:
        return

    # 2. Snap coordinates to shared gridlines so a wall two cells share becomes
    #    one crisp line. x-positions come from vertical `fixed` + horizontal
    #    endpoints; y-positions from horizontal `fixed` + vertical endpoints.
    xs = [e[1] for e in edges if e[0] == "v"] + [e[2] for e in edges if e[0] == "h"] + [e[3] for e in edges if e[0] == "h"]
    ys = [e[1] for e in edges if e[0] == "h"] + [e[2] for e in edges if e[0] == "v"] + [e[3] for e in edges if e[0] == "v"]
    xmap = _cluster(xs, _GRID_SNAP_PT)
    ymap = _cluster(ys, _GRID_SNAP_PT)

    # Merge collinear segments per (orientation, snapped fixed) into maximal runs,
    # so a gridline the cells split into pieces is one stroke, not many.
    spans: dict[tuple[str, float], list[tuple[float, float]]] = {}
    for orient, fixed, lo, hi in edges:
        if orient == "h":
            fixed, lo, hi = ymap[fixed], xmap[lo], xmap[hi]
        else:
            fixed, lo, hi = xmap[fixed], ymap[lo], ymap[hi]
        if hi - lo < 1.0:
            continue
        spans.setdefault((orient, round(fixed, 2)), []).append((lo, hi))

    merged: list[tuple[str, float, float, float]] = []
    for (orient, fixed), ivs in spans.items():
        ivs.sort()
        cur_lo, cur_hi = ivs[0]
        for lo, hi in ivs[1:]:
            if lo <= cur_hi + _GRID_SNAP_PT:
                cur_hi = max(cur_hi, hi)
            else:
                merged.append((orient, fixed, cur_lo, cur_hi))
                cur_lo, cur_hi = lo, hi
        merged.append((orient, fixed, cur_lo, cur_hi))

    # 3. Keep only edges the ORIGINAL raster ruled; snap each to the detected
    #    rule position and sample its colour.
    gray = arr.mean(axis=2)
    h_px, w_px = gray.shape
    search_px = max(1, int(round(_GRID_SEARCH_PT * scale)))
    far_px = max(3, int(round(2.5 * scale)))
    kept: list[tuple[str, float, float, float, tuple[float, float, float]]] = []

    for orient, fixed, lo, hi in merged:
        # Best coverage over the search window, tie-broken toward off==0 so a
        # thick/anti-aliased rule is drawn through its CENTRE, not its edge.
        best_cov, best_off = -1.0, 0
        for off in range(-search_px, search_px + 1):
            cov = _edge_ink(gray, orient, (fixed + off / scale), lo, hi, scale, w_px, h_px)
            if cov > best_cov + 1e-9 or (abs(cov - best_cov) <= 1e-9 and abs(off) < abs(best_off)):
                best_cov, best_off = cov, off
        if best_cov < _GRID_RULE_COVER:
            continue
        # Thinness guard: a real rule is a THIN dark run -- clear a few px to at
        # least ONE side. A thick dark region (a filled cell, a solid block) is
        # inked on BOTH sides; reject it so borderless dark layouts don't sprout
        # a grid. Using min() keeps a rule that hugs text on its other side.
        det = fixed + best_off / scale
        near = min(
            _edge_ink(gray, orient, det + far_px / scale, lo, hi, scale, w_px, h_px),
            _edge_ink(gray, orient, det - far_px / scale, lo, hi, scale, w_px, h_px),
        )
        if near >= _GRID_RULE_COVER:
            continue
        color = _edge_color(arr, gray, orient, det, lo, hi, scale, w_px, h_px)
        kept.append((orient, det, lo, hi, color))

    # 4. Table-level guard: too few ruled edges -> it was borderless; draw none.
    if len(kept) < _GRID_MIN_EDGES:
        return

    for orient, fixed, lo, hi, color in kept:
        if orient == "h":
            p1, p2 = fitz.Point(lo, fixed), fitz.Point(hi, fixed)
        else:
            p1, p2 = fitz.Point(fixed, lo), fitz.Point(fixed, hi)
        fpage.draw_line(p1, p2, color=color, width=_GRID_LINE_WIDTH_PT, overlay=True)


def _edge_ink(gray, orient: str, fixed: float, lo: float, hi: float, scale: float, w_px: int, h_px: int) -> float:
    """Fraction of an edge's length that is inked in a +-1px band around it."""
    f = int(round(fixed * scale))
    a = int(round(lo * scale))
    b = int(round(hi * scale))
    if orient == "h":
        y0, y1 = max(0, f - 1), min(h_px, f + 2)
        x0, x1 = max(0, a), min(w_px, b)
        if y1 <= y0 or x1 - x0 < 2:
            return 0.0
        band = gray[y0:y1, x0:x1]
        return float((band < _GRID_DARK).any(axis=0).mean())
    x0, x1 = max(0, f - 1), min(w_px, f + 2)
    y0, y1 = max(0, a), min(h_px, b)
    if x1 <= x0 or y1 - y0 < 2:
        return 0.0
    band = gray[y0:y1, x0:x1]
    return float((band < _GRID_DARK).any(axis=1).mean())


def _edge_color(arr, gray, orient: str, fixed: float, lo: float, hi: float, scale: float, w_px: int, h_px: int):
    """Median RGB (0-1) of the inked pixels along a detected rule, so a blue or
    grey rule keeps its colour; near-black default when nothing is sampled."""
    try:
        import numpy as np

        f = int(round(fixed * scale))
        a, b = int(round(lo * scale)), int(round(hi * scale))
        if orient == "h":
            y0, y1, x0, x1 = max(0, f - 1), min(h_px, f + 2), max(0, a), min(w_px, b)
        else:
            x0, x1, y0, y1 = max(0, f - 1), min(w_px, f + 2), max(0, a), min(h_px, b)
        region = arr[y0:y1, x0:x1]
        g = gray[y0:y1, x0:x1]
        ink = region[g < _GRID_DARK]
        if ink.shape[0] == 0:
            return _GRID_LINE_COLOR
        med = np.median(ink, axis=0)
        return (float(med[0] / 255), float(med[1] / 255), float(med[2] / 255))
    except Exception:
        return _GRID_LINE_COLOR
