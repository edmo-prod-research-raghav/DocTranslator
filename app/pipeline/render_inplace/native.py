"""Native pages: REDACT the source text, then INSERT the translation (5.1).

The source page IS the canvas. We remove only the glyphs -- with
`apply_redactions(text=0, images=0, graphics=0)` -- and the letterhead, seal,
logo and ruling lines, which are images and vector line-art, are left exactly
as they were. Then the translated text is drawn back into the space the source
text vacated.

THE THREE REDACTION FLAGS ARE THE ENTIRE CONTRACT. Their DEFAULTS are
destructive: images=2 (PDF_REDACT_IMAGE_PIXELS) blanks and re-encodes every
image, graphics=1 (PDF_REDACT_LINE_ART_REMOVE_IF_COVERED) deletes covered
vectors -- i.e. the defaults destroy precisely the artwork V2 exists to keep.
So all three are passed explicitly, every call, and `originals_preserved`
(in __init__) asserts afterwards that nothing was lost. We do not take the
flags on trust; we verify them.

Two silent-loss traps handled here:
  * add_redact_annot's default fill is OPAQUE WHITE -- it would paint a white
    box over paper texture and any line-art beneath. Passed fill=None.
  * apply_redactions deletes EVERY glyph whose box intersects a redact rect,
    including a DIAGONAL watermark ("COPY") crossing the paragraphs. Diagonal
    spans are captured before redaction and re-drawn after. (Axis-aligned
    rotated text -- e.g. a vertical table header -- is deliberately NOT treated
    as a watermark: it is real content that should be translated, not
    preserved verbatim.)
"""

import math

import fitz
from loguru import logger

from app.models.udm import Block, BlockType, Page
from app.pipeline.render_inplace import common


def _redact_rects(block: Block) -> list[fitz.Rect]:
    """The rect(s) to strip glyphs from. A TABLE yields ONE RECT PER CELL, so a
    cell we chose not to translate can be skipped -- and MuPDF removes every
    glyph whose box intersects any rect, so per-cell is strictly finer-grained
    than a single table rect while covering the same ink."""
    if block.type == BlockType.TABLE and block.table is not None:
        return [common.rect_of(cell.bbox) for cell in block.table.cells]
    return [common.origin_rect(block)]


def _capture_diagonal_text(fpage: fitz.Page) -> list[dict]:
    """Spans whose writing direction is genuinely diagonal -- the signature of
    a "COPY"/"DRAFT" watermark. Captured before redaction so they can be
    redrawn after (apply_redactions would otherwise delete them silently)."""
    captured: list[dict] = []
    try:
        data = fpage.get_text("dict")
    except Exception:
        return captured
    for blk in data.get("blocks", []):
        for line in blk.get("lines", []):
            dx, dy = line.get("dir", (1.0, 0.0))
            if abs(dx) <= 0.1 or abs(dy) <= 0.1:
                continue  # axis-aligned: not a diagonal watermark
            for span in line.get("spans", []):
                text = span.get("text", "")
                if not text.strip():
                    continue
                bbox = span.get("bbox", (0, 0, 0, 0))
                captured.append(
                    {
                        "text": text,
                        "origin": span.get("origin", (bbox[0], bbox[3])),
                        "size": span.get("size", 12.0),
                        "color": span.get("color", 0),
                        "dir": (dx, dy),
                    }
                )
    return captured


def _reinsert_diagonal_text(fpage: fitz.Page, captured: list[dict]) -> None:
    """Redraw captured diagonal spans in place. Best-effort: the rotation sign
    and the substitute font (base Noto/Helvetica, since the source face is not
    recoverable) are approximate -- a watermark is furniture, and an
    approximately-placed "COPY" beats a silently deleted one. Verify the angle
    against a real watermarked sample before relying on it."""
    for wm in captured:
        try:
            dx, dy = wm["dir"]
            angle = math.degrees(math.atan2(dy, dx))
            pivot = fitz.Point(wm["origin"])
            rgb = fitz.sRGB_to_pdf(wm["color"])
            fpage.insert_text(
                pivot,
                wm["text"],
                fontsize=wm["size"],
                fontname="helv",
                color=rgb,
                morph=(pivot, fitz.Matrix(angle)),
            )
        except Exception as exc:
            logger.warning(f"could not preserve rotated text {wm['text']!r}: {exc}")


def render_native_page(ctx: common.RenderContext, fpage: fitz.Page, udm_page: Page) -> None:
    blocks = sorted(udm_page.blocks, key=lambda b: b.reading_order)

    watermarks = _capture_diagonal_text(fpage)

    for block in blocks:
        # An INSERTED block (human result editor) has no source ink -- running
        # its rect through apply_redactions would erase glyphs beneath the
        # spot the user chose, which is precisely what `inserted` forbids.
        if common.is_protected(block) or block.inserted:
            continue
        for rect in _redact_rects(block):
            # fill=None => paint NOTHING (the default is opaque white); text=None
            # => the annot draws no replacement text of its own.
            fpage.add_redact_annot(rect, text=None, fill=None, cross_out=False)

    fpage.apply_redactions(
        text=fitz.PDF_REDACT_TEXT_REMOVE,       # 0 -- remove the glyphs
        images=fitz.PDF_REDACT_IMAGE_NONE,      # 0 -- DO NOT TOUCH IMAGES
        graphics=fitz.PDF_REDACT_LINE_ART_NONE,  # 0 -- DO NOT TOUCH VECTORS
    )

    _reinsert_diagonal_text(fpage, watermarks)

    obstacles = common.occupancy(fpage, udm_page)
    # Figure geometry for the wrap-around juggling below: SOURCE artwork only.
    # An editor-inserted image is new pixels drawn on top, not a source figure
    # whose surroundings the pipeline text was typeset around.
    figure_rects = [
        common.origin_rect(b) for b in blocks if common.is_protected(b) and not b.inserted
    ]
    for block in blocks:
        # User-inserted image: the one kind of new pixels this renderer adds.
        # Must run BEFORE the protected skip (is_protected is True for every
        # IMAGE block, inserted or not).
        if block.inserted and block.type == BlockType.IMAGE:
            common.draw_inserted_image(ctx, fpage, block)
            continue
        if common.is_protected(block):
            continue
        if block.type == BlockType.TABLE and block.table is not None:
            for cell in block.table.cells:
                text = cell.translated_text or cell.text or ""
                common.place_cell(ctx, fpage, block, text, common.rect_of(cell.bbox))
            continue
        rect = common.place_rect(block)
        # A block the HUMAN moved or inserted draws exactly where the user put
        # it -- the fit heuristics below exist to keep AUTOMATIC placement
        # honest, and a deliberate placement is the layout decision itself.
        if common.is_user_positioned(block):
            common.place_text_block(ctx, fpage, udm_page, block, rect)
            continue
        # Text/heading/list/header/footer: extend into whitespace, then place.
        #
        # WRAP-AROUND (converted DOCX especially): a block whose lines wrap
        # around an image carries a rectangular bbox that spans the image too.
        # insert_htmlbox fills its whole rect, so drawing into the full bbox
        # would print the translation ACROSS the image. If the block only
        # PARTIALLY overlaps figures, draw into the largest figure-free
        # sub-rect instead -- where the source lines physically were. A block
        # MOSTLY inside a figure is a genuine caption printed over the image:
        # keep the full rect, exactly as the source designed it (glyphs only,
        # no background -- redaction already removed the originals cleanly).
        overlap = common.figure_overlap_fraction(rect, figure_rects)
        if 0.0 < overlap < common.ON_FIGURE_FRACTION:
            rect = common.largest_free_rect(rect, figure_rects) or rect
        rect = common.extend_down(rect, obstacles, fpage.rect)
        common.place_text_block(ctx, fpage, udm_page, block, rect)
