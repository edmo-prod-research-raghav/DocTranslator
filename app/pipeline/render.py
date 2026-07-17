"""Phase 7 -- Rendering.

Draws the laid-out UDM into the final PDF with reportlab's canvas API.

This phase makes NO layout decisions. Every block is drawn at the absolute
coordinates Phase 6 computed, in the font and at the size and leading Phase
6 chose. That is why reportlab's Platypus flowables are not used anywhere
here: Platypus would re-flow the content according to its own rules and
quietly discard the adaptive-layout work, and the resulting PDF would no
longer match the UDM that Phase 8 validates against.

Two details are easy to get wrong and worth stating:

  * **The y axis flips.** The UDM inherits PyMuPDF's convention -- origin
    top-left, y growing downward. A PDF canvas has its origin bottom-left
    with y growing upward. Every coordinate is converted exactly once, in
    `_to_canvas_y`, and nothing else in this module touches page.height.

  * **Text is drawn from a baseline, not from a box corner.** A block's
    bbox.y0 is the TOP of its text; the first baseline sits roughly one
    ascent below that. Drawing at y0 directly would float every line above
    its intended position by most of a line.

Fonts come from font_manager -- the same module Phase 6 measured with, so
the wrapping computed here reproduces the wrapping Phase 6 proved would
fit.
"""

from pathlib import Path

from loguru import logger
from reportlab.lib.colors import HexColor, black
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from app.models.udm import Block, BlockType, Page, UDMDocument
from app.services import font_manager
from app.services.text_metrics import DEFAULT_LEADING_RATIO, horizontal_limit, wrap_lines

# Where a line's baseline sits below the top of its line box, as a fraction
# of the font size. Noto's ascent is ~1.07em but the visual cap height is
# nearer 0.72em; 0.8 places text where a reader expects it inside the box.
_BASELINE_RATIO = 0.8

_TABLE_LINE_WIDTH = 0.5
_TABLE_LINE_COLOR = "#666666"
_CELL_PADDING = 2.0

_DEFAULT_FONT_SIZE = 10.0
_DEFAULT_COLOR = "#000000"


def _to_canvas_y(page: Page, y: float) -> float:
    """UDM (top-left origin, y down) -> PDF canvas (bottom-left, y up)."""
    return page.height - y


def _color(hex_value: str | None):
    if not hex_value:
        return black
    try:
        return HexColor(hex_value)
    except (ValueError, AttributeError):
        return black


def _font_size_of(block: Block) -> float:
    if block.typography and block.typography.font_size > 0:
        return block.typography.font_size
    return _DEFAULT_FONT_SIZE


def _leading_of(block: Block) -> float:
    """Phase 6 records the leading it chose. Honour it -- re-deriving it from
    the font size here would silently undo a layout decision (a block whose
    leading was tightened to make it fit would overflow again)."""
    if block.typography and block.typography.leading:
        return block.typography.leading
    return _font_size_of(block) * DEFAULT_LEADING_RATIO


def _text_of(block: Block) -> str:
    return block.translated_text or block.text or ""


def _draw_text_block(c: canvas.Canvas, page: Page, block: Block) -> None:
    text = _text_of(block)
    if not text.strip():
        return

    font = font_manager.font_for(block.typography)
    size = _font_size_of(block)
    leading = _leading_of(block)
    width = block.bbox.x1 - block.bbox.x0

    missing = font_manager.unsupported_chars(font, text)
    if missing:
        # Do not fail the render over it -- a partially-renderable document
        # still beats no document -- but say so loudly, because these
        # characters WILL come out as blanks or tofu boxes, and Phase 8's
        # font check exists to catch exactly this.
        logger.warning(
            f"block {block.id}: {font} cannot render {sorted(missing)[:8]} "
            f"-- these glyphs will not appear in the output"
        )

    c.setFont(font, size)
    c.setFillColor(_color(block.typography.color_hex if block.typography else _DEFAULT_COLOR))

    # The same hard limit Phase 6 used, derived from the same numbers: a word
    # too wide for its box bleeds right rather than being chopped mid-token,
    # and the page edge is the line it may not cross. Computing this any other
    # way here would break lines somewhere Phase 6 never agreed to.
    lines = wrap_lines(text, width, font, size, horizontal_limit(page.width, block.bbox.x0))
    bottom_limit = block.bbox.y1

    for index, line in enumerate(lines):
        baseline = block.bbox.y0 + size * _BASELINE_RATIO + index * leading
        if baseline > bottom_limit + leading:
            # Phase 6 guarantees the text fits, EXCEPT for a block it had to
            # clamp (one taller than a whole page). Clip rather than paint
            # over whatever is below.
            logger.warning(
                f"block {block.id}: clipped {len(lines) - index} line(s) that fall outside its box"
            )
            break
        c.drawString(block.bbox.x0, _to_canvas_y(page, baseline), line)


def _draw_table_block(c: canvas.Canvas, page: Page, block: Block) -> None:
    """Draw the grid as cells, not as flattened text: Phase 5 preserved the
    row/col structure through translation precisely so it could be redrawn
    as a table here."""
    table = block.table
    if table is None:
        return

    font = font_manager.font_for(block.typography)
    size = _font_size_of(block)
    leading = _leading_of(block)

    c.setStrokeColor(HexColor(_TABLE_LINE_COLOR))
    c.setLineWidth(_TABLE_LINE_WIDTH)

    for cell in table.cells:
        x0, x1 = cell.bbox.x0, cell.bbox.x1
        y0, y1 = cell.bbox.y0, cell.bbox.y1

        c.rect(
            x0,
            _to_canvas_y(page, y1),
            max(x1 - x0, 0.0),
            max(y1 - y0, 0.0),
            stroke=1,
            fill=0,
        )

        text = (cell.translated_text or cell.text or "").strip()
        if not text:
            continue

        c.setFont(font, size)
        c.setFillColor(_color(block.typography.color_hex if block.typography else _DEFAULT_COLOR))

        inner_width = max((x1 - x0) - 2 * _CELL_PADDING, 1.0)
        cell_limit = horizontal_limit(block.bbox.x1, x0 + _CELL_PADDING)
        for index, line in enumerate(wrap_lines(text, inner_width, font, size, cell_limit)):
            baseline = y0 + _CELL_PADDING + size * _BASELINE_RATIO + index * leading
            if baseline > y1:
                break  # never let a cell's text bleed into the row below
            c.drawString(x0 + _CELL_PADDING, _to_canvas_y(page, baseline), line)


def _draw_image_block(c: canvas.Canvas, page: Page, block: Block, asset_dir: Path) -> None:
    """Re-embed the asset Phase 2 extracted, at the box Phase 6 placed it in.

    Phase 6 never resizes an image or a signature, so this reproduces the
    original at its original size -- possibly on a different page.
    """
    if not block.image_asset_id:
        return

    path = asset_dir / block.image_asset_id
    if not path.is_file():
        logger.warning(f"block {block.id}: asset {block.image_asset_id} missing from {asset_dir}; skipping")
        return

    width = block.bbox.x1 - block.bbox.x0
    height = block.bbox.y1 - block.bbox.y0
    try:
        c.drawImage(
            ImageReader(str(path)),
            block.bbox.x0,
            _to_canvas_y(page, block.bbox.y1),
            width=width,
            height=height,
            mask="auto",  # honour transparency: a signature PNG is rarely a solid rectangle
        )
    except Exception as exc:
        logger.warning(f"block {block.id}: could not draw asset {block.image_asset_id} ({exc}); skipping")


def _draw_block(c: canvas.Canvas, page: Page, block: Block, asset_dir: Path) -> None:
    if block.type == BlockType.TABLE:
        _draw_table_block(c, page, block)
    elif block.type in (BlockType.IMAGE, BlockType.SIGNATURE):
        _draw_image_block(c, page, block, asset_dir)
    else:
        _draw_text_block(c, page, block)


def render(document: UDMDocument, output_path: str) -> str:
    """Render `document` to a PDF at `output_path`; return the path."""
    if not font_manager.register_fonts():
        logger.warning(
            "rendering with base-14 fonts: no font program will be embedded and "
            "non-Latin glyphs will be dropped"
        )

    asset_dir = Path(document.asset_dir)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    c = canvas.Canvas(str(out))
    c.setTitle(document.doc_id)

    for page in document.pages:
        # Per page, not once for the document: Phase 6 may have added pages,
        # and a source document can legitimately mix page sizes.
        c.setPageSize((page.width, page.height))
        for block in sorted(page.blocks, key=lambda b: b.reading_order):
            _draw_block(c, page, block, asset_dir)
        c.showPage()

    if not document.pages:
        c.showPage()  # a zero-page PDF is not a valid PDF

    c.save()

    logger.info(f"rendered {len(document.pages)} page(s) to {out}")
    return str(out)
