"""Phase 2 -- Normalization: DOCX -> UDM (python-docx).

DOCX is a reflowable format with no native per-element coordinates, unlike
a PDF page. To satisfy the UDM's per-block bounding-box contract (Section
3.2) uniformly across every input type, this module synthesizes a simple
top-to-bottom, single-column page flow: each paragraph/table/image is
placed at the current vertical cursor position, and the cursor advances
by an estimated block height, wrapping to a new page when a block would
overflow the section's page height. This is a provisional layout only --
Phase 6 (Adaptive Layout) is what actually re-lays-out translated
content; this module's job is only to produce a valid, internally
consistent starting UDMDocument.

Concrete approach per Section 4 Phase 2:
  - Paragraphs/runs -> HEADING/PARAGRAPH/LIST blocks, using the
    paragraph's Word style name (a much stronger signal than a
    font-size heuristic -- unlike a PDF, DOCX tells us directly which
    paragraphs are headings) for block type + hierarchy level, and the
    dominant run's formatting for Typography.
  - Tables -> TABLE blocks with synthesized per-cell bounding boxes
    from the table's grid column widths and an estimated row height;
    horizontally-merged cells (gridSpan) are collapsed into one
    TableCell with col_span > 1 instead of being duplicated once per
    spanned column.
  - Inline images -> IMAGE or SIGNATURE blocks (same bottom-third-of-
    page heuristic as native PDF normalization), extracted via the
    document's image relationship parts.
"""

import uuid
from collections import Counter
from collections.abc import Callable
from math import ceil
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table as DocxTable
from docx.text.paragraph import Paragraph as DocxParagraph

from app.models.udm import (
    Block,
    BlockType,
    BoundingBox,
    Page,
    Table,
    TableCell,
    Typography,
    UDMDocument,
    validate_udm,
)

DEFAULT_FONT_FAMILY = "Calibri"
DEFAULT_FONT_SIZE = 11.0
DEFAULT_COLOR_HEX = "#000000"

# Letter, in points -- used only when a document's section is somehow
# missing explicit geometry (python-docx always populates this for a
# normally-authored .docx).
DEFAULT_PAGE_WIDTH = 612.0
DEFAULT_PAGE_HEIGHT = 792.0
DEFAULT_MARGIN = 72.0

# No real text-layout engine runs at normalization time (Phase 6 owns
# real layout) -- these are simple heuristics used only to synthesize a
# plausible initial flow so every block gets a valid, non-degenerate bbox.
_LINE_HEIGHT_FACTOR = 1.2  # leading over font size
_AVG_CHAR_WIDTH_FACTOR = 0.5  # average glyph width as a fraction of font size
_TABLE_ROW_PADDING = 4.0
_MIN_ROW_HEIGHT = 14.0

# An embedded image whose vertical center falls at or below this
# fraction of the page height is heuristically a signature/stamp rather
# than a body image (same convention as native PDF normalization).
_SIGNATURE_ZONE_START = 2.0 / 3.0

_SCRIPT_RANGES: list[tuple[str, tuple[int, int]]] = [
    ("cjk", (0x4E00, 0x9FFF)),
    ("cjk", (0x3040, 0x30FF)),  # hiragana/katakana
    ("cyrillic", (0x0400, 0x04FF)),
    ("greek", (0x0370, 0x03FF)),
    ("arabic", (0x0600, 0x06FF)),
    ("hebrew", (0x0590, 0x05FF)),
    ("devanagari", (0x0900, 0x097F)),
]


def _detect_script(text: str) -> str:
    counts: Counter[str] = Counter()
    for ch in text:
        if not ch.isalpha():
            continue
        codepoint = ord(ch)
        matched = False
        for script, (lo, hi) in _SCRIPT_RANGES:
            if lo <= codepoint <= hi:
                counts[script] += 1
                matched = True
                break
        if not matched:
            counts["latin"] += 1
    if not counts:
        return "latin"
    return counts.most_common(1)[0][0]


def _length_pt(value, default: float) -> float:
    return value.pt if value is not None else default


def _inherited(paragraph: DocxParagraph, attribute: str):
    """Resolve a font attribute that the run leaves unset, by walking the
    paragraph's style and then its base styles.

    This is not an edge case -- it is how Word stores heading formatting in
    the common case. A "Heading 1" run reports `font.size is None` and
    `font.bold is None`; the real 14pt-and-bold lives on the *style*.
    Reading only the run therefore normalizes every heading in every DOCX as
    ordinary 11pt body text, and the rendered PDF comes out visually flat
    with no heading hierarchy at all.
    """
    style = paragraph.style
    while style is not None:
        value = getattr(style.font, attribute, None)
        if value is not None:
            return value
        style = style.base_style
    return None


def _run_style_key(
    run, inherited: tuple[str | None, float | None, bool | None, bool | None]
) -> tuple[str, float, bool, bool, str] | None:
    """Direct run formatting wins; whatever the run leaves unset falls back
    to what the paragraph's style chain says; only then to a default."""
    text = run.text
    if not text:
        return None

    style_family, style_size, style_bold, style_italic = inherited
    font = run.font

    family = font.name or style_family or DEFAULT_FONT_FAMILY
    if font.size is not None:
        size = font.size.pt
    elif style_size is not None:
        size = style_size
    else:
        size = DEFAULT_FONT_SIZE
    is_bold = bool(font.bold if font.bold is not None else style_bold)
    is_italic = bool(font.italic if font.italic is not None else style_italic)

    color_hex = DEFAULT_COLOR_HEX
    try:
        if font.color is not None and font.color.type is not None and font.color.rgb is not None:
            color_hex = f"#{str(font.color.rgb).lower()}"
    except AttributeError:
        pass
    return (family, size, is_bold, is_italic, color_hex)


def _dominant_typography(paragraph: DocxParagraph) -> Typography:
    """The Typography of a paragraph's dominant (most frequent, by char
    count) run -- mirrors native PDF normalization's per-block dominant
    span approach, so both extractors populate Typography consistently."""
    style_size = _inherited(paragraph, "size")
    inherited = (
        _inherited(paragraph, "name"),
        style_size.pt if style_size is not None else None,
        _inherited(paragraph, "bold"),
        _inherited(paragraph, "italic"),
    )

    counts: Counter[tuple[str, float, bool, bool, str]] = Counter()
    for run in paragraph.runs:
        key = _run_style_key(run, inherited)
        if key is not None:
            counts[key] += len(run.text)

    if counts:
        family, size, is_bold, is_italic, color_hex = counts.most_common(1)[0][0]
    else:
        family, size, is_bold, is_italic, color_hex = (
            inherited[0] or DEFAULT_FONT_FAMILY,
            inherited[1] if inherited[1] is not None else DEFAULT_FONT_SIZE,
            bool(inherited[2]),
            bool(inherited[3]),
            DEFAULT_COLOR_HEX,
        )

    return Typography(
        font_family=family,
        font_size=size,
        is_bold=is_bold,
        is_italic=is_italic,
        color_hex=color_hex,
        script=_detect_script(paragraph.text),
    )


def _block_type_and_level(paragraph: DocxParagraph) -> tuple[BlockType, int]:
    """Classifies a paragraph using its Word style name -- e.g. "Heading
    2", "Title", "List Bullet" -- a direct structural signal DOCX
    provides that a PDF does not."""
    style_name = (paragraph.style.name or "") if paragraph.style else ""
    normalized = style_name.strip().lower()

    if normalized == "title":
        return BlockType.HEADING, 0
    if normalized.startswith("heading"):
        suffix = normalized[len("heading") :].strip()
        level = int(suffix) if suffix.isdigit() else 1
        return BlockType.HEADING, level
    if "list" in normalized:
        return BlockType.LIST, 0
    return BlockType.PARAGRAPH, 0


def _estimate_line_count(text: str, font_size: float, content_width: float) -> int:
    if not text:
        return 1
    avg_char_width = max(font_size * _AVG_CHAR_WIDTH_FACTOR, 1.0)
    chars_per_line = max(1, int(content_width / avg_char_width))
    return max(1, ceil(len(text) / chars_per_line))


def _paragraph_image_count(paragraph: DocxParagraph) -> int:
    return len(paragraph._p.findall(".//" + qn("wp:inline")))


def _extract_image_bytes(shape, document: Document) -> tuple[bytes, str]:
    blip = shape._inline.graphic.graphicData.pic.blipFill.blip
    part = document.part.related_parts[blip.embed]
    content_type = part.content_type or "image/png"
    ext = content_type.split("/")[-1] if "/" in content_type else "png"
    return part.blob, ext


class _FlowCursor:
    """Synthesizes a top-to-bottom, single-column page flow: tracks the
    current page and vertical write position, and starts a new page
    whenever the next block wouldn't fit on the current one."""

    def __init__(self, top_margin: float, max_y: float):
        self.top_margin = top_margin
        self.max_y = max_y
        self.page_index = 0
        self.y = top_margin
        self.pages: list[list[Block]] = [[]]
        self._reading_order = 0

    def _break_if_needed(self, height: float) -> None:
        if self.y + height > self.max_y and self.pages[self.page_index]:
            self.page_index += 1
            self.y = self.top_margin
            self.pages.append([])

    def place(self, height: float, make_block) -> Block:
        """Reserves `height` of vertical space (breaking to a new page
        first if it wouldn't fit), then calls
        `make_block(page_index, y0) -> Block` to build the block at the
        resolved position."""
        self._break_if_needed(height)
        block = make_block(self.page_index, self.y)
        block.reading_order = self._reading_order
        self._reading_order += 1
        self.pages[self.page_index].append(block)
        self.y += height
        return block

    def advance(self, height: float) -> None:
        """Consumes vertical space without placing a block (e.g. a blank
        paragraph)."""
        self._break_if_needed(height)
        self.y += height


def _build_paragraph_block(paragraph: DocxParagraph, x0: float, content_width: float) -> tuple[float, Callable[[int, float], Block]]:
    block_type, level = _block_type_and_level(paragraph)
    typography = _dominant_typography(paragraph)
    text = paragraph.text
    line_count = _estimate_line_count(text, typography.font_size, content_width)
    height = line_count * typography.font_size * _LINE_HEIGHT_FACTOR

    def make_block(page_index: int, y0: float) -> Block:
        return Block(
            id=str(uuid.uuid4()),
            type=block_type,
            bbox=BoundingBox(page_index=page_index, x0=x0, y0=y0, x1=x0 + content_width, y1=y0 + height),
            typography=typography,
            reading_order=0,  # overwritten by _FlowCursor.place
            hierarchy_level=level,
            is_critical=False,
            text=text,
        )

    return height, make_block


def _build_image_block(
    shape, document: Document, asset_dir: Path, x0: float, page_height: float
) -> tuple[float, Callable[[int, float], Block]]:
    width = _length_pt(shape.width, 72.0)
    height = _length_pt(shape.height, 72.0)
    image_bytes, ext = _extract_image_bytes(shape, document)
    asset_id = f"{uuid.uuid4().hex}.{ext}"
    (asset_dir / asset_id).write_bytes(image_bytes)

    def make_block(page_index: int, y0: float) -> Block:
        center_y = y0 + height / 2
        is_signature = page_height > 0 and center_y >= page_height * _SIGNATURE_ZONE_START
        return Block(
            id=str(uuid.uuid4()),
            type=BlockType.SIGNATURE if is_signature else BlockType.IMAGE,
            bbox=BoundingBox(page_index=page_index, x0=x0, y0=y0, x1=x0 + width, y1=y0 + height),
            reading_order=0,  # overwritten by _FlowCursor.place
            hierarchy_level=0,
            is_critical=is_signature,
            image_asset_id=asset_id,
        )

    return height, make_block


def _build_table_block(docx_table: DocxTable, x0: float, content_width: float) -> tuple[float, Callable[[int, float], Block]]:
    num_cols = max(len(docx_table.columns), 1)
    raw_col_widths = [max(1.0, _length_pt(col.width, content_width / num_cols)) for col in docx_table.columns]
    total_raw_width = sum(raw_col_widths) or content_width
    scale = content_width / total_raw_width
    col_widths = [w * scale for w in raw_col_widths]
    col_x = [x0]
    for w in col_widths:
        col_x.append(col_x[-1] + w)

    # First pass: collapse horizontally-merged cells (repeated `_tc`
    # elements across the grid) into single entries with col_span > 1,
    # and estimate each row's height from its (possibly spanned) cells'
    # text -- independent of the table's eventual page/y placement.
    rows_entries: list[list[dict]] = []
    row_heights: list[float] = []
    for row in docx_table.rows:
        entries: list[dict] = []
        last_tc = None
        for col_idx, cell in enumerate(row.cells):
            if last_tc is not None and cell._tc is last_tc:
                entries[-1]["col_span"] += 1
                continue
            entries.append({"col_start": col_idx, "col_span": 1, "text": cell.text.strip()})
            last_tc = cell._tc
        rows_entries.append(entries)

        row_height = _MIN_ROW_HEIGHT
        for entry in entries:
            span_width = sum(col_widths[entry["col_start"] : entry["col_start"] + entry["col_span"]])
            line_count = _estimate_line_count(entry["text"], DEFAULT_FONT_SIZE, span_width)
            row_height = max(row_height, line_count * DEFAULT_FONT_SIZE * _LINE_HEIGHT_FACTOR + _TABLE_ROW_PADDING)
        row_heights.append(row_height)

    total_height = sum(row_heights)

    def make_block(page_index: int, y0: float) -> Block:
        cells: list[TableCell] = []
        row_y = y0
        for row_idx, (entries, row_height) in enumerate(zip(rows_entries, row_heights)):
            for entry in entries:
                cells.append(
                    TableCell(
                        row=row_idx,
                        col=entry["col_start"],
                        row_span=1,
                        col_span=entry["col_span"],
                        text=entry["text"],
                        bbox=BoundingBox(
                            page_index=page_index,
                            x0=col_x[entry["col_start"]],
                            y0=row_y,
                            x1=col_x[entry["col_start"] + entry["col_span"]],
                            y1=row_y + row_height,
                        ),
                    )
                )
            row_y += row_height

        table_bbox = BoundingBox(page_index=page_index, x0=x0, y0=y0, x1=x0 + content_width, y1=row_y)
        return Block(
            id=str(uuid.uuid4()),
            type=BlockType.TABLE,
            bbox=table_bbox,
            reading_order=0,  # overwritten by _FlowCursor.place
            hierarchy_level=0,
            is_critical=True,
            table=Table(bbox=table_bbox, cells=cells),
        )

    return total_height, make_block


def normalize_docx(file_path: str, doc_id: str, asset_dir: str) -> UDMDocument:
    """Normalize a DOCX file into a UDMDocument.

    `asset_dir` must already exist (or be creatable); extracted inline
    images are written into it, and UDMDocument.asset_dir records the
    same path so later phases can resolve `image_asset_id`.
    """
    asset_path = Path(asset_dir)
    asset_path.mkdir(parents=True, exist_ok=True)

    document = Document(file_path)
    section = document.sections[0] if document.sections else None
    page_width = _length_pt(section.page_width if section else None, DEFAULT_PAGE_WIDTH)
    page_height = _length_pt(section.page_height if section else None, DEFAULT_PAGE_HEIGHT)
    left_margin = _length_pt(section.left_margin if section else None, DEFAULT_MARGIN)
    right_margin = _length_pt(section.right_margin if section else None, DEFAULT_MARGIN)
    top_margin = _length_pt(section.top_margin if section else None, DEFAULT_MARGIN)
    bottom_margin = _length_pt(section.bottom_margin if section else None, DEFAULT_MARGIN)
    content_width = max(page_width - left_margin - right_margin, 1.0)

    cursor = _FlowCursor(top_margin=top_margin, max_y=max(page_height - bottom_margin, top_margin))
    inline_shapes_iter = iter(document.inline_shapes)

    for item in document.iter_inner_content():
        if isinstance(item, DocxParagraph):
            placed_image = False
            for _ in range(_paragraph_image_count(item)):
                shape = next(inline_shapes_iter, None)
                if shape is None:
                    break
                height, make_block = _build_image_block(shape, document, asset_path, left_margin, page_height)
                cursor.place(height, make_block)
                placed_image = True

            if item.text.strip():
                height, make_block = _build_paragraph_block(item, left_margin, content_width)
                cursor.place(height, make_block)
            elif not placed_image:
                # A genuinely blank paragraph carries no Block of its own,
                # but still consumes vertical space in the real document.
                blank_size = _dominant_typography(item).font_size if item.runs else DEFAULT_FONT_SIZE
                cursor.advance(blank_size * _LINE_HEIGHT_FACTOR)

        elif isinstance(item, DocxTable):
            if not item.rows:
                continue
            height, make_block = _build_table_block(item, left_margin, content_width)
            cursor.place(height, make_block)

    pages_blocks = cursor.pages
    if len(pages_blocks) > 1 and not pages_blocks[-1]:
        pages_blocks.pop()

    for page_blocks in pages_blocks:
        for block in page_blocks:
            # Clamp block bbox to page dimensions
            x0 = max(0.0, min(block.bbox.x0, page_width))
            y0 = max(0.0, min(block.bbox.y0, page_height))
            x1 = max(0.0, min(block.bbox.x1, page_width))
            y1 = max(0.0, min(block.bbox.y1, page_height))
            if x1 <= x0: x1 = x0 + 0.1
            if y1 <= y0: y1 = y0 + 0.1
            block.bbox.x0 = x0
            block.bbox.y0 = y0
            block.bbox.x1 = x1
            block.bbox.y1 = y1
            
            if block.table:
                tb = block.table
                tx0 = max(0.0, min(tb.bbox.x0, page_width))
                ty0 = max(0.0, min(tb.bbox.y0, page_height))
                tx1 = max(0.0, min(tb.bbox.x1, page_width))
                ty1 = max(0.0, min(tb.bbox.y1, page_height))
                if tx1 <= tx0: tx1 = tx0 + 0.1
                if ty1 <= ty0: ty1 = ty0 + 0.1
                tb.bbox.x0 = tx0
                tb.bbox.y0 = ty0
                tb.bbox.x1 = tx1
                tb.bbox.y1 = ty1
                
                for cell in tb.cells:
                    cx0 = max(0.0, min(cell.bbox.x0, page_width))
                    cy0 = max(0.0, min(cell.bbox.y0, page_height))
                    cx1 = max(0.0, min(cell.bbox.x1, page_width))
                    cy1 = max(0.0, min(cell.bbox.y1, page_height))
                    if cx1 <= cx0: cx1 = cx0 + 0.1
                    if cy1 <= cy0: cy1 = cy0 + 0.1
                    cell.bbox.x0 = cx0
                    cell.bbox.y0 = cy0
                    cell.bbox.x1 = cx1
                    cell.bbox.y1 = cy1

    pages = [
        Page(index=index, width=page_width, height=page_height, blocks=blocks)
        for index, blocks in enumerate(pages_blocks)
    ]

    document_udm = UDMDocument(
        doc_id=doc_id,
        source_type="docx",
        pages=pages,
        asset_dir=str(asset_path),
    )
    validate_udm(document_udm)
    return document_udm
