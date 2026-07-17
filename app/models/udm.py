"""Universal Document Model (UDM) -- Section 3.2.

Every input format (native PDF, scanned PDF, image, DOCX) is normalized
into this single representation before any downstream phase (understanding,
translation, layout, rendering, validation) runs. No downstream phase ever
looks at the original file again.
"""

from enum import Enum
from typing import Literal

from pydantic import BaseModel


class BoundingBox(BaseModel):
    page_index: int
    x0: float
    y0: float
    x1: float
    y1: float


class Typography(BaseModel):
    font_family: str
    font_size: float
    is_bold: bool
    is_italic: bool
    color_hex: str
    script: str  # "latin" | "cjk" | "arabic" | "cyrillic" | ...
    # Line height in points, set by Phase 6 when it tightens leading to fit
    # expanded text. Phase 7 must honour it: re-deriving leading from
    # font_size would silently undo the layout decision and overflow the box.
    leading: float | None = None


class BlockType(str, Enum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    TABLE = "table"
    IMAGE = "image"
    HEADER = "header"
    FOOTER = "footer"
    LIST = "list"
    SIGNATURE = "signature"


class Entity(BaseModel):
    type: str  # NAME | DATE | GRADE | URL | EMAIL | NUMBER
    original_value: str
    preserve_verbatim: bool = True


class TableCell(BaseModel):
    row: int
    col: int
    row_span: int
    col_span: int
    text: str
    bbox: BoundingBox
    translated_text: str | None = None  # filled per-cell by Phase 5, so the grid is never flattened


class Table(BaseModel):
    bbox: BoundingBox
    cells: list[TableCell]


class Block(BaseModel):
    id: str  # stable UUID; translation output is keyed by this id, never by position
    type: BlockType
    bbox: BoundingBox
    typography: Typography | None = None
    reading_order: int
    hierarchy_level: int
    is_critical: bool = False
    text: str | None = None
    table: Table | None = None
    image_asset_id: str | None = None
    entities: list[Entity] = []
    translated_text: str | None = None

    # --- V2 (edit-in-place) fields. All optional with defaults, so V1
    # extractors/tests that never set them keep validating unchanged. ---

    origin: BoundingBox | None = None
    # Where the SOURCE text physically sat on the SOURCE page. Stamped by
    # Phase 2 and NEVER mutated by a later phase. This is the rect the
    # in-place renderer REDACTS (native) or COVERS (scanned); `bbox` is where
    # the TRANSLATION is drawn. Before V2 these were one field, which is why
    # Phase 6 could move a block and Phase 7 could not tell text had been
    # left behind. When None the renderer falls back to `bbox` (in a UDM the
    # layout phase has not yet moved, the two are identical anyway).

    protected: bool = False
    # SIGNATURE / FIGURE. Never covered, never redacted, never moved -- the
    # original pixels/vectors are the whole point of requesting the
    # SIGNATURES feature.

    continuation_of: str | None = None
    # This block is the spilled tail of block <id>, drawn on an appended
    # continuation page because its parent could not fit in place.

    degraded: str | None = None
    # Why this block could not be rendered faithfully (clipped cell, text
    # over a photo, overflow past s_min). Surfaced rather than swallowed.

    fit_scale: float = 1.0
    # The font scale the renderer actually drew this block at (1.0 == full
    # size). Recorded for diagnosis and for the validation report.

    inserted: bool = False
    # Added by the HUMAN RESULT EDITOR after the pipeline completed (a new
    # text box or image). It has NO source ink, so the renderer must never
    # redact/cover its rect -- doing so would erase whatever the user placed
    # it over -- it is only DRAWN, at `bbox`. Pipeline normalizers never set
    # this.


class Page(BaseModel):
    index: int
    width: float
    height: float
    blocks: list[Block]

    # --- V2 fields (optional; default to the V1 single-page-document view) ---

    source_index: int | None = None
    # Index in the ORIGINAL PDF that this page edits. None == a genuinely new
    # continuation page appended by the renderer. When None the renderer
    # falls back to `index`.

    is_scanned: bool = False
    # PER-PAGE, not per-document -- the fix for the hybrid-PDF bug where a
    # cover-image page and native-text pages share one file. Selects the
    # renderer path (cover-then-insert vs redact-then-insert) for THIS page.

    ocr_structured: bool = False
    # This page's blocks came from the document-analysis backend (Textract),
    # whose LAYOUT graph already encodes reading order INCLUDING multi-column
    # flow (Section 4.4: "Do NOT re-sort geometrically"). Phase 3's column-band
    # reorder must skip such a page -- re-sorting it geometrically would undo
    # the very ordering the Textract call was paid for.


class Section(BaseModel):
    """A node in Phase 3's logical section tree (Section 4 Phase 3):
    the contiguous run of blocks introduced by a HEADING block,
    including any nested sub-sections introduced by deeper headings.
    Phase 4 chunks translation units along this tree instead of
    arbitrary page-sized slices.
    """

    heading_block_id: str | None  # None for a document's preamble (content before its first heading)
    title: str | None  # convenience copy of the heading block's text
    hierarchy_level: int
    block_ids: list[str] = []  # this section's own content blocks, in reading order (excludes subsection content)
    subsections: list["Section"] = []


class UDMDocument(BaseModel):
    doc_id: str
    source_type: Literal["native_pdf", "scanned_pdf", "image", "docx"]
    source_language: str | None = None
    pages: list[Page]
    sections: list[Section] = []  # populated by Phase 3 (app.pipeline.understanding); empty until then
    asset_dir: str  # on-disk location of extracted images/signatures

    # The canonical PDF the in-place renderer edits (post-LibreOffice for a
    # DOCX input; a copy of the upload for a PDF). Empty in a V1 UDM -- the
    # renderer accepts an explicit source_pdf argument in that case.
    source_pdf: str = ""

    # How many pages the document had BEFORE Phase 6 was allowed to add any.
    # Stamped by Phase 6 itself, because it is the last moment the answer is
    # still knowable: once layout has spilled content onto new pages, `pages`
    # no longer remembers what it grew from. Phase 8 needs it to tell a
    # legitimate expansion from a layout bug that turned 2 pages into 40.
    source_page_count: int | None = None


# Tolerance (in points) for a block's bbox extending past its page's
# edge -- extraction from real-world PDFs occasionally reports a
# fraction of a point beyond the nominal page rect due to rounding.
_PAGE_BBOX_TOLERANCE = 1.0


def validate_udm(doc: UDMDocument) -> None:
    """Structural sanity check for a normalized UDMDocument (Phase 2 DoD).

    This is NOT the Phase 8 rendered-output validator -- it only checks
    that normalization produced internally consistent data (every block
    has a real bbox, every table cell sits inside its table, etc.),
    catching a broken extractor before the document ever reaches later
    phases. Raises ValueError on the first inconsistency found.
    """
    page_indexes = {page.index for page in doc.pages}
    all_block_ids: set[str] = set()
    reading_orders: list[int] = []

    for page in doc.pages:
        for block in page.blocks:
            all_block_ids.add(block.id)
            reading_orders.append(block.reading_order)

            _validate_bbox(f"page {page.index} block {block.id}", block.bbox, page_indexes)
            if block.bbox.page_index != page.index:
                raise ValueError(
                    f"block {block.id} bbox.page_index={block.bbox.page_index} "
                    f"does not match its containing page {page.index}"
                )
            if block.bbox.x1 <= block.bbox.x0 or block.bbox.y1 <= block.bbox.y0:
                raise ValueError(f"block {block.id} on page {page.index} has an empty/degenerate bbox")
            if not (-_PAGE_BBOX_TOLERANCE <= block.bbox.x0 and block.bbox.x1 <= page.width + _PAGE_BBOX_TOLERANCE):
                raise ValueError(f"block {block.id} bbox x-range escapes page {page.index} bounds")
            if not (-_PAGE_BBOX_TOLERANCE <= block.bbox.y0 and block.bbox.y1 <= page.height + _PAGE_BBOX_TOLERANCE):
                raise ValueError(f"block {block.id} bbox y-range escapes page {page.index} bounds")

            if block.type == BlockType.TABLE:
                if block.table is None:
                    raise ValueError(f"block {block.id} on page {page.index} is TABLE but has no table data")
                _validate_table(block.id, block.table)

    if len(reading_orders) != len(set(reading_orders)):
        raise ValueError("duplicate reading_order values found across document")

    for section in doc.sections:
        _validate_section(section, all_block_ids)


def _validate_bbox(context: str, bbox: BoundingBox, page_indexes: set[int]) -> None:
    if bbox.page_index not in page_indexes:
        raise ValueError(f"{context}: bbox references unknown page_index {bbox.page_index}")


def _validate_section(section: Section, all_block_ids: set[str]) -> None:
    if section.heading_block_id is not None and section.heading_block_id not in all_block_ids:
        raise ValueError(f"section references unknown heading_block_id {section.heading_block_id}")
    for block_id in section.block_ids:
        if block_id not in all_block_ids:
            raise ValueError(f"section (heading_block_id={section.heading_block_id}) references unknown block {block_id}")
    for subsection in section.subsections:
        _validate_section(subsection, all_block_ids)


def _validate_table(block_id: str, table: Table) -> None:
    tb = table.bbox
    for cell in table.cells:
        cb = cell.bbox
        if cb.x0 < tb.x0 - _PAGE_BBOX_TOLERANCE or cb.x1 > tb.x1 + _PAGE_BBOX_TOLERANCE:
            raise ValueError(f"table in block {block_id}: cell ({cell.row},{cell.col}) x-range escapes table bbox")
        if cb.y0 < tb.y0 - _PAGE_BBOX_TOLERANCE or cb.y1 > tb.y1 + _PAGE_BBOX_TOLERANCE:
            raise ValueError(f"table in block {block_id}: cell ({cell.row},{cell.col}) y-range escapes table bbox")
        if cell.row < 0 or cell.col < 0 or cell.row_span < 1 or cell.col_span < 1:
            raise ValueError(f"table in block {block_id}: cell ({cell.row},{cell.col}) has invalid row/col/span")
