"""Phase 2 -- Normalization: native PDF -> UDM.

Converts a PDF already classified as "native_pdf" (app.pipeline.identify)
into a populated UDMDocument:
  - Text -> HEADING/PARAGRAPH blocks, via PyMuPDF span extraction
    (font family/size/bold/italic/color -> Typography).
  - Tables -> TABLE blocks with explicit per-cell bounding boxes, via
    pdfplumber's line-based table finder.
  - Raster images -> IMAGE or SIGNATURE blocks, via PyMuPDF's image
    extraction; an embedded image sitting in the bottom third of the
    page is heuristically tagged SIGNATURE (Section 4, Phase 2).

Scanned PDFs, standalone images, and DOCX files are normalized by their
own modules in this package -- this module only ever runs on pages
already known to carry a real text layer.
"""

import uuid
from collections import Counter
from pathlib import Path

import fitz  # PyMuPDF
import pdfplumber
from loguru import logger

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

# A block's dominant font size must exceed the document's body-text size
# by at least this ratio to be classified as a HEADING rather than a
# PARAGRAPH. Headings are reliably larger than body text; this avoids
# misclassifying normal emphasis (e.g. a single bold word) as a heading.
_HEADING_SIZE_RATIO = 1.15

# A text block is considered "inside" a table (and dropped, since its
# content is already captured by the table's cells) when this fraction
# of its own area overlaps the table's bbox.
_TABLE_OVERLAP_THRESHOLD = 0.5

# A detected table this much inside ANOTHER detected table is not a table --
# it is a cell of the outer one, which pdfplumber ruled separately. See
# _drop_nested_tables.
_NESTED_TABLE_CONTAINMENT = 0.90

# An embedded image whose vertical center falls at or below this
# fraction of the page height is heuristically a signature/stamp rather
# than a body image (Section 4, Phase 2).
_SIGNATURE_ZONE_START = 2.0 / 3.0

_TEXT_FLAG_ITALIC = 1 << 1
_TEXT_FLAG_BOLD = 1 << 4

_SCRIPT_RANGES: list[tuple[str, tuple[int, int]]] = [
    ("cjk", (0x4E00, 0x9FFF)),
    ("cjk", (0x3040, 0x30FF)),  # hiragana/katakana
    ("cyrillic", (0x0400, 0x04FF)),
    ("greek", (0x0370, 0x03FF)),
    ("arabic", (0x0600, 0x06FF)),
    ("hebrew", (0x0590, 0x05FF)),
    ("devanagari", (0x0900, 0x097F)),
]


def _color_to_hex(color: int) -> str:
    return f"#{color & 0xFFFFFF:06x}"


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


def _bbox_area(x0: float, y0: float, x1: float, y1: float) -> float:
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _overlap_ratio(inner: tuple[float, float, float, float], outer: tuple[float, float, float, float]) -> float:
    ix0, iy0, ix1, iy1 = inner
    ox0, oy0, ox1, oy1 = outer
    overlap_area = _bbox_area(max(ix0, ox0), max(iy0, oy0), min(ix1, ox1), min(iy1, oy1))
    inner_area = _bbox_area(*inner)
    if inner_area <= 0:
        return 0.0
    return overlap_area / inner_area


def _raw_text_blocks(page: fitz.Page) -> list[dict]:
    """One entry per PyMuPDF text block: its bbox, joined text, and the
    typography of its dominant (most frequent) span."""
    raw = []
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:
            continue
        lines_text: list[str] = []
        span_keys: Counter[tuple[str, float, int, int]] = Counter()
        for line in block["lines"]:
            span_text_parts = []
            for span in line["spans"]:
                text = span["text"]
                if text.strip():
                    span_text_parts.append(text)
                    key = (span["font"], round(span["size"], 1), span["flags"], span["color"])
                    span_keys[key] += len(text)
            if span_text_parts:
                lines_text.append("".join(span_text_parts))
        text = "\n".join(lines_text).strip()
        if not text or not span_keys:
            continue
        dominant_font, dominant_size, dominant_flags, dominant_color = span_keys.most_common(1)[0][0]
        raw.append(
            {
                "bbox": tuple(block["bbox"]),
                "text": text,
                "font": dominant_font,
                "size": dominant_size,
                "is_bold": bool(dominant_flags & _TEXT_FLAG_BOLD),
                "is_italic": bool(dominant_flags & _TEXT_FLAG_ITALIC),
                "color_hex": _color_to_hex(dominant_color),
            }
        )
    return raw


def _drop_nested_tables(results: list[tuple[tuple, Table]]) -> list[tuple[tuple, Table]]:
    """Discard any detected table that lives inside another one.

    pdfplumber reports the ruled box of a multi-line HEADER CELL as a table in
    its own right. On a real Hindi application form, one 11x11 table came back
    as five: the real table, plus four "tables" that were each a single header
    cell, sitting 100% inside it.

    Every one of those is a disaster downstream. The same header text exists
    twice in the UDM, so it is translated twice and DRAWN twice, grid lines
    over grid lines -- the rendered page re-extracts as a 15x17 mess, and
    Phase 8 (rightly) refuses the document. Keep the outermost table; its cells
    already contain everything the nested ones held.
    """
    kept: list[tuple[tuple, Table]] = []
    for index, (bbox, table) in enumerate(results):
        area = _bbox_area(*bbox)
        nested = False
        for other_index, (other_bbox, _) in enumerate(results):
            if other_index == index:
                continue
            other_area = _bbox_area(*other_bbox)
            # Only a smaller table can be nested in a larger one. Identical
            # boxes (an exact duplicate detection) keep the first seen.
            if other_area < area or (other_area == area and other_index > index):
                continue
            if _overlap_ratio(bbox, other_bbox) >= _NESTED_TABLE_CONTAINMENT:
                nested = True
                break
        if nested:
            logger.debug(f"dropping table at {tuple(round(v) for v in bbox)}: nested inside a larger table")
            continue
        kept.append((bbox, table))

    dropped = len(results) - len(kept)
    if dropped:
        logger.warning(
            f"dropped {dropped} table(s) detected inside another table -- pdfplumber reports a ruled "
            "multi-line header cell as a table of its own; keeping only the outermost"
        )
    return kept


def _extract_page_tables(pdf_page: "pdfplumber.page.Page", page_index: int) -> list[tuple[tuple, Table]]:
    """Returns (bbox_tuple, Table) pairs for every table found on the page."""
    results = []
    for found in pdf_page.find_tables():
        x0, top, x1, bottom = found.bbox
        table_bbox = BoundingBox(page_index=page_index, x0=x0, y0=top, x1=x1, y1=bottom)
        cells: list[TableCell] = []
        text_grid = found.extract()
        for row_idx, row in enumerate(found.rows):
            for col_idx, cell_bbox in enumerate(row.cells):
                if cell_bbox is None:
                    continue
                cx0, ctop, cx1, cbottom = cell_bbox
                cell_text = ""
                if row_idx < len(text_grid) and col_idx < len(text_grid[row_idx]):
                    cell_text = text_grid[row_idx][col_idx] or ""
                cells.append(
                    TableCell(
                        row=row_idx,
                        col=col_idx,
                        row_span=1,
                        col_span=1,
                        text=cell_text.strip(),
                        bbox=BoundingBox(page_index=page_index, x0=cx0, y0=ctop, x1=cx1, y1=cbottom),
                    )
                )
        results.append(((x0, top, x1, bottom), Table(bbox=table_bbox, cells=cells)))
    return _drop_nested_tables(results)


def _extract_page_images(
    fitz_doc: fitz.Document, page: fitz.Page, page_index: int, asset_dir: Path
) -> list[dict]:
    """Extracts every visible (non-mask) raster image on the page, saving
    each occurrence's bytes into asset_dir and returning its bbox."""
    all_images = page.get_images(full=True)
    mask_xrefs = {img[1] for img in all_images if img[1]}

    results = []
    for img in all_images:
        xref = img[0]
        if xref in mask_xrefs:
            continue
        try:
            rects = page.get_image_rects(xref)
        except ValueError:
            continue
        if not rects:
            continue
        try:
            extracted = fitz_doc.extract_image(xref)
        except Exception:
            continue
        ext = extracted.get("ext", "png")
        image_bytes = extracted["image"]
        for rect in rects:
            asset_id = f"{uuid.uuid4().hex}.{ext}"
            (asset_dir / asset_id).write_bytes(image_bytes)
            results.append({"bbox": (rect.x0, rect.y0, rect.x1, rect.y1), "asset_id": asset_id})
    return results


def page_data(
    fitz_doc: fitz.Document, plumber_doc, page_index: int, asset_path: Path
) -> tuple[list[dict], list[tuple[tuple, Table]], list[dict], tuple[float, float]]:
    """Extract one page's raw text blocks, tables, images and point size.

    Split out from the full normalizer so the per-page router
    (app.pipeline.normalize.pdf_router) can extract only the pages it keeps
    native, while the rest of that document goes to Textract. Both docs must be
    open (tables come from pdfplumber, images from PyMuPDF)."""
    fitz_page = fitz_doc[page_index]
    raw_text = _raw_text_blocks(fitz_page)
    tables = _extract_page_tables(plumber_doc.pages[page_index], page_index)
    images = _extract_page_images(fitz_doc, fitz_page, page_index, asset_path)
    return raw_text, tables, images, (fitz_page.rect.width, fitz_page.rect.height)


def compute_heading_context(
    raw_text_per_page: list[list[dict]],
) -> tuple[float | None, dict[float, int]]:
    """Derive the heading size threshold and per-size heading levels from a set
    of pages' raw text.

    body_size is the font size covering the MOST characters (not the most
    blocks -- a one-line heading must not outvote a fifteen-line paragraph). In
    a hybrid document this is computed across the NATIVE pages ONLY (Section
    6.1); headings on Textract pages come from LAYOUT_TITLE/SECTION_HEADER."""
    size_char_counts: Counter[float] = Counter()
    for raw_text in raw_text_per_page:
        for entry in raw_text:
            size_char_counts[entry["size"]] += len(entry["text"])

    body_size = size_char_counts.most_common(1)[0][0] if size_char_counts else None
    heading_threshold = body_size * _HEADING_SIZE_RATIO if body_size else None

    heading_sizes: set[float] = set()
    if heading_threshold is not None:
        for raw_text in raw_text_per_page:
            for entry in raw_text:
                if entry["size"] >= heading_threshold:
                    heading_sizes.add(entry["size"])
    heading_levels = {size: level for level, size in enumerate(sorted(heading_sizes, reverse=True), start=1)}
    return heading_threshold, heading_levels


def build_native_page_blocks(
    page_index: int,
    width: float,
    height: float,
    raw_text: list[dict],
    tables: list[tuple[tuple, Table]],
    images: list[dict],
    heading_threshold: float | None,
    heading_levels: dict[float, int],
) -> list[Block]:
    """Turn one native page's extracted data into UDM Blocks, in reading order.

    `reading_order` is set locally (0..n within the page); the caller renumbers
    it globally across the document."""
    entries: list[dict] = []

    table_bboxes = [bbox for bbox, _ in tables]
    for entry in raw_text:
        if any(_overlap_ratio(entry["bbox"], tb) >= _TABLE_OVERLAP_THRESHOLD for tb in table_bboxes):
            continue
        is_heading = heading_threshold is not None and entry["size"] >= heading_threshold
        entries.append(
            {
                "bbox": entry["bbox"],
                "type": BlockType.HEADING if is_heading else BlockType.PARAGRAPH,
                "hierarchy_level": heading_levels.get(entry["size"], 0) if is_heading else 0,
                "typography": Typography(
                    font_family=entry["font"],
                    font_size=entry["size"],
                    is_bold=entry["is_bold"],
                    is_italic=entry["is_italic"],
                    color_hex=entry["color_hex"],
                    script=_detect_script(entry["text"]),
                ),
                "text": entry["text"],
                "table": None,
                "image_asset_id": None,
            }
        )

    for bbox, table in tables:
        entries.append(
            {
                "bbox": bbox,
                "type": BlockType.TABLE,
                "hierarchy_level": 0,
                "typography": None,
                "text": None,
                "table": table,
                "image_asset_id": None,
            }
        )

    for image in images:
        x0, y0, x1, y1 = image["bbox"]
        center_y = (y0 + y1) / 2
        is_signature = height > 0 and center_y >= height * _SIGNATURE_ZONE_START
        entries.append(
            {
                "bbox": image["bbox"],
                "type": BlockType.SIGNATURE if is_signature else BlockType.IMAGE,
                "hierarchy_level": 0,
                "typography": None,
                "text": None,
                "table": None,
                "image_asset_id": image["asset_id"],
            }
        )

    entries.sort(key=lambda e: (e["bbox"][1], e["bbox"][0]))

    blocks: list[Block] = []
    for reading_order, entry in enumerate(entries):
        x0, y0, x1, y1 = entry["bbox"]

        # Clamp block bbox to page dimensions
        x0 = max(0.0, min(x0, width))
        y0 = max(0.0, min(y0, height))
        x1 = max(0.0, min(x1, width))
        y1 = max(0.0, min(y1, height))
        if x1 <= x0: x1 = x0 + 0.1
        if y1 <= y0: y1 = y0 + 0.1

        if entry["table"]:
            tb = entry["table"]
            tx0 = max(0.0, min(tb.bbox.x0, width))
            ty0 = max(0.0, min(tb.bbox.y0, height))
            tx1 = max(0.0, min(tb.bbox.x1, width))
            ty1 = max(0.0, min(tb.bbox.y1, height))
            if tx1 <= tx0: tx1 = tx0 + 0.1
            if ty1 <= ty0: ty1 = ty0 + 0.1
            tb.bbox = BoundingBox(page_index=page_index, x0=tx0, y0=ty0, x1=tx1, y1=ty1)

            for cell in tb.cells:
                cx0 = max(0.0, min(cell.bbox.x0, width))
                cy0 = max(0.0, min(cell.bbox.y0, height))
                cx1 = max(0.0, min(cell.bbox.x1, width))
                cy1 = max(0.0, min(cell.bbox.y1, height))
                if cx1 <= cx0: cx1 = cx0 + 0.1
                if cy1 <= cy0: cy1 = cy0 + 0.1
                cell.bbox = BoundingBox(page_index=page_index, x0=cx0, y0=cy0, x1=cx1, y1=cy1)

        blocks.append(
            Block(
                id=str(uuid.uuid4()),
                type=entry["type"],
                bbox=BoundingBox(page_index=page_index, x0=x0, y0=y0, x1=x1, y1=y1),
                typography=entry["typography"],
                reading_order=reading_order,
                hierarchy_level=entry["hierarchy_level"],
                is_critical=entry["type"] in (BlockType.TABLE, BlockType.SIGNATURE),
                text=entry["text"],
                table=entry["table"],
                image_asset_id=entry["image_asset_id"],
            )
        )

    return blocks


def merge_span_typography(fitz_page: fitz.Page, blocks: list[Block]) -> None:
    """The NATIVE+COMPLEX typography merge (V2 Section 4.6).

    A native page routed to Textract for STRUCTURE still carries real PyMuPDF
    spans with real fonts -- and Textract reports no font information at all,
    so the mapper could only estimate geometrically (always Helvetica, never
    italic). This overlays the truth: each mapped text block adopts the
    dominant (most characters) typography of the spans whose centers fall
    inside its rect. Merge is by bbox containment; where the two disagree,
    PyMuPDF wins on TYPOGRAPHY and Textract keeps STRUCTURE and reading order
    -- strictly better than either alone.

    Mutates `blocks` in place. A block containing no spans (e.g. text inside a
    figure raster on an otherwise-native page) keeps its geometric estimate.
    """
    spans: list[tuple[float, float, tuple, int]] = []
    for raw_block in fitz_page.get_text("dict")["blocks"]:
        if raw_block.get("type") != 0:
            continue
        for line in raw_block["lines"]:
            for span in line["spans"]:
                text = span["text"]
                if not text.strip():
                    continue
                x0, y0, x1, y1 = span["bbox"]
                key = (span["font"], round(span["size"], 1), span["flags"], span["color"])
                spans.append(((x0 + x1) / 2, (y0 + y1) / 2, key, len(text)))
    if not spans:
        return

    for block in blocks:
        if block.type in (BlockType.IMAGE, BlockType.SIGNATURE) or block.table is not None:
            continue
        box = block.bbox
        weights: Counter[tuple] = Counter()
        for cx, cy, key, weight in spans:
            if box.x0 <= cx <= box.x1 and box.y0 <= cy <= box.y1:
                weights[key] += weight
        if not weights:
            continue
        font, size, flags, color = weights.most_common(1)[0][0]
        block.typography = Typography(
            font_family=font,
            font_size=size,
            is_bold=bool(flags & _TEXT_FLAG_BOLD),
            is_italic=bool(flags & _TEXT_FLAG_ITALIC),
            color_hex=_color_to_hex(color),
            script=_detect_script(block.text or ""),
        )


def normalize_native_pdf(file_path: str, doc_id: str, asset_dir: str) -> UDMDocument:
    """Normalize an all-native PDF into a UDMDocument.

    A thin wrapper over the shared helpers (page_data / compute_heading_context /
    build_native_page_blocks); the per-page router uses those same helpers for
    the native pages of a hybrid document. `asset_dir` must exist or be
    creatable; extracted images/signatures are written there.
    """
    asset_path = Path(asset_dir)
    asset_path.mkdir(parents=True, exist_ok=True)

    with fitz.open(file_path) as fitz_doc:
        if fitz_doc.page_count == 0:
            raise ValueError(f"PDF has no pages: {file_path}")

        with pdfplumber.open(file_path) as plumber_doc:
            per_page = [page_data(fitz_doc, plumber_doc, i, asset_path) for i in range(fitz_doc.page_count)]

        heading_threshold, heading_levels = compute_heading_context([raw for raw, _, _, _ in per_page])

        pages: list[Page] = []
        reading_order = 0
        for page_index, (raw_text, tables, images, (width, height)) in enumerate(per_page):
            blocks = build_native_page_blocks(
                page_index, width, height, raw_text, tables, images, heading_threshold, heading_levels
            )
            for block in blocks:
                block.reading_order = reading_order
                reading_order += 1
            pages.append(
                Page(
                    index=page_index,
                    width=width,
                    height=height,
                    blocks=blocks,
                    source_index=page_index,
                    is_scanned=False,
                )
            )

    document = UDMDocument(
        doc_id=doc_id,
        source_type="native_pdf",
        pages=pages,
        asset_dir=str(asset_path),
        source_pdf=file_path,
    )
    validate_udm(document)
    return document
