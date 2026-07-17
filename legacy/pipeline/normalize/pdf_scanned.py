"""Phase 2 -- Normalization: scanned PDF -> UDM (OpenCV + Tesseract + img2table).

Converts a PDF already classified as "scanned_pdf" (app.pipeline.identify)
into a populated UDMDocument. Unlike a standalone image, a scanned PDF's
page geometry is already known exactly (in points, from the PDF itself)
-- each page is rasterized at a fixed DPI purely to give Tesseract/OpenCV
something to work with, and every OCR result is converted back from
pixel space into that real page's point space.

All OCR/table/signature extraction is delegated to the shared
app.pipeline.normalize.ocr pipeline (Section 4 Phase 2 / Section 5.1);
this module's job is just page rasterization and pixel-to-point
conversion, plus the same heading-vs-paragraph sizing heuristic used by
native PDF normalization (computed across the whole document, not per
page, so heading levels are comparable across pages).
"""

import io
import uuid
from collections import Counter
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image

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
from app.pipeline.normalize import ocr
from app.pipeline.normalize.table_detector import Img2TableDetector

# Resolution used to rasterize each PDF page for OCR. High enough for
# reliable Tesseract accuracy without being needlessly slow.
_RASTER_DPI = 200

_HEADING_HEIGHT_RATIO = 1.15
_DEFAULT_FONT_FAMILY = "Helvetica"
_DEFAULT_COLOR_HEX = "#000000"


def _render_page(page: fitz.Page) -> Image.Image:
    pixmap = page.get_pixmap(dpi=_RASTER_DPI)
    return Image.open(io.BytesIO(pixmap.tobytes("png")))


def normalize_scanned_pdf(file_path: str, doc_id: str, asset_dir: str) -> UDMDocument:
    """Normalize a scanned PDF into a UDMDocument, one UDM page per PDF page."""
    asset_path = Path(asset_dir)
    asset_path.mkdir(parents=True, exist_ok=True)

    with fitz.open(file_path) as doc:
        if doc.page_count == 0:
            raise ValueError(f"PDF has no pages: {file_path}")

        page_sizes: list[tuple[float, float]] = []
        page_images: list[Image.Image] = []
        ocr_results: list[ocr.OcrPageResult] = []

        for page in doc:
            page_sizes.append((page.rect.width, page.rect.height))
            rendered = _render_page(page)
            table_detector = Img2TableDetector()
            result = ocr.ocr_page(rendered, table_detector=table_detector)
            page_images.append(rendered)
            ocr_results.append(result)

    # Body-text height computed across the WHOLE document (not per page),
    # so heading detection is consistent across pages -- same convention
    # as native PDF normalization's document-wide body_size.
    char_weighted_heights: Counter[float] = Counter()
    for result in ocr_results:
        for block in result.blocks:
            char_weighted_heights[round(block.avg_word_height, 1)] += len(block.text)
    body_height = char_weighted_heights.most_common(1)[0][0] if char_weighted_heights else None
    heading_threshold = body_height * _HEADING_HEIGHT_RATIO if body_height else None

    languages = Counter(result.iso_language for result in ocr_results if result.iso_language)

    pages: list[Page] = []
    reading_order = 0
    for page_index, ((page_width, page_height), rendered, result) in enumerate(
        zip(page_sizes, page_images, ocr_results)
    ):
        scale_x = page_width / rendered.width
        scale_y = page_height / rendered.height

        entries: list[dict] = []

        for block in result.blocks:
            x0, y0, x1, y1 = block.bbox
            is_heading = heading_threshold is not None and block.avg_word_height >= heading_threshold
            entries.append(
                {
                    "bbox": (x0 * scale_x, y0 * scale_y, x1 * scale_x, y1 * scale_y),
                    "type": BlockType.HEADING if is_heading else BlockType.PARAGRAPH,
                    "hierarchy_level": 1 if is_heading else 0,
                    "typography": Typography(
                        font_family=_DEFAULT_FONT_FAMILY,
                        font_size=block.avg_word_height * scale_y,
                        is_bold=False,
                        is_italic=False,
                        color_hex=_DEFAULT_COLOR_HEX,
                        script=result.script,
                    ),
                    "text": block.text,
                    "table": None,
                    "image_asset_id": None,
                    "is_critical": False,
                }
            )

        for table in result.tables:
            tx0, ty0, tx1, ty1 = table.bbox
            cells = [
                TableCell(
                    row=cell.row,
                    col=cell.col,
                    row_span=1,
                    col_span=cell.col_span,
                    text=cell.text,
                    bbox=BoundingBox(
                        page_index=page_index,
                        x0=cell.bbox[0] * scale_x,
                        y0=cell.bbox[1] * scale_y,
                        x1=cell.bbox[2] * scale_x,
                        y1=cell.bbox[3] * scale_y,
                    ),
                )
                for cell in table.cells
            ]
            table_bbox = BoundingBox(
                page_index=page_index, x0=tx0 * scale_x, y0=ty0 * scale_y, x1=tx1 * scale_x, y1=ty1 * scale_y
            )
            entries.append(
                {
                    "bbox": (tx0 * scale_x, ty0 * scale_y, tx1 * scale_x, ty1 * scale_y),
                    "type": BlockType.TABLE,
                    "hierarchy_level": 0,
                    "typography": None,
                    "text": None,
                    "table": Table(bbox=table_bbox, cells=cells),
                    "image_asset_id": None,
                    "is_critical": True,
                }
            )

        if result.signature is not None:
            sx0, sy0, sx1, sy1 = result.signature.bbox
            sx0 = max(0, min(sx0, rendered.width))
            sy0 = max(0, min(sy0, rendered.height))
            sx1 = max(0, min(sx1, rendered.width))
            sy1 = max(0, min(sy1, rendered.height))
            if sx1 <= sx0: sx1 = sx0 + 1
            if sy1 <= sy0: sy1 = sy0 + 1
            crop_box = (int(sx0), int(sy0), int(sx1), int(sy1))
            asset_id = f"{uuid.uuid4().hex}.png"
            rendered.crop(crop_box).save(asset_path / asset_id, format="PNG")
            entries.append(
                {
                    "bbox": (sx0 * scale_x, sy0 * scale_y, sx1 * scale_x, sy1 * scale_y),
                    "type": BlockType.SIGNATURE,
                    "hierarchy_level": 0,
                    "typography": None,
                    "text": None,
                    "table": None,
                    "image_asset_id": asset_id,
                    "is_critical": True,
                }
            )

        entries.sort(key=lambda e: (e["bbox"][1], e["bbox"][0]))

        blocks: list[Block] = []
        for entry in entries:
            x0, y0, x1, y1 = entry["bbox"]
            
            # Clamp to page dimensions and prevent degenerate bboxes
            x0 = max(0.0, min(x0, page_width))
            y0 = max(0.0, min(y0, page_height))
            x1 = max(0.0, min(x1, page_width))
            y1 = max(0.0, min(y1, page_height))
            if x1 <= x0: x1 = x0 + 0.1
            if y1 <= y0: y1 = y0 + 0.1
            
            if entry["table"]:
                tb = entry["table"]
                tx0 = max(0.0, min(tb.bbox.x0, page_width))
                ty0 = max(0.0, min(tb.bbox.y0, page_height))
                tx1 = max(0.0, min(tb.bbox.x1, page_width))
                ty1 = max(0.0, min(tb.bbox.y1, page_height))
                if tx1 <= tx0: tx1 = tx0 + 0.1
                if ty1 <= ty0: ty1 = ty0 + 0.1
                tb.bbox = BoundingBox(page_index=page_index, x0=tx0, y0=ty0, x1=tx1, y1=ty1)
                
                for cell in tb.cells:
                    cx0 = max(0.0, min(cell.bbox.x0, page_width))
                    cy0 = max(0.0, min(cell.bbox.y0, page_height))
                    cx1 = max(0.0, min(cell.bbox.x1, page_width))
                    cy1 = max(0.0, min(cell.bbox.y1, page_height))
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
                    is_critical=entry["is_critical"],
                    text=entry["text"],
                    table=entry["table"],
                    image_asset_id=entry["image_asset_id"],
                )
            )
            reading_order += 1

        pages.append(Page(
            index=page_index,
            width=page_width,
            height=page_height,
            blocks=blocks,
            source_index=page_index,
            is_scanned=True,
        ))

    document = UDMDocument(
        doc_id=doc_id,
        source_type="scanned_pdf",
        source_language=languages.most_common(1)[0][0] if languages else None,
        pages=pages,
        asset_dir=str(asset_path),
        source_pdf=file_path,
    )
    validate_udm(document)
    return document
