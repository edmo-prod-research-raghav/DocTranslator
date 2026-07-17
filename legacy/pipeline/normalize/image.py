"""Phase 2 -- Normalization: standalone image -> UDM (OpenCV + Tesseract).

A standalone PNG/JPEG/TIFF is always exactly one UDM page. Unlike a PDF
page, an image has no inherent size in points -- only pixel dimensions --
so page geometry has to be synthesized. Getting that wrong does not corrupt
the content, it just prints it at the wrong physical size: a letter scanned
at 72 DPI but assumed to be 200 DPI comes out as a 3x4 inch document that
looks perfectly correct on screen and is a miniature when printed.

So the DPI is only trusted when the file actually states it. When it does
not -- which is the common case for a PNG, and was the case for the scan
that surfaced this -- the paper size is INFERRED from the image's aspect
ratio instead: a page whose proportions match US Letter is treated as US
Letter, and the pixel dimensions are scaled to fit it. Aspect ratio is a
property of the scan; resolution is a guess about the scanner.

All OCR/table/signature extraction is delegated to the shared
app.pipeline.normalize.ocr pipeline; this module's job is just to
convert that pipeline's pixel-space result into a page's worth of UDM
Blocks in points.
"""

import uuid
from collections import Counter
from pathlib import Path

from loguru import logger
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

# Paper sizes a scanned document plausibly IS, in points. The scan's aspect
# ratio picks between them; portrait and landscape are both considered.
_STANDARD_PAGES: dict[str, tuple[float, float]] = {
    "Letter": (612.0, 792.0),
    "A4": (595.28, 841.89),
    "Legal": (612.0, 1008.0),
    "A3": (841.89, 1190.55),
    "A5": (419.53, 595.28),
}

# A page derived from embedded DPI metadata outside this range is not a page.
# It means the metadata is lying (a thumbnail claiming 600 DPI, a screenshot
# tagged 96) and the aspect-ratio inference is the better answer.
_MIN_PLAUSIBLE_PAGE_PT = 144.0  # 2 inches
_MAX_PLAUSIBLE_PAGE_PT = 2400.0  # ~33 inches

_HEADING_HEIGHT_RATIO = 1.15
_DEFAULT_FONT_FAMILY = "Helvetica"
_DEFAULT_COLOR_HEX = "#000000"


def _stated_dpi(pil_image: Image.Image) -> tuple[float, float] | None:
    """The DPI the file itself claims, or None if it claims nothing usable."""
    dpi = pil_image.info.get("dpi")
    if not dpi:
        return None
    try:
        dpi_x, dpi_y = float(dpi[0]), float(dpi[1])
    except (TypeError, ValueError, IndexError):
        return None
    if dpi_x <= 1.0 or dpi_y <= 1.0:
        return None
    return dpi_x, dpi_y


def _infer_page_size(pixel_width: int, pixel_height: int) -> tuple[float, float, float]:
    """Guess the paper this was scanned from, by shape. Returns
    (page_width, page_height, scale) where scale converts pixels to points.

    The scale is uniform on both axes -- squeezing a scan onto paper of a
    slightly different aspect ratio would stretch the signature image and
    every glyph with it, to fix a problem nobody has.
    """
    if pixel_width <= 0 or pixel_height <= 0:
        return _STANDARD_PAGES["Letter"][0], _STANDARD_PAGES["Letter"][1], 1.0

    aspect = pixel_width / pixel_height

    best_name = "Letter"
    best_size = _STANDARD_PAGES["Letter"]
    best_error = float("inf")
    for name, (width, height) in _STANDARD_PAGES.items():
        for candidate in ((width, height), (height, width)):  # portrait and landscape
            error = abs(aspect - candidate[0] / candidate[1])
            if error < best_error:
                best_error, best_name, best_size = error, name, candidate

    page_width, page_height = best_size
    scale = min(page_width / pixel_width, page_height / pixel_height)
    logger.info(
        f"image has no usable DPI metadata; {pixel_width}x{pixel_height}px matches "
        f"{best_name} by aspect ratio -- rendering a {page_width:.0f}x{page_height:.0f}pt page "
        f"(implied {72.0 / scale:.0f} DPI)"
    )
    return page_width, page_height, scale


def _page_geometry(pil_image: Image.Image) -> tuple[float, float, float, float]:
    """(page_width, page_height, scale_x, scale_y) in points-per-pixel."""
    pixel_width, pixel_height = pil_image.size
    stated = _stated_dpi(pil_image)

    if stated is not None:
        dpi_x, dpi_y = stated
        page_width = pixel_width * 72.0 / dpi_x
        page_height = pixel_height * 72.0 / dpi_y
        if (
            _MIN_PLAUSIBLE_PAGE_PT <= page_width <= _MAX_PLAUSIBLE_PAGE_PT
            and _MIN_PLAUSIBLE_PAGE_PT <= page_height <= _MAX_PLAUSIBLE_PAGE_PT
        ):
            return page_width, page_height, 72.0 / dpi_x, 72.0 / dpi_y
        logger.warning(
            f"image claims {dpi_x:.0f}x{dpi_y:.0f} DPI, which implies an implausible "
            f"{page_width:.0f}x{page_height:.0f}pt page; inferring the paper size instead"
        )

    page_width, page_height, scale = _infer_page_size(pixel_width, pixel_height)
    return page_width, page_height, scale, scale


def normalize_image(file_path: str, doc_id: str, asset_dir: str) -> UDMDocument:
    """Normalize a standalone image into a single-page UDMDocument."""
    asset_path = Path(asset_dir)
    asset_path.mkdir(parents=True, exist_ok=True)

    with Image.open(file_path) as source_image:
        source_image.load()
        pixel_width, pixel_height = source_image.size
        page_width, page_height, scale_x, scale_y = _page_geometry(source_image)

        table_detector = Img2TableDetector()
        result = ocr.ocr_page(source_image, table_detector=table_detector)

        entries: list[dict] = []

        char_weighted_heights: Counter[float] = Counter()
        for block in result.blocks:
            char_weighted_heights[round(block.avg_word_height, 1)] += len(block.text)
        body_height = char_weighted_heights.most_common(1)[0][0] if char_weighted_heights else None
        heading_threshold = body_height * _HEADING_HEIGHT_RATIO if body_height else None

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
                        page_index=0,
                        x0=cell.bbox[0] * scale_x,
                        y0=cell.bbox[1] * scale_y,
                        x1=cell.bbox[2] * scale_x,
                        y1=cell.bbox[3] * scale_y,
                    ),
                )
                for cell in table.cells
            ]
            table_bbox = BoundingBox(
                page_index=0, x0=tx0 * scale_x, y0=ty0 * scale_y, x1=tx1 * scale_x, y1=ty1 * scale_y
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
            sx0 = max(0, min(sx0, pixel_width))
            sy0 = max(0, min(sy0, pixel_height))
            sx1 = max(0, min(sx1, pixel_width))
            sy1 = max(0, min(sy1, pixel_height))
            if sx1 <= sx0: sx1 = sx0 + 1
            if sy1 <= sy0: sy1 = sy0 + 1
            crop_box = (int(sx0), int(sy0), int(sx1), int(sy1))
            asset_id = f"{uuid.uuid4().hex}.png"
            source_image.crop(crop_box).save(asset_path / asset_id, format="PNG")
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
    for reading_order, entry in enumerate(entries):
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
            tb.bbox = BoundingBox(page_index=0, x0=tx0, y0=ty0, x1=tx1, y1=ty1)
            
            for cell in tb.cells:
                cx0 = max(0.0, min(cell.bbox.x0, page_width))
                cy0 = max(0.0, min(cell.bbox.y0, page_height))
                cx1 = max(0.0, min(cell.bbox.x1, page_width))
                cy1 = max(0.0, min(cell.bbox.y1, page_height))
                if cx1 <= cx0: cx1 = cx0 + 0.1
                if cy1 <= cy0: cy1 = cy0 + 0.1
                cell.bbox = BoundingBox(page_index=0, x0=cx0, y0=cy0, x1=cx1, y1=cy1)

        blocks.append(
            Block(
                id=str(uuid.uuid4()),
                type=entry["type"],
                bbox=BoundingBox(page_index=0, x0=x0, y0=y0, x1=x1, y1=y1),
                typography=entry["typography"],
                reading_order=reading_order,
                hierarchy_level=entry["hierarchy_level"],
                is_critical=entry["is_critical"],
                text=entry["text"],
                table=entry["table"],
                image_asset_id=entry["image_asset_id"],
            )
        )

    page = Page(index=0, width=page_width, height=page_height, blocks=blocks)
    document = UDMDocument(
        doc_id=doc_id,
        source_type="image",
        source_language=result.iso_language,
        pages=[page],
        asset_dir=str(asset_path),
    )
    validate_udm(document)
    return document
