"""Rasterize a PDF page to image bytes for a sync AnalyzeDocument call (Section 4.2).

Sync AnalyzeDocument with the `Bytes` field accepts PNG/JPEG only, 5 MB max, one
page per call, and Textract wants >= 150 DPI for good accuracy. That is a narrow
band, so this walks a short escalation ladder to stay under 5 MB without
dropping below a legible DPI:

    PNG @200dpi  ->  JPEG q88 @200dpi  ->  drop DPI (150, 120) as JPEG

JPEG is tried BEFORE dropping DPI, deliberately: a JPEG-q88 200-DPI page (~350
KB) OCRs better than a 120-DPI PNG, so in practice the DPI rung is never reached.
A clean US-Letter scan PNGs to well under a megabyte; the JPEG rung exists for
noisy colour scans that can PNG to 6-8 MB.

DO NOT deskew, binarize, or crop. Any geometric preprocessing breaks the
geometry mapping (geometry.py assumes the raster fills the page rect exactly, so
the DPI cancels out), and Textract's own preprocessing is better than ours.
`page.rect` -- not `page.mediabox` -- gives the point dimensions, so rotation and
cropbox are honoured.
"""

import fitz
from loguru import logger

from app.services.ocr.base import PageRaster

# Sync AnalyzeDocument inline-bytes ceiling.
_SYNC_BYTES_LIMIT = 5 * 1024 * 1024
_PRIMARY_DPI = 200
_JPEG_QUALITY = 88
# Only reached on a scan too heavy for JPEG-q88 at 200 DPI -- still >= Textract's
# 150 DPI floor where possible, then a last 120 DPI rung.
_FALLBACK_DPIS = (150, 120)

# Textract rejects images over 10,000 pixels on a side outright. A normal paper
# page never gets near this at 200 DPI (US Letter = 1700x2200), but a PDF page
# is allowed to be ANY size in points -- a CAD sheet or poster at 5,000pt would
# rasterize to ~14,000px and crash the call before extraction began. So the DPI
# is capped so the LONG side stays under the limit (with headroom), whatever the
# page's physical size.
_MAX_DIM_PX = 9_500

# Past the fixed rungs, keep shrinking geometrically rather than giving up: a
# blurry-but-delivered page beats an AWS ValidationException. 40 DPI is the
# floor -- below that the raster is unreadable to Textract anyway.
_DYNAMIC_SHRINK = 0.7
_MIN_DPI = 40
_LAST_RESORT_JPEG_QUALITY = 60


def rasterize_page(
    page: fitz.Page, page_index: int | None = None, max_bytes: int = _SYNC_BYTES_LIMIT
) -> PageRaster:
    """Rasterize `page` to a PageRaster whose bytes fit `max_bytes` and whose
    pixel dimensions fit Textract's 10,000px side limit.

    The returned PageRaster records the page's POINT dimensions (from page.rect,
    DPI-independent) so downstream geometry is correct regardless of which DPI
    rung was used.
    """
    rect = page.rect
    width_pt, height_pt = float(rect.width), float(rect.height)
    index = page.number if page_index is None else page_index

    def _raster(image_bytes: bytes, media_type: str, dpi: int) -> PageRaster:
        return PageRaster(
            image_bytes=image_bytes,
            media_type=media_type,
            page_width_pt=width_pt,
            page_height_pt=height_pt,
            dpi=dpi,
            page_index=index,
        )

    # Dimension cap: the DPI at which the page's LONG side hits _MAX_DIM_PX.
    # For normal paper this leaves _PRIMARY_DPI untouched; for an oversized
    # page it lowers the whole ladder uniformly (uniform scale -- geometry.py's
    # normalized mapping is unaffected).
    long_side_pt = max(width_pt, height_pt, 1.0)
    base_dpi = min(_PRIMARY_DPI, int(_MAX_DIM_PX * 72.0 / long_side_pt))
    base_dpi = max(base_dpi, 1)
    if base_dpi < _PRIMARY_DPI:
        logger.warning(
            f"page {index}: {width_pt:.0f}x{height_pt:.0f}pt is oversized; rasterizing at "
            f"{base_dpi} DPI to stay under Textract's {_MAX_DIM_PX + 500}px side limit"
        )

    # Rung 1: PNG at full (capped) DPI -- lossless, best for clean scans.
    pixmap = page.get_pixmap(dpi=base_dpi, alpha=False)
    png = pixmap.tobytes("png")
    if len(png) <= max_bytes:
        return _raster(png, "image/png", base_dpi)

    # Rung 2: JPEG at full DPI -- try before sacrificing resolution.
    jpg = pixmap.tobytes("jpg", jpg_quality=_JPEG_QUALITY)
    if len(jpg) <= max_bytes:
        return _raster(jpg, "image/jpeg", base_dpi)

    # Rung 3: drop DPI, staying JPEG -- the fixed rungs, then geometric descent
    # to the floor. Delivering a coarse raster is strictly better than sending
    # an oversized payload for AWS to reject.
    dynamic: list[int] = []
    dpi = base_dpi
    while int(dpi * _DYNAMIC_SHRINK) >= _MIN_DPI:
        dpi = int(dpi * _DYNAMIC_SHRINK)
        dynamic.append(dpi)
    ladder = [d for d in (*_FALLBACK_DPIS, *dynamic) if d < base_dpi]
    ladder = sorted(set(ladder), reverse=True)

    for dpi in ladder:
        pixmap = page.get_pixmap(dpi=dpi, alpha=False)
        jpg = pixmap.tobytes("jpg", jpg_quality=_JPEG_QUALITY)
        if len(jpg) <= max_bytes:
            logger.warning(
                f"page {index}: dropped to {dpi} DPI to fit the "
                f"{max_bytes // (1024 * 1024)}MB sync cap"
            )
            return _raster(jpg, "image/jpeg", dpi)

    # Last resort: floor DPI at reduced JPEG quality.
    pixmap = page.get_pixmap(dpi=_MIN_DPI, alpha=False)
    jpg = pixmap.tobytes("jpg", jpg_quality=_LAST_RESORT_JPEG_QUALITY)
    if len(jpg) <= max_bytes:
        logger.warning(f"page {index}: last-resort raster at {_MIN_DPI} DPI / q{_LAST_RESORT_JPEG_QUALITY}")
        return _raster(jpg, "image/jpeg", _MIN_DPI)

    # Truly nothing fit (a pathological page). Send the smallest we produced and
    # let Textract reject it with a clear error rather than silently truncating.
    logger.error(
        f"page {index}: even {_MIN_DPI} DPI JPEG is {len(jpg)} bytes, over the "
        f"{max_bytes} byte cap; sending anyway"
    )
    return _raster(jpg, "image/jpeg", _MIN_DPI)
