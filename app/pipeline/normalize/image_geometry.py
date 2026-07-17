"""Image page-geometry: pixel dimensions -> a page size in points.

A standalone image has no inherent size in points, only pixels, so page
geometry must be synthesized: trust the file's DPI when it states a plausible
one, otherwise infer the paper size from the image's aspect ratio (a property of
the scan, unlike the DPI, which is a guess about the scanner).

This is a pure-PIL cluster with no OCR dependency. It was extracted from the
(now legacy) V1 `normalize/image.py` because the LIVE `source_pdf.wrap_image_as_pdf`
must size the wrapped one-page PDF in the SAME point space, and importing it from
`image.py` used to drag the entire V1 Tesseract stack into the running app at
import time. Keeping it here lets the V1 OCR modules be archived without
touching the live image-upload path.
"""

from PIL import Image
from loguru import logger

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


def page_geometry(pil_image: Image.Image) -> tuple[float, float, float, float]:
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
