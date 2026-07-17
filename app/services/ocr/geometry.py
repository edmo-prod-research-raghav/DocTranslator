"""The ONE normalized-to-absolute geometry conversion (Section 4.3).

Every analyzer bounding box in the system passes through here, and it is kept a
single pure function precisely so it can be unit-tested in isolation -- the plan
calls this out as the one conversion to prove before trusting any Textract
geometry.

Textract returns Geometry.BoundingBox as {Left, Top, Width, Height}, each
NORMALIZED to [0,1] against the raster we sent. Converting to absolute points
against the page's own point dimensions is a plain multiply:

    x0 = Left            * page_width_pt
    y0 = Top             * page_height_pt
    x1 = (Left + Width)  * page_width_pt
    y1 = (Top + Height)  * page_height_pt

Two facts make this correct, and both are easy to get wrong:

  * THE DPI CANCELS OUT. A normalized coordinate times the page's POINT size is
    already in points -- there is no DPI term anywhere in the expression.
    Multiplying by a DPI scale factor "to be safe" is the classic Textract bug
    and produces boxes wrong by a constant ratio. That is exactly why
    PageRaster carries page_width_pt from page.rect (DPI-independent) and this
    function never sees the DPI at all.

  * NO Y-FLIP. Textract's Top grows DOWNWARD, and PyMuPDF/the UDM's y grows
    DOWNWARD -- they already agree. (The old ReportLab renderer had to flip its
    y axis; this path must not, or every box lands mirrored.)

Clamping the result to the page rect is deliberately NOT done here: on a skewed
scan the axis-aligned envelope is legitimately a little loose, and clamping is a
document-model concern the UDM mapper owns (Section 4.4), the same way the PDF
normalizers already clamp. This function stays a pure coordinate transform.
"""

from app.services.ocr.base import OcrGeometry


def to_absolute_bbox(
    geometry: OcrGeometry, page_width_pt: float, page_height_pt: float
) -> tuple[float, float, float, float]:
    """Normalized [0,1] geometry -> absolute (x0, y0, x1, y1) in points."""
    x0 = geometry.left * page_width_pt
    y0 = geometry.top * page_height_pt
    x1 = (geometry.left + geometry.width) * page_width_pt
    y1 = (geometry.top + geometry.height) * page_height_pt
    return x0, y0, x1, y1
