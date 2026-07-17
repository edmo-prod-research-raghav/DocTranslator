"""The document-analysis (OCR) layer: one interface, swappable providers.

The pipeline asks this package for *a* document analyzer and gets back whichever
one OCR_PROVIDER names ("textract" or "azure"). It never imports a provider
class, never imports a vendor SDK, and contains no branch on which provider is
in use -- so a layout-capable analyzer can be added, swapped, or removed without
touching the normalization logic. Mirrors app/services/llm/ exactly.

Both built-in analyzers map their own, wildly different, response shapes INTO
the one neutral OcrPage block graph the mapper consumes (Textract arrives in it
almost directly; Azure Document Intelligence's span-based result is rebuilt into
it -- see azure_backend.py), so nothing downstream ever learns which ran.

    from app.services.ocr import DocumentAnalysisBackend, get_backend, rasterize_page

    backend = get_backend(cache_dir=job_textract_dir)   # whatever OCR_PROVIDER says
    page = backend.analyze_page(rasterize_page(pdf_page, page_index))

Layout:
    base.py             the interface + provider-neutral DTOs + errors (UDM-free)
    geometry.py         the one normalized->absolute point conversion
    raster.py           PyMuPDF page -> <=5MB PNG/JPEG bytes
    registry.py         name -> provider, resolved lazily from config
    textract_backend.py the Amazon Textract client (the only boto3 importer)
    azure_backend.py    the Azure Document Intelligence client (the only azure-sdk
                        importer); rebuilds Azure's span-based result into the
                        neutral graph
"""

from app.services.ocr.base import (
    DocumentAnalysisBackend,
    OcrBlock,
    OcrConfigurationError,
    OcrError,
    OcrGeometry,
    OcrPage,
    OcrRelationship,
    PageRaster,
    PermanentOcrError,
    TransientOcrError,
)
from app.services.ocr.geometry import to_absolute_bbox
from app.services.ocr.raster import rasterize_page
from app.services.ocr.registry import available_providers, get_backend, register_provider

__all__ = [
    "DocumentAnalysisBackend",
    "OcrBlock",
    "OcrConfigurationError",
    "OcrError",
    "OcrGeometry",
    "OcrPage",
    "OcrRelationship",
    "PageRaster",
    "PermanentOcrError",
    "TransientOcrError",
    "available_providers",
    "get_backend",
    "rasterize_page",
    "register_provider",
    "to_absolute_bbox",
]
