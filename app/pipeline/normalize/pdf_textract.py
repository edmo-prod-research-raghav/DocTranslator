"""Phase 2 -- Normalization: PDF -> UDM via Amazon Textract (Section 4, 6).

Replaces the Tesseract/OpenCV/img2table OCR stack for scanned input. For each
page it rasterizes with PyMuPDF, sends the image to the configured
document-analysis backend (app/services/ocr -> Textract), and maps the analyzed
structure to UDM Blocks (ocr_mapper). We are buying STRUCTURE -- reading order,
tables, signatures -- not merely characters, which is the whole reason to prefer
Textract's layout model over the per-word OCR it replaces.

The point<->pixel geometry cancels the DPI out (Section 4.3), so the UDM page is
sized from `page.rect` (points) while Textract sees a 200-DPI raster, and the
two agree by construction.

Cost discipline (Section 4.7): every call is cached to `<job>/textract/` by the
backend, and the document is rejected past MAX_OCR_PAGES BEFORE any call is made,
so a large upload cannot run up a surprise bill. Backends are injectable
(`backend=...`) so tests drive the whole path with a FakeTextractAnalyzer and
never reach AWS.
"""

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fitz  # PyMuPDF
from loguru import logger

from app.core.config import settings
from app.models.udm import Block, Page, UDMDocument, validate_udm
from app.pipeline import language_gate
from app.pipeline.language_gate import ScannedPageReport
from app.pipeline.normalize.ocr_mapper import map_ocr_page
from app.services.ocr import (
    DocumentAnalysisBackend,
    OcrPage,
    PageRaster,
    get_backend,
    rasterize_page,
)

_DEFAULT_COLOR_HEX = "#000000"

# Per-page calls run in a small thread pool (Section 4.7): sync AnalyzeDocument
# is one page per call at 2-4s each, so a serial 50-page document would hold a
# worker thread for minutes. The pool is a PROCESS-WIDE singleton, shared by
# every concurrent job: it caps total Textract concurrency (kind to throttling
# quotas) and keeps its threads -- and the per-thread boto3 clients the backend
# caches (see textract_backend._client_for) -- alive across jobs instead of
# paying client construction on every upload.
_OCR_WORKERS = 4

_pool_lock = threading.Lock()
_pool: ThreadPoolExecutor | None = None

# Early document rejection: once at least this many gated pages have been
# analyzed and EVERY one of them is unreadable text, stop paying -- the
# document-level gate would reject it anyway.
_EARLY_GATE_MIN_PAGES = 4


def _ocr_pool() -> ThreadPoolExecutor:
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = ThreadPoolExecutor(max_workers=_OCR_WORKERS, thread_name_prefix="textract")
        return _pool


def analyze_pages(
    fitz_doc: fitz.Document,
    page_indices: list[int],
    backend: DocumentAnalysisBackend | None,
    cache_dir: Path,
    *,
    gate_language: set[int] | None = None,
    has_other_text: bool = False,
) -> tuple[dict[int, tuple[PageRaster, OcrPage]], dict[int, ScannedPageReport]]:
    """Rasterize and analyze `page_indices`.

    Returns ({index: (raster, page)}, {index: gate report}) -- the reports cover
    exactly the `gate_language` indices, and the CALLER makes the document-level
    readability decision (language_gate.assert_scanned_document_readable),
    because only the caller knows whether the document reads fine elsewhere.
    `has_other_text=True` (the document has native/converted pages with a real
    text layer) disables the early stop below -- such a document is NEVER
    rejected by the scanned gate, so stopping early would be wrong.

    Rasterization stays on the CALLING thread (PyMuPDF documents are not
    thread-safe); only the remote analyze calls fan out on the shared pool,
    `_OCR_WORKERS` at a time. Work proceeds in WAVES with one early-stop check
    between them: if every gated page analyzed so far (>= _EARLY_GATE_MIN_PAGES
    of them) is unreadable text, the document is doomed and the remaining pages
    are not paid for. A backend passed in (a test fake) is shared across
    threads as-is; the default backend is thread-safe by construction (one
    boto3 client per pool thread, cached inside the backend).
    """
    gate_language = gate_language or set()
    results: dict[int, tuple[PageRaster, OcrPage]] = {}
    reports: dict[int, ScannedPageReport] = {}
    if not page_indices:
        return results, reports

    analyzer = backend if backend is not None else get_backend(cache_dir=str(cache_dir))
    pool = _ocr_pool()

    ordered = sorted(page_indices)
    for wave_start in range(0, len(ordered), _OCR_WORKERS):
        wave = ordered[wave_start : wave_start + _OCR_WORKERS]
        rasters = [rasterize_page(fitz_doc[i], i) for i in wave]  # main thread
        for index, raster, ocr_page in zip(wave, rasters, pool.map(analyzer.analyze_page, rasters)):
            results[index] = (raster, ocr_page)
            if index in gate_language:
                reports[index] = language_gate.scanned_page_report(ocr_page, raster)

        # Early stop: enough evidence, all of it bad -> the document-level gate
        # is certain to reject; do not pay for the rest (Section 4.7 discipline).
        if (
            not has_other_text
            and len(reports) >= _EARLY_GATE_MIN_PAGES
            and all(r.unreadable_text for r in reports.values())
        ):
            language_gate.assert_scanned_document_readable(list(reports.values()), has_other_text=False)

    return results, reports


def map_analyzed_page(
    fitz_page: fitz.Page,
    raster: PageRaster,
    ocr_page: OcrPage,
    *,
    sample_color: bool = True,
) -> list[Block]:
    """Map one already-analyzed page to UDM Blocks (local reading order).
    Shared by this normalizer and the per-page router, so a Textract-routed
    page is built identically whether the whole document is scanned or only
    this page is."""
    color_sampler = _make_color_sampler(fitz_page, raster.dpi) if sample_color else None
    return map_ocr_page(ocr_page, color_sampler=color_sampler)


def textract_page_blocks(
    fitz_page: fitz.Page,
    page_index: int,
    analyzer: DocumentAnalysisBackend,
    *,
    sample_color: bool = True,
    gate_language: bool = False,
) -> list[Block]:
    """Rasterize, analyze, and map ONE page -- the single-page convenience over
    `analyze_pages` + `map_analyzed_page` (kept for callers/tests that drive a
    page at a time).

    `gate_language=True` (used for genuinely scanned pages) rejects a page that
    clearly has ink but Textract could not read -- the signature of an
    unsupported non-Latin script (Section 8.1)."""
    raster = rasterize_page(fitz_page, page_index)
    ocr_page = analyzer.analyze_page(raster)
    if gate_language:
        language_gate.assert_scanned_readable(ocr_page, raster)
    return map_analyzed_page(fitz_page, raster, ocr_page, sample_color=sample_color)


def normalize_textract_pdf(
    file_path: str,
    doc_id: str,
    asset_dir: str,
    *,
    backend: DocumentAnalysisBackend | None = None,
) -> UDMDocument:
    """Normalize a PDF into a UDMDocument using the Textract document-analysis
    backend, one UDM page per PDF page.

    `backend` defaults to the configured OCR provider (needs boto3 + AWS
    credentials); pass one explicitly to test without AWS.
    """
    asset_path = Path(asset_dir)
    asset_path.mkdir(parents=True, exist_ok=True)
    # The backend caches raw responses under the job dir (asset_dir is
    # <job>/assets). Provider-neutral folder; each backend namespaces a
    # per-provider subfolder inside it (textract/ vs azure/) so their
    # same-named, differently-shaped page caches never collide.
    cache_dir = asset_path.parent / "ocr_cache"

    with fitz.open(file_path) as doc:
        if doc.page_count == 0:
            raise ValueError(f"PDF has no pages: {file_path}")
        if doc.page_count > settings.MAX_OCR_PAGES:
            # Reject BEFORE any billed call (Section 4.7).
            raise ValueError(
                f"{file_path} has {doc.page_count} pages, over MAX_OCR_PAGES="
                f"{settings.MAX_OCR_PAGES}; refusing before any Textract call is made"
            )

        all_indices = list(range(doc.page_count))
        analyzed, gate_reports = analyze_pages(
            doc, all_indices, backend, cache_dir, gate_language=set(all_indices)
        )
        # Document-level readability decision (Section 8.1): reject only when
        # NOTHING in the document reads -- a photo page inside a readable scan
        # is preserved untouched, never grounds for a 422.
        language_gate.assert_scanned_document_readable(list(gate_reports.values()), has_other_text=False)

        pages: list[Page] = []
        reading_order = 0
        for page_index, fitz_page in enumerate(doc):
            raster, ocr_page = analyzed[page_index]
            blocks = map_analyzed_page(fitz_page, raster, ocr_page)

            # Renumber reading_order globally, so it is unique across the document.
            for block in blocks:
                block.reading_order = reading_order
                reading_order += 1

            pages.append(
                Page(
                    index=page_index,
                    width=fitz_page.rect.width,
                    height=fitz_page.rect.height,
                    blocks=blocks,
                    source_index=page_index,
                    is_scanned=True,
                    ocr_structured=True,
                )
            )

    document = UDMDocument(
        doc_id=doc_id,
        source_type="scanned_pdf",
        pages=pages,
        asset_dir=str(asset_path),
        source_pdf=file_path,
    )
    validate_udm(document)
    logger.info(f"textract normalize: {len(pages)} page(s), {reading_order} block(s) from {file_path}")
    return document


def _make_color_sampler(page: fitz.Page, dpi: int):
    """Build a sampler mapping an absolute (points) bbox to the hex colour of the
    region's darkest decile of pixels -- i.e. its ink, which recovers red stamps
    and blue headings that Textract cannot report (Section 4.6). Rasterizes the
    page ONCE at the same DPI Textract saw, so point<->pixel coordinates line up.
    Returns None (callers fall back to #000000) if numpy is unavailable or the
    raster cannot be built."""
    try:
        import numpy as np

        pixmap = page.get_pixmap(dpi=dpi, colorspace=fitz.csRGB, alpha=False)
        arr = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(pixmap.height, pixmap.width, 3)
    except Exception as exc:  # numpy missing, or an odd page -- colour is optional
        logger.debug(f"colour sampling unavailable ({exc}); defaulting to {_DEFAULT_COLOR_HEX}")
        return None

    scale = dpi / 72.0
    height, width = arr.shape[:2]

    def sample(bbox: tuple[float, float, float, float]) -> str:
        try:
            x0 = max(0, min(int(bbox[0] * scale), width - 1))
            y0 = max(0, min(int(bbox[1] * scale), height - 1))
            x1 = max(x0 + 1, min(int(bbox[2] * scale), width))
            y1 = max(y0 + 1, min(int(bbox[3] * scale), height))
            region = arr[y0:y1, x0:x1].reshape(-1, 3)
            if region.size == 0:
                return _DEFAULT_COLOR_HEX
            luminance = region.mean(axis=1)
            decile = max(1, luminance.size // 10)
            darkest = region[luminance.argsort()[:decile]].mean(axis=0)
            return f"#{int(darkest[0]):02x}{int(darkest[1]):02x}{int(darkest[2]):02x}"
        except Exception:
            return _DEFAULT_COLOR_HEX

    return sample
