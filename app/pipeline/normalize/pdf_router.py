"""Phase 2 -- the per-page PDF router (Section 6.1).

The single entry point for normalizing ANY PDF, native or scanned or hybrid. It
fixes a live V1 bug: identify.classify_pdf already classifies every page, but the
old pipeline threw that away and ran ONE normalizer for the whole document -- so
a mostly-native PDF with a scanned cover page extracted nothing from the cover
(the "Short Stories in German" case). This routes EACH page independently:

    scanned page (no real text) ............ Textract        (is_scanned=True)
    native page, structurally complex ...... Textract        (is_scanned=False)
    native page, simple prose .............. PyMuPDF extract (is_scanned=False)

A native page sent to Textract is still NATIVE for rendering (`is_scanned=False`)
-- its text is real, so the in-place renderer REDACTS it; only a genuine scan is
covered. Textract is consulted purely for the structure PyMuPDF would shred.

Cost stays bounded three ways: the probe (app.pipeline.probe) keeps simple pages
off Textract entirely; only the pages actually routed to Textract count against
MAX_OCR_PAGES (an all-native document costs nothing and is never rejected); and
the backend caches every response. The backend is injectable so tests drive the
whole router with a fake and never reach AWS.

The document-wide body-size heading heuristic is recomputed across the NATIVE
pages ONLY (Section 6.1); Textract pages get their headings from
LAYOUT_TITLE/SECTION_HEADER inside the mapper.
"""

from pathlib import Path

import fitz  # PyMuPDF
import pdfplumber
from loguru import logger

from app.core.config import settings
from app.models.udm import BlockType, Page, UDMDocument, validate_udm
from app.pipeline import language_gate
from app.pipeline.identify import PageClassification, classify_pdf_page
from app.pipeline.normalize.pdf_native import (
    build_native_page_blocks,
    compute_heading_context,
    merge_span_typography,
    page_data,
)
from app.pipeline.normalize.pdf_textract import analyze_pages, map_analyzed_page
from app.pipeline.probe import probe_page
from app.services.ocr import DocumentAnalysisBackend

_ROUTE_NATIVE = "native"
_ROUTE_TEXTRACT = "textract"


def normalize_pdf(
    file_path: str,
    doc_id: str,
    asset_dir: str,
    *,
    backend: DocumentAnalysisBackend | None = None,
) -> UDMDocument:
    """Normalize a PDF into a UDMDocument, routing each page independently.

    `backend` defaults to the configured OCR provider (needs boto3 + AWS
    credentials); pass one explicitly to test without AWS. Raises if the number
    of pages that actually need Textract exceeds MAX_OCR_PAGES."""
    asset_path = Path(asset_dir)
    asset_path.mkdir(parents=True, exist_ok=True)
    # Provider-neutral cache dir; the backend namespaces a per-provider subfolder
    # inside it (see pdf_textract.normalize_textract_pdf) so a Textract and an
    # Azure run of the same job cannot read each other's page caches.
    cache_dir = asset_path.parent / "ocr_cache"

    with fitz.open(file_path) as fitz_doc:
        if fitz_doc.page_count == 0:
            raise ValueError(f"PDF has no pages: {file_path}")

        # --- Pass 1: classify + probe each page; extract the native ones ---
        routes: list[tuple[str, bool]] = []  # (route, is_scanned)
        native_data: dict[int, tuple] = {}
        any_native = False
        with pdfplumber.open(file_path) as plumber_doc:
            for page_index, fitz_page in enumerate(fitz_doc):
                classification = classify_pdf_page(fitz_page)
                if classification == PageClassification.SCANNED:
                    routes.append((_ROUTE_TEXTRACT, True))
                    continue
                any_native = True
                decision = probe_page(fitz_page)
                if decision.needs_ocr:
                    routes.append((_ROUTE_TEXTRACT, False))
                else:
                    routes.append((_ROUTE_NATIVE, False))
                    native_data[page_index] = page_data(fitz_doc, plumber_doc, page_index, asset_path)

        textract_pages = sum(1 for route, _ in routes if route == _ROUTE_TEXTRACT)
        if textract_pages > settings.MAX_OCR_PAGES:
            raise ValueError(
                f"{file_path} needs Textract on {textract_pages} page(s), over MAX_OCR_PAGES="
                f"{settings.MAX_OCR_PAGES}; refusing before any Textract call is made"
            )
        logger.info(
            f"router: {len(routes)} page(s) -> {len(native_data)} native / {textract_pages} textract"
        )

        heading_threshold, heading_levels = compute_heading_context(
            [native_data[i][0] for i in sorted(native_data)]
        )

        # Analyze every Textract-routed page up front: rasters on this thread,
        # the remote calls fanned out _OCR_WORKERS at a time (Section 4.7). The
        # language gate measures only genuinely SCANNED pages -- a native page
        # routed to Textract for structure already passed the native gate --
        # and the readability decision is DOCUMENT-level: a document with any
        # native text is never rejected over a wordless inky page (a photo
        # cover, a diagram); that page is simply preserved untouched.
        textract_indices = [i for i, (route, _) in enumerate(routes) if route == _ROUTE_TEXTRACT]
        gate_indices = {i for i, (route, scanned) in enumerate(routes) if route == _ROUTE_TEXTRACT and scanned}
        analyzed, gate_reports = analyze_pages(
            fitz_doc,
            textract_indices,
            backend,
            cache_dir,
            gate_language=gate_indices,
            has_other_text=any_native,
        )
        language_gate.assert_scanned_document_readable(
            list(gate_reports.values()), has_other_text=any_native
        )

        # --- Pass 2: build every page ---
        pages: list[Page] = []
        reading_order = 0
        for page_index, fitz_page in enumerate(fitz_doc):
            route, is_scanned = routes[page_index]
            if route == _ROUTE_NATIVE:
                raw_text, tables, images, (width, height) = native_data[page_index]
                blocks = build_native_page_blocks(
                    page_index, width, height, raw_text, tables, images, heading_threshold, heading_levels
                )
            else:
                width, height = fitz_page.rect.width, fitz_page.rect.height
                raster, ocr_page = analyzed[page_index]
                blocks = map_analyzed_page(fitz_page, raster, ocr_page)
                if not is_scanned:
                    # NATIVE + COMPLEX (Section 4.6): the page has real PyMuPDF
                    # spans, so overlay their true fonts/sizes/colours onto the
                    # Textract-structured blocks -- PyMuPDF wins on typography,
                    # Textract keeps structure and reading order.
                    merge_span_typography(fitz_page, blocks)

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
                    is_scanned=is_scanned,
                    ocr_structured=(route == _ROUTE_TEXTRACT),
                )
            )

    # HYBRID heading reconciliation (Section 6.1): native pages rank headings
    # into levels 1..N by font size, but Textract pages only ever emit two tiers
    # (LAYOUT_TITLE=1, LAYOUT_SECTION_HEADER=2). Left unreconciled, "a document
    # whose H1s on page 2 are H2s on page 3". Collapse the native levels onto
    # the same two-tier scheme -- only when the document actually mixes the two
    # sources; an all-native document keeps its full V1 hierarchy.
    if native_data and textract_pages:
        for page in pages:
            for block in page.blocks:
                if block.type == BlockType.HEADING and block.hierarchy_level > 2:
                    block.hierarchy_level = 2

    document = UDMDocument(
        doc_id=doc_id,
        source_type="native_pdf" if any_native else "scanned_pdf",
        pages=pages,
        asset_dir=str(asset_path),
        source_pdf=file_path,
    )
    validate_udm(document)
    return document
