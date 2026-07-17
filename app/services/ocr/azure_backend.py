"""The Azure Document Intelligence backend -- the peer of textract_backend.py.

Selected with OCR_PROVIDER=azure. Like the Textract backend, it is the ONLY
module that imports its vendor SDK (azure-ai-documentintelligence), it imports
it INSIDE the constructor (so a Textract-only deployment never needs it
installed), it passes credentials EXPLICITLY from settings (config.Settings
loads .env but does not export it to the environment), it retries transient
failures with the same tenacity policy, and it caches the raw response to disk
so a re-run after a later-phase bug never re-pays.

The one genuinely hard part, and the whole reason a second analyzer is a module
and not a rewrite: Azure's response shape is nothing like Textract's. Azure
returns an `AnalyzeResult` with parallel arrays -- `pages[].words/lines/
selectionMarks`, top-level `paragraphs` (each with a semantic `role`), `tables`
(with 0-based cell indices), `figures`, and `styles` (which carry the
handwritten flag as character-span ranges). There are no ids and no explicit
parent->child edges; membership is expressed through SPANS -- integer (offset,
length) ranges into the single `content` string, which is itself in reading
order.

So this module's job is to REBUILD the Textract-shaped block graph the mapper
(app/pipeline/normalize/ocr_mapper.py) already knows how to walk:

  * synthesize ids (Azure has none);
  * turn each Azure `polygon` (a flat 8-number quad in the page's own unit) into
    the neutral [0,1] `OcrGeometry` by dividing by the page's pixel dimensions
    -- the same normalization Textract's BoundingBox already arrives in;
  * emit a PAGE block whose CHILD list is every top-level region (paragraphs,
    tables, figures) sorted by span offset == reading order;
  * map paragraph `role` -> the LAYOUT_* vocabulary the mapper's _LAYOUT_MAP
    keys on (title -> LAYOUT_TITLE, sectionHeading -> LAYOUT_SECTION_HEADER,
    pageHeader/pageFooter/pageNumber -> the matching LAYOUT_*, body -> _TEXT);
  * attach WORD children to LINEs and CELLs BY SPAN CONTAINMENT, so the mapper's
    text reconstruction and geometric font sizing work unchanged;
  * convert Azure's 0-based cell indices to Textract's 1-based (the mapper
    decrements), and emit selection marks as SELECTION_ELEMENT with the mapper's
    "SELECTED"/"NOT_SELECTED" status;
  * mark a WORD text_type="HANDWRITING" when its span falls inside a handwritten
    style range, which is how the mapper flags a value critical + verbatim.

The mapping reads from the response's DICT form (result.as_dict()), exactly as
the Textract backend maps from its raw dict -- so the on-disk cache and the live
path share one code path, and the cache survives any change to this module's
DTOs. A tolerant key getter accepts both the wire camelCase and the SDK's
snake_case, so the mapping does not depend on which the SDK's serializer emits.

Known provider difference: prebuilt-layout does not detect signatures as a
first-class element (Textract's SIGNATURES feature does), so Azure output has no
SIGNATURE blocks. That is honest -- a capability Textract has and Azure does not
-- not a bug; every other structural element maps across.
"""

import json
import threading
from pathlib import Path

from loguru import logger
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.core.config import settings
from app.services.ocr.base import (
    DocumentAnalysisBackend,
    OcrBlock,
    OcrConfigurationError,
    OcrGeometry,
    OcrPage,
    OcrRelationship,
    PageRaster,
    PermanentOcrError,
    TransientOcrError,
)

# The layout model gives reading order, tables and figures -- the structure the
# mapper consumes. Overridable via AZURE_DI_MODEL for a custom/other model.
_DEFAULT_MODEL = "prebuilt-layout"

_MAX_ATTEMPTS = 4
_BACKOFF_MULTIPLIER = 1.0
_BACKOFF_MAX_SECONDS = 20.0

# Azure clients (like boto3's) are not documented thread-safe, so -- mirroring
# the Textract backend -- one client per (thread, endpoint, key, api_version) is
# cached in a module-level threading.local. This makes a single backend instance
# safe to share across the normalizer's worker pool and amortizes the client's
# HTTP-connection setup across jobs.
_THREAD_CLIENTS = threading.local()

# Azure paragraph `role` -> the LAYOUT_* block_type the mapper's _LAYOUT_MAP
# keys on. A role of None (ordinary body text) becomes LAYOUT_TEXT. "footnote"
# has no Textract analogue; it maps to LAYOUT_FOOTER so its text is preserved in
# a sensible reading slot.
_ROLE_TO_LAYOUT: dict[str, str] = {
    "title": "LAYOUT_TITLE",
    "sectionHeading": "LAYOUT_SECTION_HEADER",
    "pageHeader": "LAYOUT_HEADER",
    "pageFooter": "LAYOUT_FOOTER",
    "pageNumber": "LAYOUT_PAGE_NUMBER",
    "footnote": "LAYOUT_FOOTER",
}
_DEFAULT_LAYOUT = "LAYOUT_TEXT"


class AzureDocumentIntelligenceBackend(DocumentAnalysisBackend):
    """A DocumentAnalysisBackend backed by Azure Document Intelligence's
    synchronous (long-running) AnalyzeDocument operation."""

    provider = "azure"

    def __init__(
        self,
        endpoint: str | None = None,
        api_key: str | None = None,
        model_id: str | None = None,
        api_version: str | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        try:
            import azure.ai.documentintelligence  # noqa: F401 -- fail fast if missing
        except ImportError as exc:  # SDK selectable but not installed
            raise OcrConfigurationError(
                f"the 'azure' OCR provider needs the azure-ai-documentintelligence SDK "
                f"installed ({exc}) -- `pip install azure-ai-documentintelligence`"
            ) from exc

        endpoint = endpoint or settings.AZURE_DI_ENDPOINT
        api_key = api_key or settings.AZURE_DI_KEY
        if not endpoint or not api_key:
            raise OcrConfigurationError(
                "AZURE_DI_ENDPOINT and AZURE_DI_KEY are both required for the 'azure' OCR "
                "provider -- set them in .env (the endpoint is the resource URL from the "
                "Azure portal, e.g. https://<name>.cognitiveservices.azure.com/)"
            )

        # Only CONFIG is stored; the client is built lazily, one per (thread,
        # config), by _get_client -- what makes this instance pool-safe.
        self._endpoint = endpoint
        self._key = api_key
        self._model_id = model_id or settings.AZURE_DI_MODEL or _DEFAULT_MODEL
        self._api_version = (api_version or settings.AZURE_DI_API_VERSION) or None
        self._cache_dir = Path(cache_dir) / self.provider if cache_dir is not None else None

    def _get_client(self):
        """This thread's Azure client for this backend's config, created on
        first use and reused for every later call on the thread."""
        cache = getattr(_THREAD_CLIENTS, "clients", None)
        if cache is None:
            cache = _THREAD_CLIENTS.clients = {}
        key = (self._endpoint, self._key, self._api_version)
        client = cache.get(key)
        if client is None:
            from azure.ai.documentintelligence import DocumentIntelligenceClient
            from azure.core.credentials import AzureKeyCredential

            kwargs = {"api_version": self._api_version} if self._api_version else {}
            client = DocumentIntelligenceClient(
                endpoint=self._endpoint,
                credential=AzureKeyCredential(self._key),
                **kwargs,
            )
            cache[key] = client
        return client

    def analyze_page(self, raster: PageRaster) -> OcrPage:
        raw = self._cached_or_call(raster)
        return _to_ocr_page(raw, raster)

    # --- cache (identical policy to the Textract backend) ------------

    def _cache_path(self, page_index: int) -> Path | None:
        if self._cache_dir is None:
            return None
        return self._cache_dir / f"page_{page_index:03d}.json"

    def _cached_or_call(self, raster: PageRaster) -> dict:
        cache_path = self._cache_path(raster.page_index)
        if cache_path is not None and cache_path.is_file():
            logger.info(f"azure: cache hit for page {raster.page_index} ({cache_path})")
            return json.loads(cache_path.read_text(encoding="utf-8"))

        raw = self._call_azure(raster.image_bytes)

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(raw), encoding="utf-8")
        return raw

    # --- the billed call ---------------------------------------------

    @retry(
        retry=retry_if_exception_type(TransientOcrError),
        stop=stop_after_attempt(_MAX_ATTEMPTS),
        wait=wait_exponential(multiplier=_BACKOFF_MULTIPLIER, max=_BACKOFF_MAX_SECONDS),
        reraise=True,
    )
    def _call_azure(self, image_bytes: bytes) -> dict:
        from azure.core.exceptions import HttpResponseError, ServiceRequestError, ServiceResponseError

        try:
            poller = self._get_client().begin_analyze_document(
                self._model_id,
                body=image_bytes,
                content_type="application/octet-stream",
            )
            result = poller.result()
            # Map from the wire dict, exactly as the Textract backend does, so the
            # cache and the live path share one mapping and the cache survives
            # DTO changes. Azure core models expose as_dict(); fall back to the
            # object itself only if a future SDK drops it.
            return result.as_dict() if hasattr(result, "as_dict") else dict(result)
        except HttpResponseError as exc:
            # 429 (throttle) and 5xx are worth retrying; 4xx (bad key, bad model,
            # unsupported/oversized document) are certainties.
            status = getattr(exc, "status_code", None)
            if status == 429 or (status is not None and 500 <= status < 600):
                logger.warning(f"transient Azure DI failure (HTTP {status}); retrying")
                raise TransientOcrError(str(status)) from exc
            raise PermanentOcrError(exc) from exc
        except (ServiceRequestError, ServiceResponseError) as exc:
            # Connection reset / read timeout on the way to or from the service:
            # a network blip, worth one more try under the backoff.
            logger.warning(f"transient Azure DI transport error ({type(exc).__name__}); retrying")
            raise TransientOcrError(type(exc).__name__) from exc


# --- raw Azure AnalyzeResult (dict) -> neutral OcrPage ---------------
#
# All reads go through _get, which accepts both the wire camelCase and the SDK's
# snake_case, so the mapping does not depend on how result.as_dict() serialized.


def _get(obj: dict, *names, default=None):
    """First present key among `names` (camelCase and snake_case spellings)."""
    for name in names:
        if name in obj and obj[name] is not None:
            return obj[name]
    return default


def _to_ocr_page(raw: dict, raster: PageRaster) -> OcrPage:
    """Rebuild the Textract-shaped block graph from Azure's AnalyzeResult.

    We sent ONE page image, so we read `pages[0]` for the word/line/selection
    geometry and the pixel dimensions the polygons are expressed in, and the
    top-level `paragraphs`/`tables`/`figures` for structure (they carry a
    `pageNumber` in their boundingRegions, but with a single-page request they
    are all page 1)."""
    pages = _get(raw, "pages", default=[]) or []
    if not pages:
        # No analyzable content: hand back an empty-but-valid page rather than
        # raising -- a blank scan is legitimate, and the mapper yields no blocks.
        return OcrPage(
            page_index=raster.page_index,
            page_width_pt=raster.page_width_pt,
            page_height_pt=raster.page_height_pt,
            blocks=[],
        )

    page = pages[0]
    # The unit the polygons live in: for an image request this is pixels, and
    # width/height are the raster's pixel dimensions -- so dividing by them
    # yields the [0,1] normalization the neutral geometry contract wants (the
    # DPI cancels exactly as it does for Textract; see ocr/geometry.py).
    pw = float(_get(page, "width", default=0.0) or 0.0)
    ph = float(_get(page, "height", default=0.0) or 0.0)

    ctx = _AzureCtx(page_w=pw, page_h=ph)
    blocks: list[OcrBlock] = []

    # 1. Handwritten character ranges, so a WORD in one is tagged HANDWRITING.
    hw_ranges = _handwritten_ranges(raw)

    # 2. WORDs (with a synthetic id + normalized geometry), indexed by span
    #    offset so lines and cells can claim them by containment.
    words: list[_Spanned] = []
    for i, word in enumerate(_get(page, "words", default=[]) or []):
        span = _get(word, "span", default={}) or {}
        offset = int(_get(span, "offset", default=0) or 0)
        length = int(_get(span, "length", default=0) or 0)
        wid = f"word-{i}"
        blocks.append(
            OcrBlock(
                id=wid,
                block_type="WORD",
                text=_get(word, "content", default=""),
                confidence=_get(word, "confidence"),
                geometry=_geom(_get(word, "polygon"), ctx),
                text_type="HANDWRITING" if _in_ranges(offset, hw_ranges) else "PRINTED",
            )
        )
        words.append(_Spanned(id=wid, offset=offset, length=length))

    # 3. SELECTION_ELEMENTs -- same span indexing, so a cell can hold [X]/[ ].
    marks: list[_Spanned] = []
    for i, mark in enumerate(_get(page, "selectionMarks", "selection_marks", default=[]) or []):
        span = _get(mark, "span", default={}) or {}
        offset = int(_get(span, "offset", default=0) or 0)
        mid = f"mark-{i}"
        state = (_get(mark, "state", default="") or "").lower()
        blocks.append(
            OcrBlock(
                id=mid,
                block_type="SELECTION_ELEMENT",
                geometry=_geom(_get(mark, "polygon"), ctx),
                selection_status="SELECTED" if state == "selected" else "NOT_SELECTED",
            )
        )
        marks.append(_Spanned(id=mid, offset=offset, length=int(_get(span, "length", default=0) or 0)))

    # 4. LINEs, each claiming the WORDs whose span offset falls in its spans.
    line_blocks: list[OcrBlock] = []
    for i, line in enumerate(_get(page, "lines", default=[]) or []):
        lid = f"line-{i}"
        line_spans = _spans_of(line)
        child_words = [w.id for w in words if _offset_in_spans(w.offset, line_spans)]
        block = OcrBlock(
            id=lid,
            block_type="LINE",
            text=_get(line, "content", default=""),
            geometry=_geom(_get(line, "polygon"), ctx),
            relationships=[OcrRelationship(type="CHILD", ids=child_words)] if child_words else [],
        )
        blocks.append(block)
        line_blocks.append(block)

    # A line is claimable by exactly one region; track its span start for lookup.
    line_spanned = [
        _Spanned(id=lb.id, offset=_first_offset(_spans_of(raw_line)), length=0)
        for lb, raw_line in zip(line_blocks, _get(page, "lines", default=[]) or [])
    ]

    # 5. TABLEs -> TABLE + CELL blocks (0-based Azure indices -> 1-based Textract).
    region_order: list[tuple[int, str]] = []  # (reading-order key, block id)
    for i, table in enumerate(_get(raw, "tables", default=[]) or []):
        tid = f"table-{i}"
        cell_ids: list[str] = []
        for j, cell in enumerate(_get(table, "cells", default=[]) or []):
            cid = f"{tid}-cell-{j}"
            cell_spans = _spans_of(cell)
            child = [w.id for w in words if _offset_in_spans(w.offset, cell_spans)]
            child += [m.id for m in marks if _offset_in_spans(m.offset, cell_spans)]
            blocks.append(
                OcrBlock(
                    id=cid,
                    block_type="CELL",
                    geometry=_geom(_first_region_polygon(cell), ctx),
                    # Azure cell indices are 0-based; Textract's are 1-based and
                    # the mapper decrements. +1 makes the two conventions agree.
                    row_index=int(_get(cell, "rowIndex", "row_index", default=0) or 0) + 1,
                    column_index=int(_get(cell, "columnIndex", "column_index", default=0) or 0) + 1,
                    row_span=int(_get(cell, "rowSpan", "row_span", default=1) or 1),
                    column_span=int(_get(cell, "columnSpan", "column_span", default=1) or 1),
                    relationships=[OcrRelationship(type="CHILD", ids=child)] if child else [],
                )
            )
            cell_ids.append(cid)
        table_geom = _geom(_first_region_polygon(table), ctx)
        blocks.append(
            OcrBlock(
                id=tid,
                block_type="TABLE",
                geometry=table_geom,
                relationships=[OcrRelationship(type="CHILD", ids=cell_ids)] if cell_ids else [],
            )
        )
        # Reading order goes through a synthetic LAYOUT_TABLE, NOT the raw TABLE.
        # The mapper only walks LAYOUT_* regions for reading order (a bare TABLE
        # is not a layout type, so it would be dropped from the walk and appended
        # LAST -- losing its position). It IoU-matches this placeholder to the
        # real TABLE (identical geometry -> IoU=1) and transplants the table into
        # this slot. Mirrors Textract, which emits both a LAYOUT_TABLE and a
        # TABLE, and the LAYOUT_FIGURE emission just below. Empty children is
        # safe: the matched branch only reads region lines for table-EXTERNAL
        # captions, of which Azure has none (cell text lives in the cells).
        ltid = f"layout-table-{i}"
        blocks.append(OcrBlock(id=ltid, block_type="LAYOUT_TABLE", geometry=table_geom))
        region_order.append((_first_offset(_spans_of(table)), ltid))

    # 6. FIGUREs -> LAYOUT_FIGURE regions (mapper protects their pixels and
    #    consumes any text inside). Absent on older API versions -> skipped.
    for i, figure in enumerate(_get(raw, "figures", default=[]) or []):
        fid = f"figure-{i}"
        fig_spans = _spans_of(figure)
        child_lines = [ls.id for ls in line_spanned if _offset_in_spans(ls.offset, fig_spans)]
        blocks.append(
            OcrBlock(
                id=fid,
                block_type="LAYOUT_FIGURE",
                geometry=_geom(_first_region_polygon(figure), ctx),
                relationships=[OcrRelationship(type="CHILD", ids=child_lines)] if child_lines else [],
            )
        )
        region_order.append((_first_offset(fig_spans), fid))

    # 7. PARAGRAPHs -> LAYOUT_* regions, each claiming its LINEs by span.
    for i, para in enumerate(_get(raw, "paragraphs", default=[]) or []):
        pid = f"para-{i}"
        para_spans = _spans_of(para)
        role = _get(para, "role", default=None)
        child_lines = [ls.id for ls in line_spanned if _offset_in_spans(ls.offset, para_spans)]
        blocks.append(
            OcrBlock(
                id=pid,
                block_type=_ROLE_TO_LAYOUT.get(role, _DEFAULT_LAYOUT),
                geometry=_geom(_first_region_polygon(para), ctx),
                relationships=[OcrRelationship(type="CHILD", ids=child_lines)] if child_lines else [],
            )
        )
        region_order.append((_first_offset(para_spans), pid))

    # 8. The PAGE block: its CHILD ids are every top-level region in reading
    #    order (== ascending span offset). The mapper walks exactly this list.
    ordered_region_ids = [rid for _, rid in sorted(region_order, key=lambda t: t[0])]
    blocks.insert(
        0,
        OcrBlock(
            id="page",
            block_type="PAGE",
            geometry=OcrGeometry(left=0.0, top=0.0, width=1.0, height=1.0),
            relationships=[OcrRelationship(type="CHILD", ids=ordered_region_ids)],
        ),
    )

    return OcrPage(
        page_index=raster.page_index,
        page_width_pt=raster.page_width_pt,
        page_height_pt=raster.page_height_pt,
        blocks=blocks,
    )


class _AzureCtx:
    """Page pixel dimensions the polygons are normalized against."""

    __slots__ = ("page_w", "page_h")

    def __init__(self, page_w: float, page_h: float) -> None:
        self.page_w = page_w
        self.page_h = page_h


class _Spanned:
    """A block id plus the character-span offset that places it in reading order
    / assigns it to a parent region."""

    __slots__ = ("id", "offset", "length")

    def __init__(self, id: str, offset: int, length: int) -> None:
        self.id = id
        self.offset = offset
        self.length = length


def _geom(polygon, ctx: _AzureCtx) -> OcrGeometry | None:
    """An Azure polygon (flat [x1,y1,...,x4,y4] in page units) -> the neutral
    [0,1] axis-aligned OcrGeometry, by taking the quad's envelope and dividing by
    the page's pixel size. Returns None (mapper falls back to a tiny box) when
    the polygon is missing or the page has no dimensions."""
    if not polygon or ctx.page_w <= 0 or ctx.page_h <= 0:
        return None
    xs = [float(polygon[i]) for i in range(0, len(polygon), 2)]
    ys = [float(polygon[i]) for i in range(1, len(polygon), 2)]
    if not xs or not ys:
        return None
    left = min(xs) / ctx.page_w
    top = min(ys) / ctx.page_h
    width = (max(xs) - min(xs)) / ctx.page_w
    height = (max(ys) - min(ys)) / ctx.page_h
    return OcrGeometry(left=left, top=top, width=max(width, 0.0), height=max(height, 0.0))


def _spans_of(obj: dict) -> list[tuple[int, int]]:
    """(offset, length) pairs from an element's `spans` (or singular `span`)."""
    spans = _get(obj, "spans", default=None)
    if spans is None:
        single = _get(obj, "span", default=None)
        spans = [single] if single else []
    out: list[tuple[int, int]] = []
    for span in spans or []:
        out.append((int(_get(span, "offset", default=0) or 0), int(_get(span, "length", default=0) or 0)))
    return out


def _first_offset(spans: list[tuple[int, int]]) -> int:
    return min((offset for offset, _ in spans), default=0)


def _offset_in_spans(offset: int, spans: list[tuple[int, int]]) -> bool:
    """Is `offset` inside any [start, start+length) span? This is how a WORD is
    assigned to the LINE/CELL/region that contains it -- Azure's parent->child
    edges are implicit in the character ranges."""
    return any(start <= offset < start + length for start, length in spans)


def _in_ranges(offset: int, ranges: list[tuple[int, int]]) -> bool:
    return _offset_in_spans(offset, ranges)


def _first_region_polygon(obj: dict):
    """The polygon of an element's first boundingRegion (paragraphs, tables,
    cells and figures carry geometry there, not as a top-level `polygon`)."""
    regions = _get(obj, "boundingRegions", "bounding_regions", default=[]) or []
    if not regions:
        return _get(obj, "polygon", default=None)
    return _get(regions[0], "polygon", default=None)


def _handwritten_ranges(raw: dict) -> list[tuple[int, int]]:
    """Character-span ranges Azure flagged as handwriting (from `styles`), so a
    WORD whose span starts inside one is tagged HANDWRITING -- the signal the
    mapper turns into a critical + verbatim entity."""
    ranges: list[tuple[int, int]] = []
    for style in _get(raw, "styles", default=[]) or []:
        if _get(style, "isHandwritten", "is_handwritten", default=False):
            ranges.extend(_spans_of(style))
    return ranges
