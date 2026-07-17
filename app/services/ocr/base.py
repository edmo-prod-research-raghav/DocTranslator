"""Provider-neutral document-analysis (OCR) seam -- Section 4.1.

This mirrors app/services/llm/: the pipeline codes against ONE interface
(`DocumentAnalysisBackend`) and ONE set of DTOs, and never imports a vendor
SDK or branches on which analyzer is in use. Amazon Textract is the first
backend; a layout-capable peer (Azure Document Intelligence, Google Document
AI) can be added later as one module plus one registry entry, with no pipeline
change.

The module is deliberately UDM-FREE, exactly as llm/base.py is
translation-logic-free. The DTOs here describe a page's analyzed structure in
neutral terms; turning that into UDM Blocks is the mapper's job
(app/pipeline/normalize/ocr_mapper.py, Section 4.4, build step 6) -- keeping
this seam from depending on the document model it feeds.

The block vocabulary (`block_type`, the table-cell indices, the selection
status) deliberately follows Textract's shape, because Textract is the concrete
backend being built. That is a pragmatic seam, not a leak: a second provider's
backend is responsible for mapping its own response INTO these neutral fields,
so the mapper -- and the rest of the pipeline -- keeps speaking one vocabulary.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from pydantic import BaseModel, Field


@dataclass(frozen=True)
class PageRaster:
    """One rasterized page, ready to hand to a document-analysis backend.

    `page_width_pt`/`page_height_pt` come from `page.rect` and are therefore
    DPI-INDEPENDENT -- they are what the geometry conversion multiplies the
    analyzer's normalized [0,1] coordinates by, which is exactly why the DPI
    cancels out (see geometry.py). `dpi` is recorded for diagnostics only and
    must never enter a coordinate calculation.

    A frozen dataclass rather than a pydantic model on purpose: it carries raw
    image bytes through a hot path and is never serialized.
    """

    image_bytes: bytes
    media_type: str  # "image/png" | "image/jpeg"
    page_width_pt: float
    page_height_pt: float
    dpi: int
    page_index: int


class OcrGeometry(BaseModel):
    """An analyzer bounding box, NORMALIZED to [0,1] against the raster sent
    (Textract's Geometry.BoundingBox: {Left, Top, Width, Height})."""

    left: float
    top: float
    width: float
    height: float


class OcrRelationship(BaseModel):
    """An edge in the analyzer's block graph (e.g. Type="CHILD" links a LAYOUT
    region or a CELL to the WORD/LINE/CELL blocks it contains)."""

    type: str
    ids: list[str] = Field(default_factory=list)


class OcrBlock(BaseModel):
    """One node in the analyzed page's block graph.

    A superset of what any single block needs: a WORD carries text+geometry, a
    CELL carries row/column indices and spans, a SELECTION_ELEMENT carries a
    selection status, a LAYOUT region carries only CHILD relationships. Fields
    not relevant to a given block type are simply None.
    """

    id: str
    block_type: str  # LAYOUT_TITLE | LAYOUT_TEXT | LINE | WORD | TABLE | CELL | MERGED_CELL | SIGNATURE | ...
    text: str | None = None
    confidence: float | None = None
    geometry: OcrGeometry | None = None
    relationships: list[OcrRelationship] = Field(default_factory=list)

    # Table cells only (1-based in Textract; the mapper converts to 0-based).
    row_index: int | None = None
    column_index: int | None = None
    row_span: int | None = None
    column_span: int | None = None

    # SELECTION_ELEMENT only ("SELECTED" | "NOT_SELECTED").
    selection_status: str | None = None
    # WORD/LINE only ("PRINTED" | "HANDWRITING").
    text_type: str | None = None
    entity_types: list[str] = Field(default_factory=list)

    def child_ids(self) -> list[str]:
        """Ids reachable via a CHILD relationship, in the analyzer's order --
        which, for a PAGE's LAYOUT children, is already reading order."""
        ids: list[str] = []
        for relationship in self.relationships:
            if relationship.type == "CHILD":
                ids.extend(relationship.ids)
        return ids


class OcrPage(BaseModel):
    """One analyzed page: its point dimensions plus the full block graph.

    Pydantic (unlike PageRaster) so it can be cached/inspected as JSON; the
    Textract backend, however, caches the RAW provider response rather than
    this, so the on-disk cache survives changes to this DTO's shape.
    """

    page_index: int
    page_width_pt: float
    page_height_pt: float
    blocks: list[OcrBlock] = Field(default_factory=list)

    def by_id(self) -> dict[str, OcrBlock]:
        """Index the graph for O(1) relationship traversal by the mapper."""
        return {block.id: block for block in self.blocks}


class OcrError(Exception):
    """Base for every document-analysis error."""


class OcrConfigurationError(OcrError):
    """The configured analyzer cannot be constructed -- an unknown provider
    name, a missing SDK, a missing region. A startup/config problem, not a
    runtime one: no amount of retrying fixes it."""


class TransientOcrError(OcrError):
    """A throttle or 5xx from the analyzer -- worth retrying with backoff
    (Section 4.7). The backend's retry policy keys off exactly this type."""


class PermanentOcrError(OcrError):
    """An analyzer error retrying cannot fix -- bad credentials, an oversized
    or malformed payload, an unsupported document. Wrapping the cause lets the
    retry layer stop immediately instead of burning its budget on a certainty."""

    def __init__(self, cause: BaseException) -> None:
        super().__init__(f"{type(cause).__name__}: {cause}")
        self.cause = cause


class DocumentAnalysisBackend(ABC):
    """Turns one rasterized page into its analyzed structure.

    The only document-analysis-shaped thing app/pipeline is allowed to know
    about. Implementations retry transient failures internally and raise on
    definitive failure.
    """

    @abstractmethod
    def analyze_page(self, raster: PageRaster) -> OcrPage:
        ...
