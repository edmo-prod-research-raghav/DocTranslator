"""Test doubles shared across the suite.

The translation backend is the only part of DocFlow that talks to a
network. Tests that run the full pipeline must never call the LLM provider for
real -- it costs money, needs a key, and would make the suite non-deterministic
and offline-hostile. They inject this instead, which keeps every *other*
part of Phase 5 (masking, structural validation, glossary, checkpointing)
running for real.
"""

import json

from app.models.translation import (
    TranslatedBlock,
    TranslatedTable,
    TranslatedTableCell,
    TranslationResult,
)
from app.services.llm import TranslationBackend
from app.services.ocr import (
    DocumentAnalysisBackend,
    OcrBlock,
    OcrGeometry,
    OcrPage,
    PageRaster,
)


class EchoBackend(TranslationBackend):
    """A perfectly-behaved model: returns exactly the block ids and table
    cells it was given, with the text marked so a test can tell translated
    output from source. Placeholder tokens are carried through untouched,
    exactly as a compliant model would."""

    def __init__(self, prefix: str = "[EN] ") -> None:
        self.prefix = prefix
        self.calls: list[list[dict]] = []

    def complete(self, messages: list[dict], response_model):
        self.calls.append(messages)
        payload = json.loads(messages[1]["content"])
        return TranslationResult(
            blocks=[
                TranslatedBlock(block_id=b["id"], translated_text=self.prefix + b["source"])
                for b in payload["text_blocks"]
            ],
            tables=[
                TranslatedTable(
                    block_id=t["id"],
                    cells=[
                        TranslatedTableCell(
                            row=c["row"], col=c["col"], translated_text=self.prefix + c["source"]
                        )
                        for c in t["cells"]
                    ],
                )
                for t in payload["table_blocks"]
            ],
        )


class FakeTextractAnalyzer(DocumentAnalysisBackend):
    """A canned document-analysis backend, so tests can exercise the OCR seam
    (rasterize -> analyze -> map) WITHOUT ever calling AWS -- and without boto3
    installed. Registered via app.services.ocr.register_provider, mirroring
    EchoBackend for the LLM layer, which is what keeps CI both free and offline.

    Pass a prepared `OcrPage` to return it verbatim; otherwise it returns a
    trivial single-region page sized to the raster it was handed, which is
    enough to prove the wiring end-to-end.
    """

    def __init__(self, page: OcrPage | None = None) -> None:
        self._page = page
        self.calls: list[PageRaster] = []

    def analyze_page(self, raster: PageRaster) -> OcrPage:
        self.calls.append(raster)
        if self._page is not None:
            return self._page
        return OcrPage(
            page_index=raster.page_index,
            page_width_pt=raster.page_width_pt,
            page_height_pt=raster.page_height_pt,
            blocks=[
                OcrBlock(
                    id="fake-page",
                    block_type="PAGE",
                    geometry=OcrGeometry(left=0.0, top=0.0, width=1.0, height=1.0),
                )
            ],
        )
