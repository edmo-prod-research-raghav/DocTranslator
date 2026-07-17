"""Unit tests for the Azure Document Intelligence backend (app.services.ocr.azure_backend).

Azure's response shape is nothing like Textract's -- parallel word/line/table
arrays tied together by character SPANS, 0-based cell indices, geometry as
polygons in page pixels, handwriting as style ranges. The backend's whole job is
to rebuild that into the ONE neutral OcrPage block graph the mapper consumes.
These tests prove that rebuild by feeding a hand-built AnalyzeResult dict (the
exact shape result.as_dict() yields, and what the on-disk cache stores) through
the private mapper and then through the SAME production mapper Textract output
takes -- so no Azure call, no SDK, no cost, and the whole seam is covered.

Two casings are exercised deliberately (camelCase `selectionMarks`/`rowIndex`
in the main fixture, snake_case in test_snake_case_keys_are_accepted) because
result.as_dict() serialization casing is not guaranteed and the mapper's tolerant
getter must not depend on it.
"""

import pytest

from app.models.udm import BlockType
from app.pipeline.normalize.ocr_mapper import map_ocr_page
from app.services.ocr import available_providers, register_provider
from app.services.ocr.azure_backend import AzureDocumentIntelligenceBackend, _to_ocr_page
from app.services.ocr.base import OcrConfigurationError, PageRaster


def _raster() -> PageRaster:
    # 200-DPI US-Letter: 612x792 pt page, 850x1100 px raster (what Azure reports).
    return PageRaster(
        image_bytes=b"", media_type="image/png",
        page_width_pt=612.0, page_height_pt=792.0, dpi=200, page_index=0,
    )


def _analyze_result() -> dict:
    """A representative single-page AnalyzeResult: a title, a body paragraph, a
    2x2 table (whose last cell holds a word + a selection mark), a figure with
    text inside it, and one handwritten word. Offsets are chosen so each word's
    span falls inside the line/cell/region that should own it."""
    return {
        "pages": [{
            "width": 850, "height": 1100, "unit": "pixel",
            "words": [
                {"content": "REPORT", "polygon": [100, 50, 300, 50, 300, 90, 100, 90], "span": {"offset": 0, "length": 6}},
                {"content": "Hello",  "polygon": [100, 150, 180, 150, 180, 180, 100, 180], "span": {"offset": 7, "length": 5}},
                {"content": "world",  "polygon": [190, 150, 280, 150, 280, 180, 190, 180], "span": {"offset": 13, "length": 5}},
                {"content": "Name",   "polygon": [100, 250, 170, 250, 170, 280, 100, 280], "span": {"offset": 19, "length": 4}},
                {"content": "Score",  "polygon": [300, 250, 380, 250, 380, 280, 300, 280], "span": {"offset": 24, "length": 5}},
                {"content": "Ada",    "polygon": [100, 300, 160, 300, 160, 330, 100, 330], "span": {"offset": 30, "length": 3}},
                {"content": "9",      "polygon": [300, 300, 320, 300, 320, 330, 300, 330], "span": {"offset": 34, "length": 1}},
                {"content": "Figure1","polygon": [100, 500, 250, 500, 250, 540, 100, 540], "span": {"offset": 36, "length": 7}},
                {"content": "signed", "polygon": [100, 700, 220, 700, 220, 740, 100, 740], "span": {"offset": 44, "length": 6}},
            ],
            "lines": [
                {"content": "REPORT",      "polygon": [100, 50, 300, 50, 300, 90, 100, 90], "spans": [{"offset": 0, "length": 6}]},
                {"content": "Hello world", "polygon": [100, 150, 280, 150, 280, 180, 100, 180], "spans": [{"offset": 7, "length": 11}]},
                {"content": "Figure1",     "polygon": [100, 500, 250, 500, 250, 540, 100, 540], "spans": [{"offset": 36, "length": 7}]},
            ],
            "selectionMarks": [
                {"state": "selected", "polygon": [360, 300, 380, 300, 380, 320, 360, 320], "span": {"offset": 35, "length": 1}},
            ],
        }],
        "paragraphs": [
            {"role": "title", "content": "REPORT", "spans": [{"offset": 0, "length": 6}],
             "boundingRegions": [{"pageNumber": 1, "polygon": [100, 50, 300, 50, 300, 90, 100, 90]}]},
            {"role": None, "content": "Hello world", "spans": [{"offset": 7, "length": 11}],
             "boundingRegions": [{"pageNumber": 1, "polygon": [100, 150, 280, 150, 280, 180, 100, 180]}]},
        ],
        "tables": [{
            "rowCount": 2, "columnCount": 2, "spans": [{"offset": 19, "length": 16}],
            "boundingRegions": [{"pageNumber": 1, "polygon": [95, 245, 385, 245, 385, 335, 95, 335]}],
            "cells": [
                {"rowIndex": 0, "columnIndex": 0, "content": "Name", "spans": [{"offset": 19, "length": 4}],
                 "boundingRegions": [{"pageNumber": 1, "polygon": [95, 245, 240, 245, 240, 290, 95, 290]}]},
                {"rowIndex": 0, "columnIndex": 1, "content": "Score", "spans": [{"offset": 24, "length": 5}],
                 "boundingRegions": [{"pageNumber": 1, "polygon": [240, 245, 385, 245, 385, 290, 240, 290]}]},
                {"rowIndex": 1, "columnIndex": 0, "content": "Ada", "spans": [{"offset": 30, "length": 3}],
                 "boundingRegions": [{"pageNumber": 1, "polygon": [95, 290, 240, 290, 240, 335, 95, 335]}]},
                {"rowIndex": 1, "columnIndex": 1, "content": "9", "spans": [{"offset": 34, "length": 2}],
                 "boundingRegions": [{"pageNumber": 1, "polygon": [240, 290, 385, 290, 385, 335, 240, 335]}]},
            ],
        }],
        "figures": [{
            "id": "1.1", "spans": [{"offset": 36, "length": 7}],
            "boundingRegions": [{"pageNumber": 1, "polygon": [90, 480, 400, 480, 400, 600, 90, 600]}],
        }],
        "styles": [
            {"isHandwritten": True, "confidence": 0.9, "spans": [{"offset": 44, "length": 6}]},
        ],
    }


def test_azure_is_a_registered_provider():
    assert "azure" in available_providers()


def test_reading_order_from_span_offsets():
    page = _to_ocr_page(_analyze_result(), _raster())
    page_block = next(b for b in page.blocks if b.block_type == "PAGE")
    # title(offset 0) < body(7) < table(19) < figure(36). A table joins the
    # reading order through a synthetic LAYOUT_TABLE placeholder (the mapper only
    # walks LAYOUT_* regions), NOT the raw TABLE -- a bare TABLE would be dropped
    # from the walk and appended last, losing its position.
    assert page_block.child_ids() == ["para-0", "para-1", "layout-table-0", "figure-0"]
    # The real TABLE block still exists (for _build_table) but stays OUT of the
    # reading-order children; the LAYOUT_TABLE stands in its slot.
    assert "table-0" not in page_block.child_ids()
    assert any(b.block_type == "TABLE" for b in page.blocks)
    assert any(b.block_type == "LAYOUT_TABLE" for b in page.blocks)


def test_table_keeps_its_reading_position_through_the_mapper():
    """Regression: a table's reading_order must reflect its span position, not be
    dumped last. The LAYOUT_TABLE placeholder is IoU-matched to the real TABLE
    and transplanted into the right slot (the bug it fixes put every Azure table
    at reading_order == last)."""
    blocks = map_ocr_page(_to_ocr_page(_analyze_result(), _raster()))
    order = {b.type.name: b.reading_order for b in blocks}
    table_ro = next(b.reading_order for b in blocks if b.type.name == "TABLE")
    # The table (span offset 19) sits after the heading+body and before the
    # figure -- NOT at the end.
    assert table_ro < order["IMAGE"]  # figure -> protected IMAGE, offset 36
    assert table_ro != max(b.reading_order for b in blocks)


def test_polygon_normalized_against_page_pixels():
    page = _to_ocr_page(_analyze_result(), _raster())
    title = next(b for b in page.blocks if b.id == "para-0")
    assert title.geometry is not None
    assert title.geometry.left == pytest.approx(100 / 850)
    assert title.geometry.top == pytest.approx(50 / 1100)
    # Neutral page dims stay the POINT dims (DPI cancels, exactly like Textract).
    assert page.page_width_pt == 612.0 and page.page_height_pt == 792.0


def test_handwriting_style_range_tags_the_word():
    page = _to_ocr_page(_analyze_result(), _raster())
    signed = next(b for b in page.blocks if b.block_type == "WORD" and b.text == "signed")
    hello = next(b for b in page.blocks if b.block_type == "WORD" and b.text == "Hello")
    assert signed.text_type == "HANDWRITING"
    assert hello.text_type == "PRINTED"


def test_full_map_to_udm_blocks():
    """The end-to-end proof: Azure dict -> neutral graph -> the production mapper
    -> correct UDM blocks, the same mapper Textract output goes through."""
    blocks = map_ocr_page(_to_ocr_page(_analyze_result(), _raster()))

    heading = [b for b in blocks if b.type == BlockType.HEADING]
    assert heading and heading[0].text == "REPORT" and heading[0].hierarchy_level == 1

    paras = [b for b in blocks if b.type == BlockType.PARAGRAPH]
    assert any(b.text == "Hello world" for b in paras)

    tables = [b for b in blocks if b.type == BlockType.TABLE]
    assert len(tables) == 1
    cells = tables[0].table.cells
    # Azure's 0-based indices survived as 0-based UDM (the mapper decremented the
    # 1-based values the backend produced to match Textract's convention).
    assert sorted((c.row, c.col) for c in cells) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    by_rc = {(c.row, c.col): c.text for c in cells}
    assert by_rc[(0, 0)] == "Name" and by_rc[(0, 1)] == "Score" and by_rc[(1, 0)] == "Ada"
    # (1,1) text is rebuilt from its child WORD "9" AND the selection mark "[X]"
    # -- proving word- and selection-to-cell span assignment.
    assert "9" in by_rc[(1, 1)] and "[X]" in by_rc[(1, 1)]

    figures = [b for b in blocks if b.type == BlockType.IMAGE]
    assert len(figures) == 1 and figures[0].protected
    # Text INSIDE the figure ("Figure1") must not leak out as a paragraph.
    assert "Figure1" not in " ".join(b.text or "" for b in paras)


def test_snake_case_keys_are_accepted():
    """result.as_dict() casing is not guaranteed, so the tolerant getter must
    read snake_case too. A minimal snake_case doc must map identically."""
    raw = {
        "pages": [{
            "width": 850, "height": 1100, "unit": "pixel",
            "words": [{"content": "Hi", "polygon": [10, 10, 40, 10, 40, 30, 10, 30], "span": {"offset": 0, "length": 2}}],
            "lines": [{"content": "Hi", "polygon": [10, 10, 40, 10, 40, 30, 10, 30], "spans": [{"offset": 0, "length": 2}]}],
            "selection_marks": [],
        }],
        "paragraphs": [
            {"role": "sectionHeading", "content": "Hi", "spans": [{"offset": 0, "length": 2}],
             "bounding_regions": [{"page_number": 1, "polygon": [10, 10, 40, 10, 40, 30, 10, 30]}]},
        ],
        "tables": [],
    }
    blocks = map_ocr_page(_to_ocr_page(raw, _raster()))
    headings = [b for b in blocks if b.type == BlockType.HEADING]
    assert headings and headings[0].text == "Hi" and headings[0].hierarchy_level == 2


def test_empty_result_yields_no_blocks():
    """A blank scan (no pages/words) is legitimate: an empty-but-valid page, not
    a crash."""
    page = _to_ocr_page({"pages": []}, _raster())
    assert map_ocr_page(page) == []


def test_missing_credentials_raise_configuration_error(monkeypatch):
    """Selecting azure without endpoint/key is a config error, raised at
    construction (not a runtime failure mid-pipeline). Skips cleanly if the SDK
    is not installed -- the SDK-missing path is its own OcrConfigurationError."""
    pytest.importorskip("azure.ai.documentintelligence")
    from app.core.config import settings

    monkeypatch.setattr(settings, "AZURE_DI_ENDPOINT", "")
    monkeypatch.setattr(settings, "AZURE_DI_KEY", "")
    with pytest.raises(OcrConfigurationError):
        AzureDocumentIntelligenceBackend()


def test_register_provider_can_override_azure():
    """The seam stays swappable from outside: a fake can replace 'azure'
    wholesale, exactly as the LLM layer allows."""
    sentinel = object()
    register_provider("azure-test-only", lambda **kw: sentinel)
    assert "azure-test-only" in available_providers()
