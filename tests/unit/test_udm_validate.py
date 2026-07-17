"""Unit tests for the UDM sanity validator (app.models.udm.validate_udm).

Phase 2's Definition of Done requires that normalized documents "pass a
schema + sanity validator" -- these tests prove the validator actually
catches each named failure mode on a deliberately-broken UDMDocument,
not just that it accepts well-formed ones.
"""

import pytest

from app.models.udm import (
    Block,
    BlockType,
    BoundingBox,
    Page,
    Section,
    Table,
    TableCell,
    UDMDocument,
    validate_udm,
)


def _bbox(page_index=0, x0=0.0, y0=0.0, x1=10.0, y1=10.0):
    return BoundingBox(page_index=page_index, x0=x0, y0=y0, x1=x1, y1=y1)


def _paragraph_block(bbox, reading_order=0):
    return Block(
        id="b1",
        type=BlockType.PARAGRAPH,
        bbox=bbox,
        reading_order=reading_order,
        hierarchy_level=0,
        text="hello",
    )


def _doc(pages):
    return UDMDocument(doc_id="doc-1", source_type="native_pdf", pages=pages, asset_dir="/tmp/assets")


def test_valid_document_passes():
    page = Page(index=0, width=612, height=792, blocks=[_paragraph_block(_bbox())])
    validate_udm(_doc([page]))  # must not raise


def test_degenerate_bbox_rejected():
    """A block whose bbox has zero or negative area must be rejected."""
    bad = _paragraph_block(_bbox(x0=10.0, x1=10.0))
    page = Page(index=0, width=612, height=792, blocks=[bad])
    with pytest.raises(ValueError, match="empty/degenerate bbox"):
        validate_udm(_doc([page]))


def test_bbox_page_index_mismatch_rejected():
    """bbox.page_index=1 is a real page in the doc, but this block lives
    in page 0's block list -- a same-document cross-reference bug,
    distinct from referencing a page_index that doesn't exist at all."""
    bad = _paragraph_block(_bbox(page_index=1))
    page0 = Page(index=0, width=612, height=792, blocks=[bad])
    page1 = Page(index=1, width=612, height=792, blocks=[])
    with pytest.raises(ValueError, match="does not match its containing page"):
        validate_udm(_doc([page0, page1]))


def test_bbox_referencing_unknown_page_rejected():
    bad = _paragraph_block(_bbox(page_index=5))
    page = Page(index=0, width=612, height=792, blocks=[bad])
    with pytest.raises(ValueError, match="unknown page_index"):
        validate_udm(_doc([page]))


def test_bbox_escaping_page_bounds_rejected():
    bad = _paragraph_block(_bbox(x0=0.0, y0=0.0, x1=2000.0, y1=10.0))
    page = Page(index=0, width=612, height=792, blocks=[bad])
    with pytest.raises(ValueError, match="escapes page"):
        validate_udm(_doc([page]))


def test_table_block_missing_table_data_rejected():
    bad = Block(
        id="t1",
        type=BlockType.TABLE,
        bbox=_bbox(),
        reading_order=0,
        hierarchy_level=0,
        table=None,
    )
    page = Page(index=0, width=612, height=792, blocks=[bad])
    with pytest.raises(ValueError, match="TABLE but has no table data"):
        validate_udm(_doc([page]))


def test_table_cell_bbox_escaping_table_bbox_rejected():
    """Definition-of-Done named case: every table cell's bbox must fall
    inside its table's bbox."""
    table_bbox = _bbox(x0=0.0, y0=0.0, x1=100.0, y1=50.0)
    escaping_cell = TableCell(
        row=0, col=0, row_span=1, col_span=1, text="x",
        bbox=_bbox(x0=0.0, y0=0.0, x1=500.0, y1=50.0),
    )
    table_block = Block(
        id="t1",
        type=BlockType.TABLE,
        bbox=table_bbox,
        reading_order=0,
        hierarchy_level=0,
        table=Table(bbox=table_bbox, cells=[escaping_cell]),
    )
    page = Page(index=0, width=612, height=792, blocks=[table_block])
    with pytest.raises(ValueError, match="escapes table bbox"):
        validate_udm(_doc([page]))


def test_table_cell_invalid_span_rejected():
    table_bbox = _bbox(x0=0.0, y0=0.0, x1=100.0, y1=50.0)
    bad_cell = TableCell(row=0, col=0, row_span=0, col_span=1, text="x", bbox=table_bbox)
    table_block = Block(
        id="t1",
        type=BlockType.TABLE,
        bbox=table_bbox,
        reading_order=0,
        hierarchy_level=0,
        table=Table(bbox=table_bbox, cells=[bad_cell]),
    )
    page = Page(index=0, width=612, height=792, blocks=[table_block])
    with pytest.raises(ValueError, match="invalid row/col/span"):
        validate_udm(_doc([page]))


def test_duplicate_reading_order_rejected():
    """Phase 3 relies on reading_order being unique document-wide (it's
    what section-building walks in order); a normalizer bug that
    assigns the same reading_order to two blocks must be caught."""
    block_a = Block(id="a", type=BlockType.PARAGRAPH, bbox=_bbox(), reading_order=0, hierarchy_level=0, text="a")
    block_b = Block(id="b", type=BlockType.PARAGRAPH, bbox=_bbox(y0=20, y1=30), reading_order=0, hierarchy_level=0, text="b")
    page = Page(index=0, width=612, height=792, blocks=[block_a, block_b])
    with pytest.raises(ValueError, match="duplicate reading_order"):
        validate_udm(_doc([page]))


def test_section_referencing_unknown_block_rejected():
    page = Page(index=0, width=612, height=792, blocks=[_paragraph_block(_bbox())])
    doc = _doc([page])
    doc.sections = [Section(heading_block_id=None, title=None, hierarchy_level=-1, block_ids=["does-not-exist"])]
    with pytest.raises(ValueError, match="unknown block"):
        validate_udm(doc)


def test_section_referencing_unknown_heading_rejected():
    page = Page(index=0, width=612, height=792, blocks=[_paragraph_block(_bbox())])
    doc = _doc([page])
    doc.sections = [Section(heading_block_id="does-not-exist", title="X", hierarchy_level=1)]
    with pytest.raises(ValueError, match="unknown heading_block_id"):
        validate_udm(doc)
