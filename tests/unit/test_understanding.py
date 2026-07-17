"""Unit tests for Phase 3 document understanding (app.pipeline.understanding).

Builds UDMDocument fixtures directly (no normalizer/file dependency) --
understand() operates purely on the UDM, so this exercises it in
isolation exactly as it will run in Phase 9, without needing a real
PDF/DOCX/image on disk.
"""

import uuid

from app.models.udm import (
    Block,
    BlockType,
    BoundingBox,
    Page,
    Table,
    TableCell,
    Typography,
    UDMDocument,
)
from app.pipeline.understanding import understand

PAGE_WIDTH = 612.0
PAGE_HEIGHT = 792.0


def _bbox(page_index, x0, y0, x1, y1) -> BoundingBox:
    return BoundingBox(page_index=page_index, x0=x0, y0=y0, x1=x1, y1=y1)


def _typography() -> Typography:
    return Typography(font_family="Helvetica", font_size=11.0, is_bold=False, is_italic=False, color_hex="#000000", script="latin")


def _block(
    type_,
    bbox,
    text=None,
    reading_order=0,
    hierarchy_level=0,
    is_critical=False,
    table=None,
) -> Block:
    return Block(
        id=str(uuid.uuid4()),
        type=type_,
        bbox=bbox,
        typography=_typography() if text is not None else None,
        reading_order=reading_order,
        hierarchy_level=hierarchy_level,
        is_critical=is_critical,
        text=text,
        table=table,
    )


def _doc(pages, source_type="native_pdf", source_language=None) -> UDMDocument:
    return UDMDocument(
        doc_id="doc-1",
        source_type=source_type,
        source_language=source_language,
        pages=pages,
        asset_dir="/tmp/assets",
    )


# --- language detection -----------------------------------------------


def test_detects_english_from_paragraph_text():
    blocks = [
        _block(
            BlockType.PARAGRAPH,
            _bbox(0, 72, 100, 540, 300),
            text="This is a clear English paragraph written for language detection testing purposes.",
            reading_order=0,
        )
    ]
    doc = _doc([Page(index=0, width=PAGE_WIDTH, height=PAGE_HEIGHT, blocks=blocks)])

    result = understand(doc)

    assert result.source_language == "en"


def test_detects_french_from_heading_and_paragraph():
    blocks = [
        _block(BlockType.HEADING, _bbox(0, 72, 100, 540, 130), text="Titre du Document", reading_order=0, hierarchy_level=1),
        _block(
            BlockType.PARAGRAPH,
            _bbox(0, 72, 140, 540, 300),
            text="Ceci est un paragraphe clair ecrit en francais pour tester la detection de la langue.",
            reading_order=1,
        ),
    ]
    doc = _doc([Page(index=0, width=PAGE_WIDTH, height=PAGE_HEIGHT, blocks=blocks)])

    result = understand(doc)

    assert result.source_language == "fr"


def test_table_only_text_does_not_affect_language_and_keeps_existing_value():
    table = Table(
        bbox=_bbox(0, 72, 100, 300, 200),
        cells=[TableCell(row=0, col=0, row_span=1, col_span=1, text="42", bbox=_bbox(0, 72, 100, 150, 150))],
    )
    blocks = [_block(BlockType.TABLE, _bbox(0, 72, 100, 300, 200), table=table, reading_order=0, is_critical=True)]
    doc = _doc([Page(index=0, width=PAGE_WIDTH, height=PAGE_HEIGHT, blocks=blocks)], source_language="es")

    result = understand(doc)

    assert result.source_language == "es"


# --- critical-flag enforcement ------------------------------------------


def test_enforces_critical_flag_on_table_signature_header_footer():
    table = Table(bbox=_bbox(0, 72, 400, 300, 460), cells=[])
    blocks = [
        _block(BlockType.TABLE, _bbox(0, 72, 400, 300, 460), table=table, reading_order=0, is_critical=False),
        _block(BlockType.SIGNATURE, _bbox(0, 72, 500, 200, 550), reading_order=1, is_critical=False),
        _block(BlockType.HEADER, _bbox(0, 72, 20, 540, 50), text="Header", reading_order=2, is_critical=False),
        _block(BlockType.FOOTER, _bbox(0, 72, 760, 540, 780), text="Footer", reading_order=3, is_critical=False),
        _block(BlockType.PARAGRAPH, _bbox(0, 72, 100, 540, 300), text="Body text.", reading_order=4, is_critical=False),
    ]
    doc = _doc([Page(index=0, width=PAGE_WIDTH, height=PAGE_HEIGHT, blocks=blocks)])

    result = understand(doc)

    by_type = {b.type: b for page in result.pages for b in page.blocks}
    assert by_type[BlockType.TABLE].is_critical is True
    assert by_type[BlockType.SIGNATURE].is_critical is True
    assert by_type[BlockType.HEADER].is_critical is True
    assert by_type[BlockType.FOOTER].is_critical is True
    assert by_type[BlockType.PARAGRAPH].is_critical is False


# --- reading order / column detection -----------------------------------


def test_single_column_page_order_is_preserved():
    blocks = [
        _block(BlockType.HEADING, _bbox(0, 72, 60, 540, 90), text="Title", reading_order=0, hierarchy_level=1),
        _block(BlockType.PARAGRAPH, _bbox(0, 72, 100, 540, 200), text="First paragraph.", reading_order=1),
        _block(BlockType.PARAGRAPH, _bbox(0, 72, 210, 540, 300), text="Second paragraph.", reading_order=2),
    ]
    doc = _doc([Page(index=0, width=PAGE_WIDTH, height=PAGE_HEIGHT, blocks=blocks)])

    result = understand(doc)

    texts = [b.text for b in result.pages[0].blocks]
    assert texts == ["Title", "First paragraph.", "Second paragraph."]
    orders = [b.reading_order for b in result.pages[0].blocks]
    assert orders == [0, 1, 2]


def test_two_column_page_is_reordered_column_by_column():
    """Blocks arrive interleaved by y0 (left line 1, right line 1, left
    line 2, right line 2) as a naive top-to-bottom sort would produce --
    understand() must recognize the column gap and read the whole left
    column before the whole right column."""
    left_x0, left_x1 = 72.0, 290.0
    right_x0, right_x1 = 320.0, 540.0
    blocks = [
        _block(BlockType.PARAGRAPH, _bbox(0, left_x0, 100, left_x1, 150), text="Left line 1", reading_order=0),
        _block(BlockType.PARAGRAPH, _bbox(0, right_x0, 100, right_x1, 150), text="Right line 1", reading_order=1),
        _block(BlockType.PARAGRAPH, _bbox(0, left_x0, 160, left_x1, 210), text="Left line 2", reading_order=2),
        _block(BlockType.PARAGRAPH, _bbox(0, right_x0, 160, right_x1, 210), text="Right line 2", reading_order=3),
    ]
    doc = _doc([Page(index=0, width=PAGE_WIDTH, height=PAGE_HEIGHT, blocks=blocks)])

    result = understand(doc)

    texts = [b.text for b in result.pages[0].blocks]
    assert texts == ["Left line 1", "Left line 2", "Right line 1", "Right line 2"]
    orders = [b.reading_order for b in result.pages[0].blocks]
    assert orders == [0, 1, 2, 3]


def test_spanning_title_above_two_columns_stays_first():
    left_x0, left_x1 = 72.0, 290.0
    right_x0, right_x1 = 320.0, 540.0
    blocks = [
        _block(BlockType.PARAGRAPH, _bbox(0, left_x0, 150, left_x1, 200), text="Left line 1", reading_order=1),
        _block(BlockType.PARAGRAPH, _bbox(0, right_x0, 150, right_x1, 200), text="Right line 1", reading_order=2),
        _block(BlockType.HEADING, _bbox(0, 72, 60, 540, 100), text="Full Width Title", reading_order=0, hierarchy_level=1),
        _block(BlockType.PARAGRAPH, _bbox(0, left_x0, 210, left_x1, 260), text="Left line 2", reading_order=3),
        _block(BlockType.PARAGRAPH, _bbox(0, right_x0, 210, right_x1, 260), text="Right line 2", reading_order=4),
    ]
    doc = _doc([Page(index=0, width=PAGE_WIDTH, height=PAGE_HEIGHT, blocks=blocks)])

    result = understand(doc)

    texts = [b.text for b in result.pages[0].blocks]
    assert texts == ["Full Width Title", "Left line 1", "Left line 2", "Right line 1", "Right line 2"]


def test_reading_order_is_renumbered_globally_across_pages():
    page0_blocks = [_block(BlockType.PARAGRAPH, _bbox(0, 72, 100, 540, 200), text="Page 0 text", reading_order=0)]
    page1_blocks = [_block(BlockType.PARAGRAPH, _bbox(1, 72, 100, 540, 200), text="Page 1 text", reading_order=1)]
    doc = _doc(
        [
            Page(index=0, width=PAGE_WIDTH, height=PAGE_HEIGHT, blocks=page0_blocks),
            Page(index=1, width=PAGE_WIDTH, height=PAGE_HEIGHT, blocks=page1_blocks),
        ]
    )

    result = understand(doc)

    orders = [b.reading_order for page in result.pages for b in page.blocks]
    assert orders == [0, 1]


# --- section tree --------------------------------------------------------


def test_sections_are_nested_by_hierarchy_level():
    h1a = _block(BlockType.HEADING, _bbox(0, 72, 60, 540, 90), text="Chapter 1", reading_order=0, hierarchy_level=1)
    p1 = _block(BlockType.PARAGRAPH, _bbox(0, 72, 100, 540, 150), text="Intro paragraph.", reading_order=1)
    h2 = _block(BlockType.HEADING, _bbox(0, 72, 160, 540, 190), text="Section 1.1", reading_order=2, hierarchy_level=2)
    p2 = _block(BlockType.PARAGRAPH, _bbox(0, 72, 200, 540, 250), text="Subsection paragraph.", reading_order=3)
    h1b = _block(BlockType.HEADING, _bbox(0, 72, 260, 540, 290), text="Chapter 2", reading_order=4, hierarchy_level=1)
    p3 = _block(BlockType.PARAGRAPH, _bbox(0, 72, 300, 540, 350), text="Chapter 2 paragraph.", reading_order=5)
    blocks = [h1a, p1, h2, p2, h1b, p3]
    doc = _doc([Page(index=0, width=PAGE_WIDTH, height=PAGE_HEIGHT, blocks=blocks)])

    result = understand(doc)

    sections = result.sections
    assert len(sections) == 2
    assert sections[0].title == "Chapter 1"
    assert sections[0].block_ids == [p1.id]
    assert len(sections[0].subsections) == 1
    assert sections[0].subsections[0].title == "Section 1.1"
    assert sections[0].subsections[0].block_ids == [p2.id]
    assert sections[1].title == "Chapter 2"
    assert sections[1].block_ids == [p3.id]
    assert sections[1].subsections == []


def test_preamble_before_first_heading_is_captured():
    intro = _block(BlockType.PARAGRAPH, _bbox(0, 72, 60, 540, 100), text="Preamble text.", reading_order=0)
    h1 = _block(BlockType.HEADING, _bbox(0, 72, 110, 540, 140), text="Chapter 1", reading_order=1, hierarchy_level=1)
    p1 = _block(BlockType.PARAGRAPH, _bbox(0, 72, 150, 540, 200), text="Body.", reading_order=2)
    doc = _doc([Page(index=0, width=PAGE_WIDTH, height=PAGE_HEIGHT, blocks=[intro, h1, p1])])

    result = understand(doc)

    assert result.sections[0].heading_block_id is None
    assert result.sections[0].block_ids == [intro.id]
    assert result.sections[1].title == "Chapter 1"


def test_no_preamble_section_when_document_starts_with_heading():
    h1 = _block(BlockType.HEADING, _bbox(0, 72, 60, 540, 90), text="Chapter 1", reading_order=0, hierarchy_level=1)
    p1 = _block(BlockType.PARAGRAPH, _bbox(0, 72, 100, 540, 150), text="Body.", reading_order=1)
    doc = _doc([Page(index=0, width=PAGE_WIDTH, height=PAGE_HEIGHT, blocks=[h1, p1])])

    result = understand(doc)

    assert len(result.sections) == 1
    assert result.sections[0].heading_block_id == h1.id
