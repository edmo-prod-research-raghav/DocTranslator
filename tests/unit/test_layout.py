"""Unit tests for Phase 6 adaptive layout (app.pipeline.layout).

Blocks here are given boxes that are *tight* around their source text --
one line of text gets a one-line-tall box -- because that is what a real
Phase 2 normalizer extracts. Giving a one-line paragraph a box twice as
tall as it needs would hide every expansion the phase exists to handle.

The source/translation pairs are chosen so each lands in a specific,
verified expansion band:

    'This certifies that the student completed'       -2.0%  minor
    'This certifies that the student has completed'   +7.9%  moderate
    'This certifies that the student has fully ...'  +19.5%  major
    'This is to certify that the student has ...'    +85.1%  extreme

(Measured in the engine's own font -- see FONT below.)
"""

import uuid

import pytest

from app.models.udm import (
    Block,
    BlockType,
    BoundingBox,
    Page,
    Table,
    TableCell,
    Typography,
    UDMDocument,
    validate_udm,
)
from app.pipeline.layout import adapt_layout
from app.services.text_metrics import (
    DEFAULT_LEADING_RATIO,
    metric_font,
    string_width,
    text_height,
    wrap_lines,
)

PAGE_WIDTH = 612.0
PAGE_HEIGHT = 792.0
MARGIN = 72.0
BODY_WIDTH = PAGE_WIDTH - 2 * MARGIN
SIZE = 11.0

SOURCE = "Se certifica que el alumno ha completado"
MINOR = "This certifies that the student completed"
MODERATE = "This certifies that the student has completed"
MAJOR = "This certifies that the student has fully completed"
EXTREME = "This is to certify that the student has successfully completed the programme"


def _bbox(y0, y1, x0=MARGIN, x1=PAGE_WIDTH - MARGIN, page_index=0) -> BoundingBox:
    return BoundingBox(page_index=page_index, x0=x0, y0=y0, x1=x1, y1=y1)


def _typo(size=SIZE) -> Typography:
    return Typography(
        font_family="Helvetica",
        font_size=size,
        is_bold=False,
        is_italic=False,
        color_hex="#000000",
        script="latin",
    )


# The fixtures must size their boxes with the SAME font the engine measures
# with, or a "tight" box would be tight in the wrong metrics and every test
# would be measuring the mismatch instead of the layout.
FONT = metric_font(_typo())


def _block(type_, bbox, text=None, translated=None, size=SIZE, table=None, critical=False, order=0) -> Block:
    return Block(
        id=str(uuid.uuid4()),
        type=type_,
        bbox=bbox,
        typography=None if type_ in (BlockType.IMAGE, BlockType.SIGNATURE) else _typo(size),
        reading_order=order,
        hierarchy_level=0,
        is_critical=critical,
        text=text,
        translated_text=translated,
        table=table,
    )


def _para(y0, source=SOURCE, translated=MINOR, order=0, size=SIZE, width=None, type_=BlockType.PARAGRAPH) -> Block:
    """A paragraph whose box is tight around its SOURCE text -- exactly what
    Phase 2 extraction produces, and the only fixture shape that lets an
    expansion actually show up as an overflow."""
    if width is None:
        width = string_width(source, FONT, size) + 2.0  # source fills its line exactly
    height = text_height(source, width, FONT, size, size * DEFAULT_LEADING_RATIO)
    return _block(
        type_,
        _bbox(y0, y0 + height, x0=MARGIN, x1=MARGIN + width),
        text=source,
        translated=translated,
        size=size,
        order=order,
    )


def _page(blocks, index=0) -> Page:
    return Page(index=index, width=PAGE_WIDTH, height=PAGE_HEIGHT, blocks=blocks)


def _doc(pages) -> UDMDocument:
    return UDMDocument(
        doc_id="doc-1",
        source_type="native_pdf",
        source_language="es",
        pages=pages,
        asset_dir="/tmp/assets",
    )


def _one_page(blocks) -> UDMDocument:
    return _doc([_page(blocks)])


def _fits(block: Block) -> bool:
    """The invariant: the final box holds the final text at the final font."""
    if block.typography is None or not block.translated_text:
        return True
    needed = text_height(
        block.translated_text,
        block.bbox.x1 - block.bbox.x0,
        metric_font(block.typography),
        block.typography.font_size,
        block.typography.leading or block.typography.font_size * DEFAULT_LEADING_RATIO,
    )
    return needed <= (block.bbox.y1 - block.bbox.y0) + 0.5


def _table(rows, translations, y0, row_h=20.0) -> Block:
    cells = []
    col_w = BODY_WIDTH / len(rows[0])
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            cells.append(
                TableCell(
                    row=r,
                    col=c,
                    row_span=1,
                    col_span=1,
                    text=text,
                    translated_text=translations[r][c],
                    bbox=_bbox(
                        y0 + r * row_h,
                        y0 + (r + 1) * row_h,
                        x0=MARGIN + c * col_w,
                        x1=MARGIN + (c + 1) * col_w,
                    ),
                )
            )
    height = len(rows) * row_h
    return _block(
        BlockType.TABLE,
        _bbox(y0, y0 + height),
        table=Table(bbox=_bbox(y0, y0 + height), cells=cells),
        critical=True,
    )


def _expanding_column(count, translated=EXTREME, start=100.0, step=60.0) -> list[Block]:
    """A column of tight paragraphs that all expand -- the standard way to
    force reflow to run out of page."""
    return [_para(start + i * step, translated=translated, order=i) for i in range(count)]


# --- bands ------------------------------------------------------------


def test_minor_expansion_leaves_the_box_and_font_untouched():
    """<5%: keep the original bbox as-is."""
    block = _para(100, translated=MINOR)
    y0, y1 = block.bbox.y0, block.bbox.y1

    adapt_layout(_one_page([block]))

    assert (block.bbox.y0, block.bbox.y1) == (y0, y1)
    assert block.typography.font_size == SIZE
    assert _fits(block)


def test_moderate_expansion_shrinks_the_font_rather_than_the_page():
    """5-15%: the translation now needs two lines in a one-line box. Absorb
    it by stepping the font down and tightening leading -- the box and the
    page geometry are left alone."""
    block = _para(100, translated=MODERATE)
    y0, y1 = block.bbox.y0, block.bbox.y1
    document = _one_page([block])

    adapt_layout(document)

    assert block.typography.font_size < SIZE  # shrunk
    assert block.typography.font_size >= SIZE - 2.0  # within the band's cap
    assert block.typography.leading < block.typography.font_size * DEFAULT_LEADING_RATIO  # tightened
    assert (block.bbox.y0, block.bbox.y1) == (y0, y1)  # box untouched
    assert len(document.pages) == 1
    assert _fits(block)


def test_major_expansion_grows_the_box_and_pushes_later_blocks_down():
    """15-30%: shrinking is capped at 1pt and can't rescue this, so the box
    grows and everything below it reflows down."""
    grower = _para(100, translated=MAJOR, order=0)
    follower = _para(200, translated=MINOR, order=1)
    original_height = grower.bbox.y1 - grower.bbox.y0
    gap = follower.bbox.y0 - grower.bbox.y1

    adapt_layout(_one_page([grower, follower]))

    assert grower.bbox.y1 - grower.bbox.y0 > original_height  # grew
    assert grower.typography.font_size >= SIZE - 1.0  # major band's shrink cap
    assert follower.bbox.y0 > 200  # pushed down
    assert follower.bbox.y0 - grower.bbox.y1 == pytest.approx(gap, abs=0.5)  # gap preserved
    assert _fits(grower)
    assert _fits(follower)


def test_extreme_expansion_grows_the_page_count():
    """>30%: when reflow runs out of page, the document gets another one."""
    blocks = _expanding_column(10, translated=EXTREME * 3)
    document = _one_page(blocks)

    adapt_layout(document)

    assert len(document.pages) > 1
    for block in blocks:
        assert _fits(block)


def test_font_is_never_shrunk_below_the_band_cap():
    """The answer to a 500% expansion is more room, not 4pt body text."""
    block = _para(100, translated=EXTREME * 6)

    adapt_layout(_one_page([block]))

    assert block.typography.font_size >= SIZE - 1.0


# --- invariants -------------------------------------------------------


def test_no_block_ever_escapes_its_page():
    blocks = _expanding_column(12, translated=EXTREME * 2)
    document = _one_page(blocks)

    adapt_layout(document)

    for page in document.pages:
        for block in page.blocks:
            assert block.bbox.y0 >= 0
            assert block.bbox.y1 <= page.height
            assert block.bbox.page_index == page.index


def test_layout_output_passes_udm_validation():
    heading = _para(100, translated=MAJOR, order=0, type_=BlockType.HEADING)
    body = _para(160, translated=EXTREME, order=1)
    table = _table([["Materia", "Nota"], ["Fisica", "92%"]], [["Subject", "Grade"], ["Physics", "92%"]], y0=300)
    table.reading_order = 2

    document = _one_page([heading, body, table])
    adapt_layout(document)

    validate_udm(document)  # must not raise


def test_reading_order_stays_unique_and_sequential_across_new_pages():
    document = _one_page(_expanding_column(10, translated=EXTREME * 3))

    adapt_layout(document)

    orders = [b.reading_order for p in document.pages for b in p.blocks]
    assert orders == sorted(orders)
    assert len(orders) == len(set(orders))


# --- hard rules -------------------------------------------------------


def test_table_is_never_split_across_a_page_boundary():
    """The plan's hard rule. Expanding paragraphs above push the table past
    the bottom of the page; it must move ENTIRELY to the next page rather
    than be sawn in half."""
    body = _expanding_column(8, translated=EXTREME * 3)
    table = _table(
        [["Materia", "Nota"], ["Fisica", "92%"], ["Matematicas", "88%"]],
        [["Subject", "Grade"], ["Physics", "92%"], ["Mathematics", "88%"]],
        y0=640,
    )
    table.reading_order = 8

    document = _one_page([*body, table])
    adapt_layout(document)

    assert len(document.pages) > 1
    page_of_table = next(p for p in document.pages for b in p.blocks if b.id == table.id)
    assert table.bbox.page_index == page_of_table.index
    assert table.bbox.y1 <= page_of_table.height
    # Every cell lives on the table's page, inside the table's box.
    assert all(cell.bbox.page_index == page_of_table.index for cell in table.table.cells)
    assert all(cell.bbox.y0 >= table.bbox.y0 - 1.0 for cell in table.table.cells)
    assert all(cell.bbox.y1 <= table.bbox.y1 + 1.0 for cell in table.table.cells)


def test_table_rows_grow_to_fit_expanded_cell_text():
    table = _table(
        [["Materia", "Nota"], ["Fisica", "92%"]],
        [
            ["Subject", "Grade"],
            ["A very long English subject name that has to wrap onto several lines", "92%"],
        ],
        y0=300,
    )
    original_height = table.bbox.y1 - table.bbox.y0

    adapt_layout(_one_page([table]))

    assert table.bbox.y1 - table.bbox.y0 > original_height  # taller
    # The grid stays a grid: cells in a row still share a top and bottom edge.
    row1 = [c for c in table.table.cells if c.row == 1]
    assert len({round(c.bbox.y0, 3) for c in row1}) == 1
    assert len({round(c.bbox.y1, 3) for c in row1}) == 1
    assert all(c.bbox.y1 <= table.bbox.y1 + 1.0 for c in table.table.cells)


def test_table_font_is_never_shrunk():
    """A table is critical: the answer to a long cell is a taller row, not
    unreadable type."""
    table = _table(
        [["Materia"], ["Fisica"]],
        [["A considerably longer subject heading"], ["Quantum Physics and Relativity"]],
        y0=300,
    )

    adapt_layout(_one_page([table]))

    assert table.typography.font_size == SIZE


def test_signature_is_never_resized_and_never_split():
    body = _expanding_column(8, translated=EXTREME * 3)
    signature = _block(BlockType.SIGNATURE, _bbox(700, 760, x0=72, x1=250), critical=True, order=8)

    document = _one_page([*body, signature])
    adapt_layout(document)

    assert signature.bbox.y1 - signature.bbox.y0 == pytest.approx(60.0)  # never resized
    assert signature.bbox.x1 - signature.bbox.x0 == pytest.approx(178.0)
    page_of_sig = next(p for p in document.pages for b in p.blocks if b.id == signature.id)
    assert signature.bbox.page_index == page_of_sig.index
    assert signature.bbox.y1 <= page_of_sig.height


def test_image_is_never_resized():
    image = _block(BlockType.IMAGE, _bbox(200, 320, x0=72, x1=300), order=1)
    document = _one_page([_para(100, translated=MAJOR, order=0), image])

    adapt_layout(document)

    assert image.bbox.y1 - image.bbox.y0 == pytest.approx(120.0)
    assert image.bbox.x1 - image.bbox.x0 == pytest.approx(228.0)


# --- page furniture ---------------------------------------------------


def test_an_absurd_font_size_is_clamped_rather_than_faithfully_laid_out():
    """The backstop. A broken extraction handed Phase 6 a 188pt font for a
    heading whose real size was 15pt. Phase 6 dutifully laid it out: the
    five-word heading needed 1125pt on a 792pt page, every word was wider than
    the sheet (so each got chopped mid-token), and the render came out clipped
    and printed over every paragraph on the page.

    A fitting algorithm cannot rescue a size that is simply wrong. Clamp it.
    """
    block = _block(
        BlockType.HEADING,
        _bbox(60, 786, x0=72.0, x1=571.0),  # the bogus box spanned the page too
        text="राज्य परिचय",
        translated="Introduction to the State",
        size=188.5,
        order=0,
    )
    document = _one_page([block])

    adapt_layout(document)

    assert block.typography.font_size <= PAGE_HEIGHT * 0.08 + 0.01
    assert _fits(block)  # and it now genuinely fits its box

    # No word is wider than the page any more, so nothing gets chopped.
    font = metric_font(block.typography)
    lines = wrap_lines(
        block.translated_text,
        block.bbox.x1 - block.bbox.x0,
        font,
        block.typography.font_size,
        PAGE_WIDTH - block.bbox.x0,
    )
    assert "Introduction" in " ".join(lines)
    validate_udm(document)


def test_a_fabricated_box_is_re_derived_instead_of_swallowing_the_page():
    """The visible symptom of the bug: the phantom word dragged the heading's
    box across the whole sheet, so the block "contained" every paragraph below
    it and was drawn straight over them.

    If the extraction lied about the font, its box came from the same lie --
    so the box is re-derived from the text rather than believed.
    """
    heading = _block(
        BlockType.HEADING,
        _bbox(60, 786, x0=72.0, x1=571.0),  # claims almost the entire page
        text="राज्य परिचय",
        translated="Introduction to the State",
        size=188.5,
        order=0,
    )
    body = [_para(280 + i * 30, translated=MINOR, order=i + 1) for i in range(6)]
    document = _one_page([heading, *body])

    adapt_layout(document)

    height = heading.bbox.y1 - heading.bbox.y0
    assert height < 0.35 * PAGE_HEIGHT, f"the heading still claims {height:.0f}pt of the page"

    # It no longer overlaps the body it used to be printed across.
    for block in body:
        assert block.bbox.y0 >= heading.bbox.y1 - 0.5, "the heading is still printed over the body"
    validate_udm(document)


def test_a_hairs_worth_of_growth_does_not_cost_a_whole_page():
    """From a real scanned letter. Its content ran close to the bottom edge,
    so the inferred bottom limit landed exactly where the last line ended --
    zero slack. The closing name block then grew by about a point when
    re-measured in Noto, overshot, and was exiled to a second, near-empty
    page. A rounding error must not cost a page."""
    blocks = [
        _para(100 + i * 40, translated=MINOR, order=i) for i in range(15)
    ]
    # The last block sits right on the bottom edge of the source content.
    tail = _para(700, source=SOURCE, translated=MODERATE, order=15)
    document = _one_page([*blocks, tail])

    adapt_layout(document)

    assert len(document.pages) == 1, "a ~1pt overshoot spawned an entire page"
    assert _fits(tail)
    validate_udm(document)


def test_a_genuine_expansion_still_grows_the_page_count():
    """The tolerance absorbs measurement drift, not real expansion -- or it
    would silently print text off the bottom of the page."""
    document = _one_page(_expanding_column(10, translated=EXTREME * 3))

    adapt_layout(document)

    assert len(document.pages) > 1
    for page in document.pages:
        for block in page.blocks:
            assert block.bbox.y1 <= page.height


def test_body_text_never_flows_over_the_footer():
    footer = _block(BlockType.FOOTER, _bbox(740, 770), text="Pagina 1", translated="Page 1", critical=True, order=99)
    body = _expanding_column(9, translated=EXTREME * 2)

    document = _one_page([*body, footer])
    adapt_layout(document)

    for page in document.pages:
        for block in page.blocks:
            if block.type == BlockType.PARAGRAPH:
                assert block.bbox.y1 <= 740.0 + 0.5


def test_footer_is_repeated_on_continuation_pages_with_a_fresh_id():
    footer = _block(BlockType.FOOTER, _bbox(740, 770), text="Pagina", translated="Page", critical=True, order=99)
    body = _expanding_column(9, translated=EXTREME * 3)

    document = _one_page([*body, footer])
    adapt_layout(document)

    assert len(document.pages) > 1
    footers = [b for p in document.pages for b in p.blocks if b.type == BlockType.FOOTER]
    assert len(footers) == len(document.pages)  # one on every page
    assert all(f.translated_text == "Page" for f in footers)
    # Ids stay unique: two blocks sharing an id would both claim one translation.
    assert len({f.id for f in footers}) == len(footers)
    assert all(f.bbox.y0 == 740.0 for f in footers)  # furniture keeps its coordinates


# --- degenerate input -------------------------------------------------


def test_block_taller_than_a_page_is_clamped_not_left_escaping_the_page():
    block = _para(100, translated=EXTREME * 60)
    document = _one_page([block])

    adapt_layout(document)

    page = next(p for p in document.pages for b in p.blocks if b.id == block.id)
    assert block.bbox.y1 <= page.height
    validate_udm(document)  # a bbox escaping the page would fail here


def test_untranslated_document_lays_out_without_crashing():
    block = _para(100, translated=None)
    document = _one_page([block])

    adapt_layout(document)

    validate_udm(document)


def test_empty_page_is_handled():
    document = _doc([Page(index=0, width=PAGE_WIDTH, height=PAGE_HEIGHT, blocks=[])])

    adapt_layout(document)

    assert len(document.pages) == 1


def test_multi_page_source_keeps_its_pages_in_order():
    page0 = _page([_para(100, translated=MINOR, order=0)], index=0)
    second = _para(100, translated=MINOR, order=1)
    second.bbox.page_index = 1
    page1 = _page([second], index=1)

    document = _doc([page0, page1])
    adapt_layout(document)

    assert len(document.pages) == 2
    assert [p.index for p in document.pages] == [0, 1]
    validate_udm(document)


# --- metrics ----------------------------------------------------------


def test_cjk_text_is_measured_by_em_estimate_not_by_bogus_stringwidth():
    """stringWidth silently returns a meaningless number for glyphs the font
    doesn't have (5 CJK glyphs measured as 45.7pt at 12pt under Helvetica) --
    it does not raise. Neither Noto Sans nor the base-14 fonts cover CJK, so
    measurement must fall back to an em estimate rather than trust it."""
    assert string_width("修了証明書", FONT, 12.0) == pytest.approx(5 * 12.0)


def test_cjk_paragraph_wraps_by_character():
    """CJK has no spaces to wrap at, so a greedy word-wrapper would emit one
    enormous overflowing line. Breaking mid-token IS the correct typography
    here -- it is how the script is set."""
    lines = wrap_lines("修了証明書" * 20, width=60.0, font=FONT, size=12.0)

    assert len(lines) > 1
    assert all(string_width(line, FONT, 12.0) <= 60.0 for line in lines)


# --- word integrity ---------------------------------------------------


def test_a_latin_word_is_never_chopped_to_fit_its_box():
    """The reported bug. An OCR box is tight around the SOURCE word
    ("Señores", 42pt); the English translation ("Gentlemen", 57pt) does not
    fit. Chopping it yields "Gentle" / "men" -- not a word, not findable in
    the text layer, and Phase 8 rightly refused the document. A word is an
    atom; the box is only an estimate."""
    box = string_width("Señores", FONT, SIZE)

    lines = wrap_lines("Gentlemen", box, FONT, SIZE)

    assert lines == ["Gentlemen"]
    assert string_width(lines[0], FONT, SIZE) > box  # it bleeds, intact


def test_a_preserved_url_is_never_chopped_across_lines():
    """Worse than untidy: a URL Phase 5 protected with a placeholder round-trip
    would be destroyed at render time by a mid-token break."""
    url = "https://verificar.example.edu/tr-9912"

    lines = wrap_lines(f"Verify at {url} today", 120.0, FONT, SIZE)

    assert url in lines  # on its own line, whole
    assert not any(line.startswith("https://verificar.examp") and line != url for line in lines)


def test_a_token_wider_than_the_hard_limit_is_broken_rather_than_lost():
    """The one case where breaking wins: a token with nowhere left to bleed.
    Running past the page edge means the viewer crops it and the content is
    gone, which is worse than an ugly break."""
    monster = "A" * 400

    lines = wrap_lines(monster, 100.0, FONT, SIZE, max_width=300.0)

    assert len(lines) > 1
    assert all(string_width(line, FONT, SIZE) <= 300.0 + 0.5 for line in lines)
    assert "".join(lines) == monster  # nothing was dropped


def test_layout_keeps_a_too_wide_word_on_one_line():
    """End to end through Phase 6: the block keeps a single line and does not
    grow a spurious second one for the fragment."""
    block = _para(100, source="Señores", translated="Gentlemen")
    document = _one_page([block])

    adapt_layout(document)

    font = metric_font(block.typography)
    lines = wrap_lines(
        block.translated_text,
        block.bbox.x1 - block.bbox.x0,
        font,
        block.typography.font_size,
        PAGE_WIDTH - block.bbox.x0,
    )
    assert lines == ["Gentlemen"]
