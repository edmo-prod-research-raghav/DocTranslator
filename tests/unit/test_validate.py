"""Unit tests for Phase 8 validation (app.pipeline.validate).

The Definition of Done is explicit that a validator is only worth having if
each check is proven to CATCH its failure mode. A test suite that only ever
feeds it good PDFs proves the checks run, not that they work -- a validator
whose every check returned "fine" unconditionally would pass such a suite.

So each check gets two tests: it passes a genuinely good render, and it
fails a PDF that has been deliberately broken in exactly that one way (and,
where it matters, that the OTHER checks aren't the ones firing).

The good PDFs come from the real Phase 7 renderer. The broken ones are
hand-drawn with reportlab, so the breakage is real -- text truly drawn off
the page, a table truly never drawn -- rather than mocked.
"""

import uuid

import pytest
from reportlab.lib.colors import black
from reportlab.pdfgen import canvas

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
from app.pipeline.render import render
from app.pipeline.validate import (
    CHECKS,
    ValidationFailedError,
    validate,
    validate_render,
)
from app.services import font_manager

PAGE_WIDTH = 612.0
PAGE_HEIGHT = 792.0


def _bbox(y0, y1, x0=72.0, x1=540.0, page_index=0) -> BoundingBox:
    return BoundingBox(page_index=page_index, x0=x0, y0=y0, x1=x1, y1=y1)


def _typo(size=11.0, family="Helvetica", bold=False) -> Typography:
    return Typography(
        font_family=family,
        font_size=size,
        is_bold=bold,
        is_italic=False,
        color_hex="#000000",
        script="latin",
        leading=size * 1.2,
    )


def _block(type_, bbox, translated=None, text=None, table=None, asset=None, order=0, typo=None) -> Block:
    return Block(
        id=str(uuid.uuid4()),
        type=type_,
        bbox=bbox,
        typography=typo if typo is not None else (None if type_ in (BlockType.IMAGE, BlockType.SIGNATURE) else _typo()),
        reading_order=order,
        hierarchy_level=0,
        text=text,
        translated_text=translated,
        table=table,
        image_asset_id=asset,
    )


def _doc(pages, asset_dir="/tmp/assets") -> UDMDocument:
    return UDMDocument(
        doc_id="doc-1",
        source_type="native_pdf",
        source_language="es",
        pages=pages,
        asset_dir=str(asset_dir),
    )


def _page(blocks, index=0) -> Page:
    return Page(index=index, width=PAGE_WIDTH, height=PAGE_HEIGHT, blocks=blocks)


def _table_block(y0=300.0, row_h=20.0) -> Block:
    rows = [["Subject", "Grade"], ["Physics", "92%"], ["Maths", "88%"]]
    cells = []
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cells.append(
                TableCell(
                    row=r,
                    col=c,
                    row_span=1,
                    col_span=1,
                    text=value,
                    translated_text=value,
                    bbox=_bbox(
                        y0 + r * row_h,
                        y0 + (r + 1) * row_h,
                        x0=72.0 + c * 200.0,
                        x1=72.0 + (c + 1) * 200.0,
                    ),
                )
            )
    height = len(rows) * row_h
    return _block(
        BlockType.TABLE,
        _bbox(y0, y0 + height, x0=72.0, x1=472.0),
        table=Table(bbox=_bbox(y0, y0 + height, x0=72.0, x1=472.0), cells=cells),
    )


def _png(path) -> str:
    from PIL import Image

    Image.new("RGB", (120, 60), (200, 30, 30)).save(path)
    return path.name


def _good_document(tmp_path) -> UDMDocument:
    """A document whose real render should pass every check."""
    asset_dir = tmp_path / "assets"
    asset_dir.mkdir(exist_ok=True)
    asset = _png(asset_dir / "sig.png")

    blocks = [
        _block(BlockType.HEADING, _bbox(72, 90), translated="Certificate of Completion", order=0),
        _block(
            BlockType.PARAGRAPH,
            _bbox(110, 160),
            translated="This certifies that the student completed the programme on 2024-06-01.",
            order=1,
        ),
        _table_block(),
        _block(BlockType.SIGNATURE, _bbox(500, 560, x0=72.0, x1=192.0), asset=asset, order=3),
        _block(BlockType.FOOTER, _bbox(740, 758), translated="Page 1 of 1", order=4),
    ]
    blocks[2].reading_order = 2
    return _doc([_page(blocks)], asset_dir=asset_dir)


def _rendered(document, tmp_path, name="out.pdf") -> str:
    path = tmp_path / name
    render(document, str(path))
    return str(path)


def _blank_canvas(path, width=PAGE_WIDTH, height=PAGE_HEIGHT) -> canvas.Canvas:
    c = canvas.Canvas(str(path), pagesize=(width, height))
    font_manager.register_fonts()
    c.setFont("NotoSans", 11)
    c.setFillColor(black)
    return c


# --- the happy path ---------------------------------------------------


def test_a_real_render_passes_every_check(tmp_path):
    document = _good_document(tmp_path)
    pdf = _rendered(document, tmp_path)

    report = validate_render(document, pdf)

    assert report.passed, report.summary()
    assert report.checks_run == list(CHECKS)
    assert report.issues == []


def test_a_word_too_wide_for_its_box_still_validates(tmp_path):
    """Regression, reported from a real scanned document.

    An OCR block's box is tight around the SOURCE word ("Señores"); the
    English translation ("Gentlemen") is wider. The renderer used to chop it
    into "Gentle" / "men" to make it fit, so the text layer no longer
    contained the word, and text_present failed the whole job -- a document
    the user could not have, because of a line break.

    The word now bleeds past its box intact, and the pipeline holds:
    laid out, rendered, and validated end to end.
    """
    from app.pipeline.layout import adapt_layout
    from app.services.text_metrics import metric_font, string_width

    typo = _typo()
    font = metric_font(typo)
    box_width = string_width("Señores", font, typo.font_size)  # the OCR box
    assert string_width("Gentlemen", font, typo.font_size) > box_width  # premise

    block = _block(
        BlockType.PARAGRAPH,
        _bbox(100, 114, x0=72.0, x1=72.0 + box_width),
        text="Señores",
        translated="Gentlemen",
        typo=typo,
    )
    document = _doc([_page([block])])

    adapt_layout(document)
    pdf = _rendered(document, tmp_path)

    import fitz

    with fitz.open(pdf) as opened:
        assert "Gentlemen" in opened[0].get_text()  # whole, not "Gentle men"

    report = validate_render(document, pdf)
    assert report.passed, report.summary()


def test_validate_raises_on_failure_and_returns_on_success(tmp_path):
    document = _good_document(tmp_path)
    pdf = _rendered(document, tmp_path)

    assert validate(document, pdf).passed  # does not raise

    document.pages.append(_page([], index=1))  # UDM now claims a page the PDF lacks
    with pytest.raises(ValidationFailedError) as excinfo:
        validate(document, pdf)

    assert "page_count" in excinfo.value.report.failed_checks


def test_missing_pdf_is_reported_not_crashed(tmp_path):
    report = validate_render(_good_document(tmp_path), str(tmp_path / "never-written.pdf"))

    assert not report.passed
    assert "no PDF was produced" in report.issues[0].message


# --- page_count -------------------------------------------------------


def test_page_count_catches_a_pdf_with_the_wrong_number_of_pages(tmp_path):
    document = _good_document(tmp_path)
    document.pages.append(_page([], index=1))
    document.pages.append(_page([], index=2))

    pdf = tmp_path / "short.pdf"
    c = _blank_canvas(pdf)
    c.drawString(72, 700, "Only one page here")
    c.save()

    report = validate_render(document, str(pdf))

    assert "page_count" in report.failed_checks
    assert "1 page(s)" in report.issues_for("page_count")[0].message


def test_page_count_catches_runaway_pagination(tmp_path):
    """A 2-page source that renders to 40 pages is a layout bug, not an
    expansion -- and every other check would happily pass it."""
    pages = [_page([_block(BlockType.PARAGRAPH, _bbox(72, 90, page_index=i), translated=f"Page {i}")], index=i) for i in range(20)]
    for i, page in enumerate(pages):
        page.blocks[0].bbox.page_index = i
    document = _doc(pages)
    pdf = _rendered(document, tmp_path)

    report = validate_render(document, pdf, source_page_count=2)

    assert "page_count" in report.failed_checks
    assert "ceiling" in report.issues_for("page_count")[0].message


def test_modest_page_growth_is_allowed(tmp_path):
    pages = [_page([_block(BlockType.PARAGRAPH, _bbox(72, 90, page_index=i), translated=f"Page {i}")], index=i) for i in range(3)]
    for i, page in enumerate(pages):
        page.blocks[0].bbox.page_index = i
    document = _doc(pages)
    pdf = _rendered(document, tmp_path)

    report = validate_render(document, pdf, source_page_count=2)

    assert "page_count" not in report.failed_checks


# --- no_overflow ------------------------------------------------------


def test_no_overflow_catches_a_block_laid_out_off_the_page(tmp_path):
    """A block positioned past the bottom edge. This is the case that proves
    why the check cannot rely on the rendered artifact alone: PDF extraction
    CLIPS at the page edge, so the runaway text is not merely mispositioned
    in the evidence -- it is missing from it entirely, and a validator
    looking only at extracted words would call this document clean."""
    good = _block(BlockType.PARAGRAPH, _bbox(100, 118), translated="A properly placed line", order=0)
    runaway = _block(
        BlockType.PARAGRAPH,
        _bbox(PAGE_HEIGHT + 40, PAGE_HEIGHT + 60),  # entirely below the page
        translated="Runaway text below the page edge",
        order=1,
    )
    document = _doc([_page([good, runaway])])
    pdf = _rendered(document, tmp_path)  # the real renderer draws it where it was told to

    import fitz

    with fitz.open(pdf) as opened:
        assert "Runaway" not in opened[0].get_text()  # the evidence really was destroyed

    report = validate_render(document, pdf)

    assert "no_overflow" in report.failed_checks
    assert "outside the 612x792 page" in report.issues_for("no_overflow")[0].message


def test_text_running_off_the_right_edge_is_caught_as_missing_text(tmp_path):
    """The other half of the clipping story, and the reason the two checks
    corroborate each other. Text that starts on-page and runs off the right
    edge is CROPPED by the viewer: the part past the edge is not rendered,
    and PyMuPDF returns the surviving fragment with a bbox only a hair past
    the boundary -- inside the overflow tolerance. It is invisible to a
    geometric check, but it is loudly visible as content that never arrived.
    """
    long_word = "ThisSingleTokenIsFarTooWideToFitInsideTheColumnItWasGiven"
    document = _doc([_page([_block(BlockType.PARAGRAPH, _bbox(100, 118), translated=long_word)])])

    pdf = tmp_path / "spill.pdf"
    c = _blank_canvas(pdf)
    c.drawString(560, PAGE_HEIGHT - 110, long_word)  # starts on-page, runs off the right
    c.save()

    report = validate_render(document, str(pdf))

    assert not report.passed
    assert "text_present" in report.failed_checks
    assert "does not appear on its page" in report.issues_for("text_present")[0].message


# --- no_overlap -------------------------------------------------------


def test_no_overlap_catches_two_blocks_printed_on_top_of_each_other(tmp_path):
    a = "The first paragraph of the document"
    b = "The second paragraph of the document"
    document = _doc(
        [
            _page(
                [
                    _block(BlockType.PARAGRAPH, _bbox(100, 118), translated=a, order=0),
                    _block(BlockType.PARAGRAPH, _bbox(100, 118), translated=b, order=1),
                ]
            )
        ]
    )

    pdf = tmp_path / "overlap.pdf"
    c = _blank_canvas(pdf)
    c.drawString(72, PAGE_HEIGHT - 110, a)
    c.drawString(72, PAGE_HEIGHT - 112, b)  # 2pt apart: printed over each other
    c.save()

    report = validate_render(document, str(pdf))

    assert "no_overlap" in report.failed_checks


def test_normally_spaced_lines_do_not_count_as_overlap(tmp_path):
    document = _good_document(tmp_path)
    pdf = _rendered(document, tmp_path)

    report = validate_render(document, pdf)

    assert "no_overlap" not in report.failed_checks


def test_text_over_a_background_image_is_not_an_overlap_failure(tmp_path):
    """A certificate with a full-page background is not a broken document."""
    asset_dir = tmp_path / "assets"
    asset_dir.mkdir()
    asset = _png(asset_dir / "bg.png")

    blocks = [
        _block(BlockType.IMAGE, _bbox(80, 200, x0=80.0, x1=500.0), asset=asset, order=0),
        _block(BlockType.PARAGRAPH, _bbox(100, 118), translated="Text sitting on the background", order=1),
        _block(BlockType.PARAGRAPH, _bbox(120, 138), translated="More text on the background", order=2),
    ]
    document = _doc([_page(blocks)], asset_dir=asset_dir)

    pdf = tmp_path / "bg.pdf"
    c = _blank_canvas(pdf)
    c.drawString(100, PAGE_HEIGHT - 110, "Text sitting on the background")
    c.drawString(100, PAGE_HEIGHT - 112, "More text on the background")
    c.save()

    report = validate_render(document, str(pdf))

    assert "no_overlap" not in report.failed_checks


# --- text_present -----------------------------------------------------


def test_text_present_catches_a_silently_dropped_block(tmp_path):
    """The check that matters most: every other check passes on a PDF that
    simply lost a paragraph."""
    document = _doc(
        [
            _page(
                [
                    _block(BlockType.PARAGRAPH, _bbox(100, 118), translated="The paragraph that was drawn", order=0),
                    _block(BlockType.PARAGRAPH, _bbox(140, 158), translated="The paragraph that vanished", order=1),
                ]
            )
        ]
    )

    pdf = tmp_path / "dropped.pdf"
    c = _blank_canvas(pdf)
    c.drawString(72, PAGE_HEIGHT - 110, "The paragraph that was drawn")
    c.save()  # the second block is never drawn

    report = validate_render(document, str(pdf))

    assert "text_present" in report.failed_checks
    assert "vanished" in report.issues_for("text_present")[0].message
    assert len(report.issues_for("text_present")) == 1  # only the missing one


def test_text_present_tolerates_line_wrapping(tmp_path):
    """A wrapped paragraph is broken across lines in the extracted text; that
    must not read as missing content."""
    document = _good_document(tmp_path)
    pdf = _rendered(document, tmp_path)

    report = validate_render(document, pdf)

    assert "text_present" not in report.failed_checks


# --- tables_intact ----------------------------------------------------


def test_tables_intact_catches_a_table_that_was_never_drawn(tmp_path):
    document = _doc([_page([_table_block()])])

    pdf = tmp_path / "notable.pdf"
    c = _blank_canvas(pdf)
    c.drawString(72, 400, "No table on this page at all")
    c.save()

    report = validate_render(document, str(pdf))

    assert "tables_intact" in report.failed_checks
    assert "no table is detectable" in report.issues_for("tables_intact")[0].message


def test_tables_intact_catches_a_dropped_cell(tmp_path):
    """The grid can be perfectly drawn while a cell's content is missing --
    structure and content are checked separately for exactly this reason."""
    table = _table_block()
    document = _doc([_page([table])])
    pdf = _rendered(document, tmp_path)

    # Claim a cell value the renderer never drew.
    table.table.cells[3].translated_text = "NEVER-RENDERED-VALUE"

    report = validate_render(document, str(pdf))

    assert "tables_intact" in report.failed_checks
    assert any("NEVER-RENDERED-VALUE" in issue.message for issue in report.issues_for("tables_intact"))


def test_tables_intact_passes_a_real_rendered_table(tmp_path):
    document = _doc([_page([_table_block()])])
    pdf = _rendered(document, tmp_path)

    report = validate_render(document, pdf)

    assert "tables_intact" not in report.failed_checks, report.summary()


def test_tables_intact_catches_a_wrong_shaped_grid(tmp_path):
    table = _table_block()
    document = _doc([_page([table])])
    pdf = _rendered(document, tmp_path)

    # The UDM claims a 4th row that was never drawn.
    for col in range(2):
        table.table.cells.append(
            TableCell(
                row=3,
                col=col,
                row_span=1,
                col_span=1,
                text="",
                translated_text="",
                bbox=_bbox(360.0, 380.0, x0=72.0 + col * 200.0, x1=72.0 + (col + 1) * 200.0),
            )
        )

    report = validate_render(document, str(pdf))

    assert "tables_intact" in report.failed_checks
    assert "UDM defines 4x2" in report.issues_for("tables_intact")[0].message


# --- images_present ---------------------------------------------------


def test_images_present_catches_a_signature_that_was_never_embedded(tmp_path):
    asset_dir = tmp_path / "assets"
    asset_dir.mkdir()
    asset = _png(asset_dir / "sig.png")

    document = _doc(
        [_page([_block(BlockType.SIGNATURE, _bbox(600, 660, x0=72.0, x1=192.0), asset=asset)])],
        asset_dir=asset_dir,
    )

    pdf = tmp_path / "nosig.pdf"
    c = _blank_canvas(pdf)
    c.drawString(72, 400, "A document with no signature image")
    c.save()

    report = validate_render(document, str(pdf))

    assert "images_present" in report.failed_checks
    assert "only 0 image(s)" in report.issues_for("images_present")[0].message


def test_images_present_catches_an_image_embedded_at_the_wrong_place(tmp_path):
    asset_dir = tmp_path / "assets"
    asset_dir.mkdir()
    asset = _png(asset_dir / "sig.png")
    block = _block(BlockType.SIGNATURE, _bbox(600, 660, x0=72.0, x1=192.0), asset=asset)
    document = _doc([_page([block])], asset_dir=asset_dir)

    pdf = _rendered(document, tmp_path)

    # Now claim it should have been somewhere else entirely.
    block.bbox.x0, block.bbox.x1 = 300.0, 420.0

    report = validate_render(document, str(pdf))

    assert "images_present" in report.failed_checks
    assert "not embedded at its bbox" in report.issues_for("images_present")[0].message


def test_images_present_passes_a_real_embedded_asset(tmp_path):
    document = _good_document(tmp_path)
    pdf = _rendered(document, tmp_path)

    report = validate_render(document, pdf)

    assert "images_present" not in report.failed_checks


# --- headers_footers --------------------------------------------------


def test_headers_footers_catches_a_footer_missing_from_a_page(tmp_path):
    footer = _block(BlockType.FOOTER, _bbox(740, 758), translated="Page 1 of 2", order=1)
    document = _doc([_page([_block(BlockType.PARAGRAPH, _bbox(100, 118), translated="Body text", order=0), footer])])

    pdf = tmp_path / "nofooter.pdf"
    c = _blank_canvas(pdf)
    c.drawString(72, PAGE_HEIGHT - 110, "Body text")
    c.save()  # footer never drawn

    report = validate_render(document, str(pdf))

    assert "headers_footers" in report.failed_checks
    assert "Page 1 of 2" in report.issues_for("headers_footers")[0].message


def test_headers_footers_passes_when_furniture_is_drawn(tmp_path):
    document = _good_document(tmp_path)
    pdf = _rendered(document, tmp_path)

    report = validate_render(document, pdf)

    assert "headers_footers" not in report.failed_checks


# --- fonts_embedded ---------------------------------------------------


def test_fonts_embedded_catches_a_base14_render(tmp_path):
    """Base-14 fonts are not embedded: the file depends on the reader's
    machine having them and cannot show a glyph outside WinAnsi."""
    text = "Text drawn in a non-embedded font"
    document = _doc([_page([_block(BlockType.PARAGRAPH, _bbox(100, 118), translated=text)])])

    pdf = tmp_path / "base14.pdf"
    c = canvas.Canvas(str(pdf), pagesize=(PAGE_WIDTH, PAGE_HEIGHT))
    c.setFont("Helvetica", 11)  # a standard font -- no font program in the PDF
    c.drawString(72, PAGE_HEIGHT - 110, text)
    c.save()

    report = validate_render(document, str(pdf))

    assert "fonts_embedded" in report.failed_checks
    assert "Helvetica" in report.issues_for("fonts_embedded")[0].message


def test_fonts_embedded_ignores_a_declared_but_unused_base14_font(tmp_path):
    """reportlab always declares a bare Helvetica as its initial graphics
    state, even when every span is drawn in an embedded font. Checking the
    page's font RESOURCES instead of the fonts its spans actually use would
    fail every good PDF DocFlow produces."""
    document = _good_document(tmp_path)
    pdf = _rendered(document, tmp_path)

    import fitz

    with fitz.open(pdf) as opened:
        declared = {font[3] for font in opened[0].get_fonts()}
    assert "Helvetica" in declared  # the trap is present...

    report = validate_render(document, pdf)

    assert "fonts_embedded" not in report.failed_checks  # ...and not fallen into


def test_fonts_embedded_catches_tofu(tmp_path):
    """A glyph the font cannot draw. Note the extracted text comes back as
    \\x01, NOT as U+FFFD -- a validator that only looked for the replacement
    character would miss the most common real instance of this failure."""
    tofu = chr(0xFFFD) * 2  # built from codepoints, not a source literal
    document = _doc([_page([_block(BlockType.PARAGRAPH, _bbox(100, 118), translated="Broken glyphs")])])

    pdf = tmp_path / "tofu.pdf"
    c = _blank_canvas(pdf)
    c.drawString(72, PAGE_HEIGHT - 110, "Broken glyphs " + tofu)
    c.save()

    report = validate_render(document, str(pdf))

    assert "fonts_embedded" in report.failed_checks
    assert "could not draw" in report.issues_for("fonts_embedded")[0].message


# --- reporting --------------------------------------------------------


def test_report_lists_every_failure_not_just_the_first(tmp_path):
    """"Your document is broken" is far less useful than a list of what is
    broken and where."""
    document = _doc(
        [
            _page(
                [
                    _block(BlockType.PARAGRAPH, _bbox(100, 118), translated="First missing paragraph", order=0),
                    _block(BlockType.PARAGRAPH, _bbox(140, 158), translated="Second missing paragraph", order=1),
                    _block(BlockType.FOOTER, _bbox(740, 758), translated="Missing footer", order=2),
                ]
            )
        ]
    )

    pdf = tmp_path / "empty.pdf"
    c = _blank_canvas(pdf)
    c.drawString(72, 400, "nothing that was asked for")
    c.save()

    report = validate_render(document, str(pdf))

    assert set(report.failed_checks) >= {"text_present", "headers_footers"}
    assert len(report.issues) >= 3
    assert "validation checks failed" in report.summary()
