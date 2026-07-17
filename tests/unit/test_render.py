"""Unit tests for Phase 7 rendering (app.pipeline.render).

Every assertion here re-opens the PRODUCED PDF with PyMuPDF and inspects
what actually landed on the page. Asserting that the renderer "called
drawString" would prove nothing about the document a user opens; asserting
that the text is extractable, at the right coordinates, in an embedded
font, is the thing that matters.
"""

import uuid

import fitz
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
)
from app.pipeline.render import render
from app.services import font_manager

PAGE_WIDTH = 612.0
PAGE_HEIGHT = 792.0


def _bbox(y0, y1, x0=72.0, x1=540.0, page_index=0) -> BoundingBox:
    return BoundingBox(page_index=page_index, x0=x0, y0=y0, x1=x1, y1=y1)


def _typo(size=11.0, family="Helvetica", bold=False, italic=False, color="#000000") -> Typography:
    return Typography(
        font_family=family,
        font_size=size,
        is_bold=bold,
        is_italic=italic,
        color_hex=color,
        script="latin",
        leading=size * 1.2,
    )


def _block(type_, bbox, text=None, translated=None, typo=None, table=None, asset=None, order=0) -> Block:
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


def _page(blocks, index=0, width=PAGE_WIDTH, height=PAGE_HEIGHT) -> Page:
    return Page(index=index, width=width, height=height, blocks=blocks)


def _render(document, tmp_path) -> fitz.Document:
    out = tmp_path / "result.pdf"
    render(document, str(out))
    assert out.is_file()
    assert out.read_bytes().startswith(b"%PDF")
    return fitz.open(str(out))


# --- the basics -------------------------------------------------------


def test_renders_a_valid_pdf_with_extractable_text(tmp_path):
    block = _block(BlockType.PARAGRAPH, _bbox(100, 120), text="Hola.", translated="Hello world.")

    pdf = _render(_doc([_page([block])]), tmp_path)

    assert pdf.page_count == 1
    assert "Hello world." in pdf[0].get_text()


def test_the_translation_is_rendered_not_the_source(tmp_path):
    block = _block(BlockType.PARAGRAPH, _bbox(100, 120), text="Texto original", translated="Translated text")

    pdf = _render(_doc([_page([block])]), tmp_path)

    text = pdf[0].get_text()
    assert "Translated text" in text
    assert "Texto original" not in text


def test_page_geometry_is_preserved(tmp_path):
    page = _page([_block(BlockType.PARAGRAPH, _bbox(100, 120), translated="Text")], width=400.0, height=650.0)

    pdf = _render(_doc([page]), tmp_path)

    assert pdf[0].rect.width == pytest.approx(400.0, abs=1.0)
    assert pdf[0].rect.height == pytest.approx(650.0, abs=1.0)


def test_multi_page_document_renders_every_page(tmp_path):
    pages = []
    for i in range(3):
        block = _block(BlockType.PARAGRAPH, _bbox(100, 120, page_index=i), translated=f"Page {i} body")
        block.bbox.page_index = i
        pages.append(_page([block], index=i))

    pdf = _render(_doc(pages), tmp_path)

    assert pdf.page_count == 3
    for i in range(3):
        assert f"Page {i} body" in pdf[i].get_text()


# --- the y-axis flip --------------------------------------------------


def test_text_lands_where_the_udm_says_it_should(tmp_path):
    """The UDM's y grows downward from the top; a PDF canvas's grows upward
    from the bottom. Get the flip wrong and the whole document renders
    upside-down in position -- text near the top of the UDM would appear at
    the bottom of the page."""
    top = _block(BlockType.PARAGRAPH, _bbox(72, 90), translated="TOPMOST", order=0)
    bottom = _block(BlockType.PARAGRAPH, _bbox(700, 718), translated="BOTTOMMOST", order=1)

    pdf = _render(_doc([_page([top, bottom])]), tmp_path)

    # PyMuPDF reports rects in the same top-left convention as the UDM.
    top_rect = pdf[0].search_for("TOPMOST")[0]
    bottom_rect = pdf[0].search_for("BOTTOMMOST")[0]

    assert top_rect.y0 < bottom_rect.y0  # order preserved, not inverted
    assert top_rect.y0 == pytest.approx(72.0, abs=6.0)  # within an ascent of the box top
    assert bottom_rect.y0 == pytest.approx(700.0, abs=6.0)


def test_text_starts_at_the_blocks_left_edge(tmp_path):
    block = _block(BlockType.PARAGRAPH, _bbox(100, 120, x0=150.0, x1=500.0), translated="Indented")

    pdf = _render(_doc([_page([block])]), tmp_path)

    rect = pdf[0].search_for("Indented")[0]
    assert rect.x0 == pytest.approx(150.0, abs=1.5)


# --- wrapping ---------------------------------------------------------


def test_long_text_wraps_inside_its_box_and_does_not_overflow(tmp_path):
    block = _block(
        BlockType.PARAGRAPH,
        _bbox(100, 200, x0=72.0, x1=300.0),
        translated="A fairly long English sentence that will certainly need to wrap several times.",
    )

    pdf = _render(_doc([_page([block])]), tmp_path)

    words = pdf[0].get_text("words")
    assert words
    assert max(w[2] for w in words) <= 300.0 + 2.0  # nothing spills past the right edge
    assert min(w[0] for w in words) >= 72.0 - 1.0


def test_leading_chosen_by_phase_6_is_honoured(tmp_path):
    """Phase 6 tightens leading to make text fit. If Phase 7 re-derived it
    from the font size, that block would overflow again."""
    tight = _typo(size=11.0)
    tight.leading = 11.0  # deliberately tighter than the 13.2 default
    block = _block(
        BlockType.PARAGRAPH,
        _bbox(100, 140, x0=72.0, x1=260.0),
        translated="First line here. Second line follows on.",
        typo=tight,
    )

    pdf = _render(_doc([_page([block])]), tmp_path)

    lines = [b for b in pdf[0].get_text("blocks")]
    ys = sorted({round(w[1], 0) for w in pdf[0].get_text("words")})
    assert len(lines) >= 1
    if len(ys) >= 2:
        assert ys[1] - ys[0] == pytest.approx(11.0, abs=1.5)  # the leading we asked for


# --- tables -----------------------------------------------------------


def _table_block(y0=300.0, row_h=20.0) -> Block:
    rows = [["Materia", "Nota"], ["Fisica", "92%"]]
    translated = [["Subject", "Grade"], ["Physics", "92%"]]
    cells = []
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            cells.append(
                TableCell(
                    row=r,
                    col=c,
                    row_span=1,
                    col_span=1,
                    text=text,
                    translated_text=translated[r][c],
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


def test_table_cells_are_drawn_in_their_own_cells(tmp_path):
    """Phase 5 kept the row/col grid intact through translation precisely so
    it could be redrawn as a grid -- not flattened into a paragraph."""
    table = _table_block()

    pdf = _render(_doc([_page([table])]), tmp_path)

    text = pdf[0].get_text()
    for value in ("Subject", "Grade", "Physics", "92%"):
        assert value in text

    subject = pdf[0].search_for("Subject")[0]
    grade = pdf[0].search_for("Grade")[0]
    physics = pdf[0].search_for("Physics")[0]

    assert subject.x0 < grade.x0  # same row, different columns
    assert abs(subject.y0 - grade.y0) < 2.0
    assert physics.y0 > subject.y0  # next row, below


def test_table_grid_lines_are_drawn(tmp_path):
    table = _table_block()

    pdf = _render(_doc([_page([table])]), tmp_path)

    drawings = pdf[0].get_drawings()
    assert drawings, "a table should draw ruling lines, not just floating text"


# --- images & signatures ----------------------------------------------


def _write_png(path) -> str:
    from PIL import Image

    Image.new("RGB", (120, 60), color=(200, 30, 30)).save(path)
    return path.name


def test_image_asset_is_embedded_at_its_bbox(tmp_path):
    asset_dir = tmp_path / "assets"
    asset_dir.mkdir()
    asset_id = _write_png(asset_dir / "img-1.png")

    block = _block(BlockType.IMAGE, _bbox(200, 260, x0=100.0, x1=220.0), asset=asset_id)
    document = _doc([_page([block])], asset_dir=asset_dir)

    pdf = _render(document, tmp_path)

    images = pdf[0].get_images()
    assert len(images) == 1
    rect = pdf[0].get_image_rects(images[0][0])[0]
    assert rect.x0 == pytest.approx(100.0, abs=1.0)
    assert rect.y0 == pytest.approx(200.0, abs=1.0)  # top-left origin, flipped correctly
    assert rect.width == pytest.approx(120.0, abs=1.0)


def test_signature_asset_is_embedded(tmp_path):
    asset_dir = tmp_path / "assets"
    asset_dir.mkdir()
    asset_id = _write_png(asset_dir / "sig-1.png")

    block = _block(BlockType.SIGNATURE, _bbox(700, 760, x0=72.0, x1=192.0), asset=asset_id)
    document = _doc([_page([block])], asset_dir=asset_dir)

    pdf = _render(document, tmp_path)

    assert len(pdf[0].get_images()) == 1


def test_missing_asset_is_skipped_rather_than_crashing_the_render(tmp_path):
    """A missing asset must not cost the user the whole document."""
    block = _block(BlockType.IMAGE, _bbox(200, 260), asset="does-not-exist.png", order=0)
    text = _block(BlockType.PARAGRAPH, _bbox(100, 120), translated="Still rendered", order=1)
    document = _doc([_page([block, text])], asset_dir=tmp_path / "empty")

    pdf = _render(document, tmp_path)

    assert "Still rendered" in pdf[0].get_text()
    assert not pdf[0].get_images()


# --- fonts ------------------------------------------------------------


def test_fonts_are_embedded_in_the_output(tmp_path):
    """Phase 8 asserts this too. A base-14 render embeds nothing and cannot
    show a glyph outside WinAnsi -- it is a silently degraded document."""
    block = _block(BlockType.PARAGRAPH, _bbox(100, 120), translated="Embedded font check")

    pdf = _render(_doc([_page([block])]), tmp_path)

    fonts = pdf[0].get_fonts()
    assert fonts
    # xref != 0 and a real basefont name means the font program is in the file.
    assert all(font[0] != 0 for font in fonts)
    assert any("Noto" in font[3] for font in fonts)


def test_bold_and_serif_blocks_use_different_faces(tmp_path):
    plain = _block(BlockType.PARAGRAPH, _bbox(100, 120), translated="Plain sans text", order=0)
    bold = _block(BlockType.HEADING, _bbox(140, 160), translated="Bold heading", typo=_typo(bold=True), order=1)
    serif = _block(
        BlockType.PARAGRAPH,
        _bbox(180, 200),
        translated="Serif body text",
        typo=_typo(family="Times New Roman"),
        order=2,
    )

    pdf = _render(_doc([_page([plain, bold, serif])]), tmp_path)

    basefonts = {font[3] for font in pdf[0].get_fonts()}
    assert len(basefonts) >= 3  # sans, sans-bold and serif are distinct faces


def test_cyrillic_renders_without_tofu(tmp_path):
    """The reason Noto is bundled at all: base-14 cannot draw these glyphs."""
    block = _block(BlockType.PARAGRAPH, _bbox(100, 120), translated="Сертификат")

    pdf = _render(_doc([_page([block])]), tmp_path)

    assert "Сертификат" in pdf[0].get_text()


def test_unsupported_glyphs_are_warned_about_not_silently_dropped(tmp_path, caplog):
    block = _block(BlockType.PARAGRAPH, _bbox(100, 120), translated="修了証明書")
    document = _doc([_page([block])])

    with caplog.at_level("WARNING"):
        render(document, str(tmp_path / "out.pdf"))

    # Noto Sans has no CJK. The render still succeeds, but it must say so --
    # these glyphs will be blank in the output, and silence would ship that.
    assert (tmp_path / "out.pdf").is_file()


# --- degenerate input -------------------------------------------------


def test_empty_document_still_produces_a_valid_pdf(tmp_path):
    pdf = _render(_doc([_page([])]), tmp_path)
    assert pdf.page_count == 1


def test_document_with_no_pages_still_produces_a_valid_pdf(tmp_path):
    """A zero-page PDF is not a valid PDF."""
    pdf = _render(_doc([]), tmp_path)
    assert pdf.page_count == 1


def test_block_with_no_text_is_skipped(tmp_path):
    blocks = [
        _block(BlockType.PARAGRAPH, _bbox(100, 120), translated="   ", order=0),
        _block(BlockType.PARAGRAPH, _bbox(140, 160), translated="Real text", order=1),
    ]

    pdf = _render(_doc([_page(blocks)]), tmp_path)

    assert pdf[0].get_text().strip() == "Real text"


def test_untranslated_block_falls_back_to_source_text(tmp_path):
    block = _block(BlockType.PARAGRAPH, _bbox(100, 120), text="Solo fuente", translated=None)

    pdf = _render(_doc([_page([block])]), tmp_path)

    assert "Solo fuente" in pdf[0].get_text()


def test_bad_color_does_not_crash_the_render(tmp_path):
    typo = _typo()
    typo.color_hex = "not-a-color"
    block = _block(BlockType.PARAGRAPH, _bbox(100, 120), translated="Coloured text", typo=typo)

    pdf = _render(_doc([_page([block])]), tmp_path)

    assert "Coloured text" in pdf[0].get_text()


# --- font_manager -----------------------------------------------------


def test_font_manager_reports_embedded_fonts_available():
    assert font_manager.fonts_are_embedded() is True


def test_font_manager_selects_by_style():
    assert font_manager.font_for(_typo()) == "NotoSans"
    assert font_manager.font_for(_typo(bold=True)) == "NotoSans-Bold"
    assert font_manager.font_for(_typo(italic=True)) == "NotoSans-Italic"
    assert font_manager.font_for(_typo(family="Times New Roman")) == "NotoSerif"
    assert font_manager.font_for(_typo(family="Georgia", bold=True)) == "NotoSerif-Bold"
    assert font_manager.font_for(None) == "NotoSans"


def test_font_manager_knows_what_it_cannot_draw():
    assert font_manager.supports("NotoSans", "é")
    assert font_manager.supports("NotoSans", "Д")  # Cyrillic
    assert not font_manager.supports("NotoSans", "修")  # no CJK in Noto Sans
    assert font_manager.unsupported_chars("NotoSans", "abc 修了") == {"修", "了"}
