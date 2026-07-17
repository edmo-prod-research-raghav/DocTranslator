"""Block -> HTML fragment, for `Page.insert_htmlbox`.

`insert_htmlbox` renders a small HTML/CSS document into a rectangle and
subset-embeds any `@font-face` it references. That is the whole reason the V2
renderer speaks HTML at all: it buys correct HarfBuzz line-breaking, real
bold/italic runs, `<ul>`/`<ol>` list markers, and built-in auto-shrink -- none
of which the V1 hand-rolled `drawString` loop had.

This module produces ONLY the fragment (the visible content, with per-block
inline style). The `@font-face` rules and the Archive that satisfies them come
from `fonts.archive_and_css()` and are passed to `insert_htmlbox` separately as
its `css`/`archive` arguments. Keeping the two apart means the (large) font CSS
is built once per document, while the (tiny) fragment is built once per block.

Sizes are emitted in CSS `pt`, which MuPDF maps 1:1 to PDF points (verified:
a 72pt span renders at size 72.0). So a translated paragraph keeps the source
paragraph's real point size unless the fit engine deliberately scales it.
"""

from html import escape

from app.models.udm import Block, BlockType
from app.pipeline.render_inplace import fonts

_DEFAULT_COLOR = "#000000"


def text_of(block: Block) -> str:
    """The string to draw: the translation if present, else the source text."""
    return block.translated_text or block.text or ""


def _color(block: Block) -> str:
    if block.typography and block.typography.color_hex:
        hex_value = block.typography.color_hex.strip()
        if hex_value.startswith("#") and len(hex_value) in (4, 7):
            return hex_value
    return _DEFAULT_COLOR


def _base_style(block: Block, size_pt: float, leading_pt: float) -> str:
    typography = block.typography
    weight = "bold" if (typography and typography.is_bold) else "normal"
    style = "italic" if (typography and typography.is_italic) else "normal"
    return (
        f"font-family:{fonts.css_family(typography)};"
        f"font-size:{size_pt:.2f}pt;"
        f"line-height:{leading_pt:.2f}pt;"
        f"color:{_color(block)};"
        f"font-weight:{weight};"
        f"font-style:{style};"
        "margin:0;padding:0;"
    )


def fragment(block: Block, size_pt: float, leading_pt: float, text: str | None = None) -> str:
    """The HTML fragment for a text/heading/list block.

    `text` overrides the block's own text -- used by the continuation path to
    render a spilled tail (and its "(continued...)" prefix) without mutating
    the block. Newlines become `<br>`; a LIST block's lines become `<li>`s so
    the marker column is drawn by the HTML engine, not faked with a bullet
    character the font might not carry.
    """
    body = text if text is not None else text_of(block)
    style = _base_style(block, size_pt, leading_pt)

    if block.type == BlockType.LIST:
        items = [escape(line) for line in body.split("\n") if line.strip()]
        lis = "".join(f"<li>{item}</li>" for item in items) or "<li></li>"
        return f'<ul style="{style}list-style-position:inside;">{lis}</ul>'

    lines = "<br>".join(escape(line) for line in body.split("\n"))
    return f'<div style="{style}">{lines}</div>'


def cell_fragment(block: Block, text: str, size_pt: float, leading_pt: float) -> str:
    """A table cell's fragment. Cells never wrap into `<li>`s and never carry a
    continuation; they shrink to `s_min` and clip (section 5.5), because the
    grid ruling them is immovable vector art on the original page."""
    style = _base_style(block, size_pt, leading_pt)
    inner = "<br>".join(escape(line) for line in text.split("\n"))
    return f'<div style="{style}">{inner}</div>'
