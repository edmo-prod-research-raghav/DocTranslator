"""Deterministic generator for the golden fixture corpus (V2 plan Section 11).

Run `python tests/fixtures/make_corpus.py` to (re)build every fixture PDF in
this directory. Each fixture targets one specific V2 behaviour:

    transcript_tables.pdf   table-heavy, ruled grid drawn as THIN FILLED RECTS
                            (the probe signal find_tables misses) with a merged
                            header row -> must route to Textract; merged-cell
                            mapping regression
    certificate_seal.pdf    vector seal + raster signature -> both must survive
                            the render PIXEL-IDENTICAL (originals_preserved)
    sop_native_prose.pdf    2 pages of plain prose -> must SKIP Textract
                            entirely (the cost regression)
    hybrid_native_scanned.pdf  page 0 is a raster of a text page (no text
                            layer), page 1 is native -> per-page router must
                            split them (the Short-Stories-in-German bug)
    non_latin.pdf           predominantly non-Latin text -> must be REJECTED
                            with a clean 422, never garbled (Section 8.1).
                            Devanagari when a system font carries it, else
                            Cyrillic (both are gated).
    watermark_text.pdf      a diagonal text-drawn watermark BEHIND body text ->
                            apply_redactions would silently delete it; the
                            renderer's capture/re-insert pass must preserve it
                            (Section 5.4)

Deliberately deterministic -- no dates, no randomness -- so a regenerated
corpus diffs clean. Pure PyMuPDF + PIL; generating costs nothing and never
touches AWS.
"""

import io
from pathlib import Path

import fitz
from PIL import Image, ImageDraw

HERE = Path(__file__).parent

LETTER = (612, 792)

# System fonts that carry Devanagari, tried in order; Cyrillic fallback.
_DEVANAGARI_FONTS = (
    r"C:\Windows\Fonts\Nirmala.ttf",
    r"C:\Windows\Fonts\NirmalaB.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
)
_CYRILLIC_FONTS = (
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\calibri.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)

_DEVANAGARI_TEXT = [
    "उद्देश्य का विवरण",  # उद्देश्य का विवरण
    "मैं एक मेहनती छात्र हूँ।",
    "मुझे कंप्यूटर विज्ञान पढ़ना है।",
    "यह मेरा सपना है।",
]
_CYRILLIC_TEXT = [
    "Заявление о целях",  # Заявление о целях
    "Я трудолюбивый студент.",
    "Я хочу изучать информатику.",
    "Это моя мечта.",
]


def _first_existing(paths: tuple[str, ...]) -> str | None:
    for path in paths:
        if Path(path).is_file():
            return path
    return None


def _rule_h(page: fitz.Page, x0: float, x1: float, y: float, thickness: float = 0.6) -> None:
    """A horizontal ruling drawn as a THIN FILLED RECT -- the way real-world
    form producers draw grids, and the probe signal find_tables misses."""
    page.draw_rect(fitz.Rect(x0, y - thickness / 2, x1, y + thickness / 2), fill=(0.2, 0.2, 0.2), width=0)


def _rule_v(page: fitz.Page, y0: float, y1: float, x: float, thickness: float = 0.6) -> None:
    page.draw_rect(fitz.Rect(x - thickness / 2, y0, x + thickness / 2, y1), fill=(0.2, 0.2, 0.2), width=0)


def make_transcript_tables() -> None:
    doc = fitz.open()
    page = doc.new_page(width=LETTER[0], height=LETTER[1])
    page.insert_text((72, 60), "UNIVERSIDAD NACIONAL DE EJEMPLO", fontname="hebo", fontsize=16)
    page.insert_text((72, 80), "Certificado Academico Oficial", fontname="helv", fontsize=11)

    # A 5-column grade table whose header row is one MERGED cell spanning all
    # columns (no vertical rules cross it), plus a 2-row merged cell in col 0.
    x0, x1 = 72, 540
    cols = [72, 220, 320, 420, 480, 540]
    top, row_h, rows = 120, 24, 7
    ys = [top + i * row_h for i in range(rows + 1)]

    for y in ys:
        _rule_h(page, x0, x1, y)
    # Verticals: skip the header band (rows 0) so it reads as one merged cell.
    for x in cols:
        _rule_v(page, ys[1], ys[-1], x)
    _rule_v(page, ys[0], ys[1], x0)
    _rule_v(page, ys[0], ys[1], x1)
    # Merge rows 2-3 in column 0: erase nothing (we simply do not draw the
    # divider), i.e. skip the horizontal rule between ys[3] inside col 0 --
    # approximated by painting paper over it.
    page.draw_rect(fitz.Rect(cols[0] + 1, ys[3] - 1, cols[1] - 1, ys[3] + 1), fill=(1, 1, 1), width=0)

    page.insert_text((x0 + 8, ys[1] - 8), "EXPEDIENTE ACADEMICO - SEMESTRE I", fontname="hebo", fontsize=10)
    headers = ["Asignatura", "Codigo", "Creditos", "Nota", "Obs."]
    for ci, header in enumerate(headers):
        page.insert_text((cols[ci] + 6, ys[2] - 8), header, fontname="hebo", fontsize=9)
    rows_data = [
        ["Matematicas Avanzadas", "MAT301", "6", "9.2", ""],
        ["(anual)", "", "", "", ""],
        ["Fisica Cuantica", "FIS402", "5", "8.7", ""],
        ["Programacion", "INF210", "4", "9.8", "MH"],
        ["Historia de la Ciencia", "HUM105", "3", "8.1", ""],
    ]
    for ri, row in enumerate(rows_data):
        for ci, cell in enumerate(row):
            if cell:
                page.insert_text((cols[ci] + 6, ys[ri + 3] - 8), cell, fontname="helv", fontsize=9)

    page.insert_text((72, ys[-1] + 30), "Promedio general: 8.95 (sobresaliente)", fontname="helv", fontsize=10)
    doc.save(HERE / "transcript_tables.pdf", deflate=True)
    doc.close()


def _signature_png() -> bytes:
    """A raster signature squiggle -- deterministic, no fonts involved."""
    img = Image.new("RGB", (360, 120), "white")
    draw = ImageDraw.Draw(img)
    points = [(20 + i * 8, 60 + int(34 * __import__("math").sin(i / 2.1)) - i % 7) for i in range(40)]
    draw.line(points, fill=(20, 24, 96), width=4)
    draw.line([(20, 95), (340, 95)], fill=(90, 90, 90), width=2)
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue()


def make_certificate_seal() -> None:
    doc = fitz.open()
    page = doc.new_page(width=LETTER[0], height=LETTER[1])
    # Ornamental border: vector line-art that MUST survive redaction.
    page.draw_rect(fitz.Rect(36, 36, 576, 756), color=(0.55, 0.42, 0.10), width=3)
    page.draw_rect(fitz.Rect(44, 44, 568, 748), color=(0.55, 0.42, 0.10), width=1)

    page.insert_text((150, 140), "CERTIFICAT D'EXCELLENCE", fontname="hebo", fontsize=22)
    page.insert_text((100, 220), "Ce certificat est decerne a Madame Claire Fontaine", fontname="helv", fontsize=12)
    page.insert_text((100, 250), "pour avoir obtenu la premiere place au concours national", fontname="helv", fontsize=12)
    page.insert_text((100, 280), "de mathematiques, session de printemps.", fontname="helv", fontsize=12)

    # A vector SEAL: concentric circles + radial ticks, bottom-left.
    center, r = fitz.Point(150, 620), 60
    page.draw_circle(center, r, color=(0.62, 0.08, 0.08), width=4)
    page.draw_circle(center, r - 12, color=(0.62, 0.08, 0.08), width=1.5)
    import math

    for i in range(24):
        angle = i * math.pi / 12
        p0 = fitz.Point(center.x + (r - 4) * math.cos(angle), center.y + (r - 4) * math.sin(angle))
        p1 = fitz.Point(center.x + r * math.cos(angle), center.y + r * math.sin(angle))
        page.draw_line(p0, p1, color=(0.62, 0.08, 0.08), width=1.5)
    page.insert_text((center.x - 32, center.y + 4), "SCEAU", fontname="hebo", fontsize=12, color=(0.62, 0.08, 0.08))

    # A raster SIGNATURE, bottom-right (the SIGNATURES feature's whole point).
    page.insert_image(fitz.Rect(360, 580, 540, 640), stream=_signature_png())
    page.insert_text((400, 660), "La Directrice", fontname="heit", fontsize=10)
    doc.save(HERE / "certificate_seal.pdf", deflate=True)
    doc.close()


def make_sop_native_prose() -> None:
    paragraphs = [
        "Statement of Purpose",
        "Desde pequena he sentido una profunda curiosidad por el funcionamiento de las "
        "maquinas y los sistemas que gobiernan nuestro mundo. Esa curiosidad me llevo a "
        "estudiar ingenieria informatica en la Universidad de Ejemplo, donde descubri mi "
        "pasion por el aprendizaje automatico.",
        "Durante mis estudios de grado participe en tres proyectos de investigacion sobre "
        "procesamiento del lenguaje natural. El primero, dirigido por la profesora Marta "
        "Vidal, exploraba la traduccion automatica de documentos administrativos, un "
        "problema que combina precision terminologica con fidelidad visual.",
        "Mi objetivo profesional es disenar sistemas de traduccion documental que preserven "
        "no solo el significado del texto sino tambien la identidad visual del documento "
        "original: sus sellos, sus firmas y su tipografia.",
    ]
    doc = fitz.open()
    for page_number in range(2):
        page = doc.new_page(width=LETTER[0], height=LETTER[1])
        y = 90
        for i, text in enumerate(paragraphs):
            if page_number == 1 and i == 0:
                text = "Statement of Purpose (continuacion)"
            fontname = "hebo" if i == 0 else "helv"
            size = 15 if i == 0 else 11
            rect = fitz.Rect(72, y, 540, y + 150)
            page.insert_textbox(rect, text, fontname=fontname, fontsize=size, lineheight=1.4)
            y += 40 if i == 0 else 120
    doc.save(HERE / "sop_native_prose.pdf", deflate=True)
    doc.close()


def make_hybrid_native_scanned() -> None:
    # Render a text page, rasterize it, and embed the RASTER as page 0 (a
    # "scan": ink but no text layer). Page 1 is genuinely native.
    scratch = fitz.open()
    src = scratch.new_page(width=LETTER[0], height=LETTER[1])
    src.insert_text((72, 100), "GESCANNTES DECKBLATT", fontname="hebo", fontsize=20)
    src.insert_text((72, 140), "Dieses Blatt wurde eingescannt und hat keine Textebene.", fontname="helv", fontsize=12)
    src.insert_text((72, 170), "Der Router muss diese Seite an Textract schicken.", fontname="helv", fontsize=12)
    pixmap = src.get_pixmap(dpi=150)
    scratch.close()

    doc = fitz.open()
    scanned = doc.new_page(width=LETTER[0], height=LETTER[1])
    scanned.insert_image(scanned.rect, pixmap=pixmap)
    native = doc.new_page(width=LETTER[0], height=LETTER[1])
    native.insert_text((72, 90), "Kapitel Eins", fontname="hebo", fontsize=16)
    native.insert_textbox(
        fitz.Rect(72, 120, 540, 400),
        "Dies ist eine gewoehnliche native Textseite. Der Router muss sie mit PyMuPDF "
        "extrahieren und darf dafuer keinen einzigen Textract-Aufruf bezahlen. Genau das "
        "war der Hybrid-Fehler der ersten Version: die gescannte Titelseite wurde einfach "
        "verworfen, weil das ganze Dokument als nativ galt.",
        fontname="helv",
        fontsize=11,
        lineheight=1.4,
    )
    doc.save(HERE / "hybrid_native_scanned.pdf", deflate=True)
    doc.close()


def make_non_latin() -> None:
    fontfile = _first_existing(_DEVANAGARI_FONTS)
    lines = _DEVANAGARI_TEXT
    if fontfile is None:
        fontfile = _first_existing(_CYRILLIC_FONTS)
        lines = _CYRILLIC_TEXT
    if fontfile is None:
        raise SystemExit("no system font found for a non-Latin fixture; install one or skip")

    doc = fitz.open()
    page = doc.new_page(width=LETTER[0], height=LETTER[1])
    y = 100
    for i, line in enumerate(lines):
        size = 18 if i == 0 else 12
        page.insert_text((72, y), line, fontname="nonlatin", fontfile=fontfile, fontsize=size)
        y += 44 if i == 0 else 30
    doc.save(HERE / "non_latin.pdf", deflate=True)
    doc.close()


def make_watermark_text() -> None:
    doc = fitz.open()
    page = doc.new_page(width=LETTER[0], height=LETTER[1])
    # The watermark FIRST, so it sits behind the body text in the content
    # stream: huge, rotated, light grey -- everything 5.4's capture pass keys on.
    pivot = fitz.Point(140, 560)
    page.insert_text(
        pivot,
        "COPIA",
        fontname="hebo",
        fontsize=96,
        color=(0.82, 0.82, 0.82),
        morph=(pivot, fitz.Matrix(-35)),
    )
    page.insert_text((72, 80), "Carta de Recomendacion", fontname="hebo", fontsize=16)
    body = (
        "A quien corresponda: tengo el placer de recomendar al senor Andres Rojas, quien "
        "trabajo bajo mi supervision durante tres anos como analista de datos. Su rigor "
        "tecnico y su capacidad de comunicacion fueron sobresalientes en todo momento."
    )
    page.insert_textbox(fitz.Rect(72, 110, 540, 400), body, fontname="helv", fontsize=11, lineheight=1.5)
    page.insert_textbox(
        fitz.Rect(72, 420, 540, 560),
        "Quedo a su disposicion para ampliar cualquier detalle de esta recomendacion.",
        fontname="helv",
        fontsize=11,
        lineheight=1.5,
    )
    doc.save(HERE / "watermark_text.pdf", deflate=True)
    doc.close()


def main() -> None:
    make_transcript_tables()
    make_certificate_seal()
    make_sop_native_prose()
    make_hybrid_native_scanned()
    make_non_latin()
    make_watermark_text()
    for pdf in sorted(HERE.glob("*.pdf")):
        print(f"  {pdf.name}: {pdf.stat().st_size} bytes")


if __name__ == "__main__":
    main()
