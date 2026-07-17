"""Shared OCR pipeline for scanned content (Section 4 Phase 2, Section 5.1).

Used by both app.pipeline.normalize.image (standalone PNG/JPEG/TIFF) and
app.pipeline.normalize.pdf_scanned (rasterized scanned PDF pages) -- both
ultimately hand this module a single page-sized raster image and get back
a language-tagged set of paragraph-level text blocks, tables, and a
signature region if one is found. Neither caller needs to know anything
about OpenCV/Tesseract/img2table directly.

Concrete approach (Section 4 Phase 2 "Scanned PDF / Image"):
  - OpenCV preprocessing: grayscale, denoise, deskew (via minAreaRect on
    detected ink contours), adaptive threshold.
  - Tesseract via pytesseract, using `image_to_data` for per-word
    bounding boxes (not just flat text), grouped into paragraph-level
    blocks using Tesseract's own block/paragraph/line hierarchy.
  - img2table (Tesseract-backed) on the same preprocessed image for
    table structure.
  - Signatures/stamps: an inked region in the bottom third of the page
    that Tesseract could not attach to any recognized word is tagged as
    a signature region.

Section 5.1's two-pass language resolution (the chicken-and-egg problem:
OCR accuracy depends on the language pack, but the language isn't known
until after OCR'd text exists):
  1. Tesseract OSD identifies the writing SCRIPT (Latin, Cyrillic, CJK,
     Arabic, ...).
  2. A rough OCR pass runs with a small curated per-script language
     shortlist (not every language sharing that script -- Section 5.1
     is explicit that this keeps OCR fast and accurate).
  3. lingua-language-detector identifies the precise language from that
     rough text.
  4. A final OCR pass re-runs with the single matching Tesseract
     language pack for higher accuracy.
"""

import io
from collections import Counter
from dataclasses import dataclass
from math import ceil
from statistics import median

import cv2
import numpy as np
import pytesseract
from app.pipeline.normalize.table_detector import Img2TableDetector, TableDetector
from lingua import LanguageDetectorBuilder
from loguru import logger
from PIL import Image

from app.core.config import settings

if settings.TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = settings.TESSERACT_CMD

# Per-script curated Tesseract language shortlists for the Section 5.1
# rough OCR pass. Deliberately a curated subset, not every language
# sharing that script -- kept small so the rough pass stays fast and
# accurate (Section 5.1). Languages outside these lists are a known
# coverage limitation (Section 9, open decision) until the expected
# source-language set is confirmed.
_SCRIPT_LANGUAGE_SHORTLISTS: dict[str, str] = {
    "latin": "eng+fra+deu+spa+ita+por",
    "cyrillic": "rus+ukr+bul+srp",
    "greek": "ell",
    "arabic": "ara+fas+urd",
    "hebrew": "heb",
    "devanagari": "hin+mar+nep",
    "cjk": "chi_sim+chi_tra+jpn+kor",
}
_DEFAULT_LANGUAGE_SHORTLIST = "eng"

# lingua ISO 639-1 code -> Tesseract language code, for the precise
# second OCR pass. Covers the languages in the shortlists above plus a
# reasonable additional spread; an unmapped detected language falls
# back to the first language in its script's shortlist.
_LINGUA_ISO_TO_TESSERACT: dict[str, str] = {
    "en": "eng", "fr": "fra", "de": "deu", "es": "spa", "it": "ita", "pt": "por",
    "ru": "rus", "uk": "ukr", "bg": "bul", "sr": "srp",
    "el": "ell",
    "ar": "ara", "fa": "fas", "ur": "urd",
    "he": "heb",
    "hi": "hin", "mr": "mar", "ne": "nep",
    "zh": "chi_sim", "ja": "jpn", "ko": "kor",
    "nl": "nld", "pl": "pol", "ro": "ron", "sv": "swe", "da": "dan", "fi": "fin",
    "tr": "tur", "cs": "ces", "hu": "hun", "vi": "vie", "id": "ind", "th": "tha",
}
# Reverse of the above, for reporting UDMDocument.source_language as a
# standard ISO 639-1 code rather than a Tesseract-specific code.
_TESSERACT_TO_LINGUA_ISO: dict[str, str] = {v: k for k, v in _LINGUA_ISO_TO_TESSERACT.items()}


def tesseract_lang_to_iso(lang: str) -> str:
    return _TESSERACT_TO_LINGUA_ISO.get(lang, lang.split("_")[0][:2])

# Tesseract OSD script name (lowercased) -> UDM Typography.script
# vocabulary (Section 3.2), matching the convention used by the native
# PDF and DOCX normalizers' codepoint-based `_detect_script`.
_TESSERACT_SCRIPT_TO_UDM_SCRIPT: dict[str, str] = {
    "latin": "latin",
    "cyrillic": "cyrillic",
    "greek": "greek",
    "arabic": "arabic",
    "hebrew": "hebrew",
    "devanagari": "devanagari",
    "han": "cjk",
    "hans": "cjk",
    "hant": "cjk",
    "japanese": "cjk",
    "hiragana": "cjk",
    "katakana": "cjk",
    "korean": "cjk",
    "hangul": "cjk",
}
_DEFAULT_UDM_SCRIPT = "latin"

# No word is a tenth of a page tall, and none is the full width of the sheet.
# A box that big is page furniture -- a printed border, a rule, a logo -- that
# Tesseract read as a character. See _is_plausible_word.
_MAX_WORD_HEIGHT_RATIO = 0.10
_MAX_WORD_WIDTH_RATIO = 0.90

# Bottom-third-of-page convention shared with native PDF/DOCX
# normalization's signature heuristic.
_SIGNATURE_ZONE_START = 2.0 / 3.0
# Minimum area (in preprocessed-image pixels) an unrecognized ink blob
# must cover in the signature zone to be treated as a signature rather
# than OCR noise/artifacts.
_MIN_SIGNATURE_AREA_PX = 400

# --- what a signature can plausibly look like -------------------------
#
# The candidates here are whatever ink survives masking out every word
# Tesseract recognized. On a scanned page that is the signature -- and also
# the page's printed border, dust, staple shadows, and rule lines.
#
# The trap, measured on a real scanned letter with a printed frame:
#
#     candidate       bbox      w*h      contourArea   ink px   density   width
#     border frame   602x267   160734       1731        3308      2.1%    99.7%
#     signature      122x62      7564        663         446      5.9%    20.2%
#
# Ranking by bounding-box area (w*h) crowns the frame -- but so does ranking
# by cv2.contourArea (1731 > 663), and so does ranking by raw ink pixels
# (3308 > 446), because a frame is a very long thin line carrying a lot of
# total ink. NONE of the obvious "just use real ink" fixes work.
#
# What separates them is that a frame is SPARSE and IMPLAUSIBLY LARGE: it
# rattles around inside its own bounding box (2% ink) and spans nearly the
# whole page. A signature is a compact, comparatively dense scribble. So the
# geometry is filtered first, and only then is the inkiest survivor chosen.
_SIGNATURE_MAX_WIDTH_RATIO = 0.60  # of the page width
_SIGNATURE_MAX_ZONE_HEIGHT_RATIO = 0.60  # of the signature zone's height
_SIGNATURE_MIN_INK_DENSITY = 0.03  # ink pixels / bounding-box area
_SIGNATURE_MIN_INK_PX = 120  # below this it is dust, not a pen

_DENOISE_STRENGTH = 10
_ADAPTIVE_THRESH_BLOCK_SIZE = 31
_ADAPTIVE_THRESH_C = 15
_DESKEW_MIN_ANGLE = 0.5  # degrees; smaller corrections are skipped

_lingua_detector = None


def _get_lingua_detector():
    global _lingua_detector
    if _lingua_detector is None:
        _lingua_detector = LanguageDetectorBuilder.from_all_languages().build()
    return _lingua_detector


@dataclass
class OcrWord:
    text: str
    left: float
    top: float
    width: float
    height: float
    block_num: int
    par_num: int
    line_num: int


@dataclass
class OcrBlock:
    text: str
    bbox: tuple[float, float, float, float]  # x0, y0, x1, y1 in pixels
    avg_word_height: float


@dataclass
class OcrTableCell:
    row: int
    col: int
    col_span: int
    text: str
    bbox: tuple[float, float, float, float]


@dataclass
class OcrTable:
    bbox: tuple[float, float, float, float]
    cells: list[OcrTableCell]


@dataclass
class OcrSignature:
    bbox: tuple[float, float, float, float]


@dataclass
class OcrPageResult:
    blocks: list[OcrBlock]
    tables: list[OcrTable]
    signature: OcrSignature | None
    language: str  # tesseract language code actually used for the final pass
    iso_language: str  # ISO 639-1 code, for UDMDocument.source_language
    script: str  # UDM script vocabulary


def preprocess(pil_image: Image.Image) -> np.ndarray:
    """Grayscale -> denoise -> deskew -> adaptive threshold. Returns a
    single-channel uint8 array (binarized: ink is near-0, background
    near-255)."""
    rgb = np.array(pil_image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, h=_DENOISE_STRENGTH)
    deskewed = _deskew(denoised)
    return cv2.adaptiveThreshold(
        deskewed,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        _ADAPTIVE_THRESH_BLOCK_SIZE,
        _ADAPTIVE_THRESH_C,
    )


def _deskew(gray: np.ndarray) -> np.ndarray:
    ink_mask = gray < 200
    coords = np.column_stack(np.where(ink_mask))
    if len(coords) < 50:
        return gray  # not enough ink to estimate a reliable skew angle

    # cv2.minAreaRect (OpenCV >= 4.5) reports its angle in [0, 90); values
    # past 45 describe the same rectangle via its other edge, so fold
    # them back down to a small +/-45 degree skew estimate first.
    angle = cv2.minAreaRect(coords.astype(np.float32))[-1]
    if angle > 45:
        angle -= 90
    if abs(angle) < _DESKEW_MIN_ANGLE:
        return gray

    height, width = gray.shape
    center = (width / 2, height / 2)
    # Empirically verified (not assumed): correcting a known +5 degree
    # skew requires rotating by -angle, not +angle.
    matrix = cv2.getRotationMatrix2D(center, -angle, 1.0)
    return cv2.warpAffine(
        gray, matrix, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def _to_png_bytes(image: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="PNG")
    return buf.getvalue()


def detect_script(preprocessed: np.ndarray) -> str:
    """Tesseract OSD script detection (Section 5.1 pass 1), mapped to
    the UDM script vocabulary. Falls back to "latin" if OSD can't run
    (e.g. too little text on the page for a reliable estimate)."""
    try:
        osd = pytesseract.image_to_osd(Image.fromarray(preprocessed), output_type=pytesseract.Output.DICT)
        script = str(osd.get("script", "")).lower()
    except pytesseract.TesseractError:
        return _DEFAULT_UDM_SCRIPT
    return _TESSERACT_SCRIPT_TO_UDM_SCRIPT.get(script, _DEFAULT_UDM_SCRIPT)


def _rough_ocr_text(preprocessed: np.ndarray, lang_shortlist: str) -> str:
    return pytesseract.image_to_string(Image.fromarray(preprocessed), lang=lang_shortlist)


def detect_precise_language(rough_text: str, shortlist: str) -> str:
    """Section 5.1 pass 2: refine the script-level language shortlist
    down to a single Tesseract language code using lingua-language-
    detector's judgement on the rough OCR text. Falls back to the first
    language in the shortlist if detection is inconclusive (e.g. too
    little/no text recognized in the rough pass)."""
    detector = _get_lingua_detector()
    detected = detector.detect_language_of(rough_text) if rough_text.strip() else None
    fallback = shortlist.split("+")[0]
    if detected is None:
        return fallback
    iso_code = detected.iso_code_639_1.name.lower()
    return _LINGUA_ISO_TO_TESSERACT.get(iso_code, fallback)


def _is_plausible_word(word: OcrWord, page_width: int, page_height: int) -> bool:
    """Could this box actually be a word?

    Tesseract will happily "recognize" a page's printed border, a rule, a
    logo or a stamp as a character. Observed on a real scanned Hindi SOP: a
    single 1386x2016px box -- the page frame -- came back as the word 'ह्ः',
    2016px tall on a 2200px page.

    Left in, such a phantom poisons everything downstream. It drags its
    block's bbox out to span the whole sheet, and (because font size is
    derived from word height) it set that block's font to 188pt. The
    translated heading then needed 1125pt of vertical space on a 792pt page,
    every word in it was wider than the page, and the render came out clipped
    and overprinted across the entire page.

    No word is a tenth of a page tall or the full width of a sheet. Judging
    by geometry rather than by confidence is deliberate: Tesseract reports
    these artifacts with perfectly ordinary confidence, and a confidence
    threshold high enough to catch them would throw away real words in
    scripts it finds hard.
    """
    if page_height <= 0 or page_width <= 0:
        return True
    if word.height > page_height * _MAX_WORD_HEIGHT_RATIO:
        return False
    if word.width > page_width * _MAX_WORD_WIDTH_RATIO:
        return False
    return True


def _run_ocr_words(preprocessed: np.ndarray, lang: str) -> list[OcrWord]:
    data = pytesseract.image_to_data(Image.fromarray(preprocessed), lang=lang, output_type=pytesseract.Output.DICT)
    page_height, page_width = preprocessed.shape[:2]

    words = []
    discarded = 0
    for i in range(len(data["text"])):
        text = data["text"][i]
        if not text.strip() or int(data["conf"][i]) < 0:
            continue
        word = OcrWord(
            text=text,
            left=float(data["left"][i]),
            top=float(data["top"][i]),
            width=float(data["width"][i]),
            height=float(data["height"][i]),
            block_num=data["block_num"][i],
            par_num=data["par_num"][i],
            line_num=data["line_num"][i],
        )
        if not _is_plausible_word(word, page_width, page_height):
            discarded += 1
            logger.debug(
                f"discarding implausible OCR word {word.text[:12]!r}: "
                f"{word.width:.0f}x{word.height:.0f}px on a {page_width}x{page_height}px page "
                "-- this is page furniture (a border, rule or stamp), not a word"
            )
            continue
        words.append(word)

    if discarded:
        logger.warning(
            f"discarded {discarded} OCR box(es) too large to be words -- most likely a printed "
            "page border or rule that Tesseract read as a character"
        )
    return words


def _group_words_into_blocks(words: list[OcrWord]) -> list[OcrBlock]:
    """Groups words into paragraph-level blocks using Tesseract's own
    block/paragraph layout analysis -- the OCR analogue of native PDF
    normalization's per-block dominant-span grouping."""
    groups: dict[tuple[int, int], list[OcrWord]] = {}
    order: list[tuple[int, int]] = []
    for word in words:
        key = (word.block_num, word.par_num)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(word)

    blocks = []
    for key in order:
        group = groups[key]
        lines: dict[int, list[OcrWord]] = {}
        for word in group:
            lines.setdefault(word.line_num, []).append(word)
        line_texts = [" ".join(w.text for w in line_words) for line_words in lines.values()]
        text = "\n".join(line_texts)

        x0 = min(w.left for w in group)
        y0 = min(w.top for w in group)
        x1 = max(w.left + w.width for w in group)
        y1 = max(w.top + w.height for w in group)

        # MEDIAN, not mean. This number becomes the block's font size, and a
        # mean lets one freak box set it for everyone: on a real scanned page,
        # a border misread as a character (2016px tall, among words ~42px
        # tall) pulled the mean to 524px -- a 188pt font for a heading whose
        # real size was 15pt. The median of the same four boxes is 42px.
        # Geometry filtering already removes that box; this makes the font
        # size robust even to an outlier that slips through.
        height = float(median(w.height for w in group))
        blocks.append(OcrBlock(text=text, bbox=(x0, y0, x1, y1), avg_word_height=height))
    return blocks


def _overlap_ratio(inner: tuple[float, float, float, float], outer: tuple[float, float, float, float]) -> float:
    ix0, iy0, ix1, iy1 = inner
    ox0, oy0, ox1, oy1 = outer
    overlap_area = max(0.0, min(ix1, ox1) - max(ix0, ox0)) * max(0.0, min(iy1, oy1) - max(iy0, oy0))
    inner_area = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    return overlap_area / inner_area if inner_area > 0 else 0.0



def _detect_signature(preprocessed: np.ndarray, words: list[OcrWord]) -> OcrSignature | None:
    """An inked region in the bottom third of the page that Tesseract
    could not attach to any recognized word -- e.g. a signature or
    stamp (Section 4 Phase 2)."""
    height, width = preprocessed.shape
    zone_y0 = int(height * _SIGNATURE_ZONE_START)
    if zone_y0 >= height:
        return None

    mask = np.zeros_like(preprocessed, dtype=np.uint8)
    ink = preprocessed < 200
    mask[zone_y0:height, :] = ink[zone_y0:height, :].astype(np.uint8) * 255

    for word in words:
        if word.top + word.height <= zone_y0:
            continue
        x0, y0 = int(max(word.left - 2, 0)), int(max(word.top - 2, 0))
        x1, y1 = int(word.left + word.width + 2), int(word.top + word.height + 2)
        mask[y0:y1, x0:x1] = 0

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    zone_height = height - zone_y0
    max_w = width * _SIGNATURE_MAX_WIDTH_RATIO
    max_h = zone_height * _SIGNATURE_MAX_ZONE_HEIGHT_RATIO

    best = None
    best_ink = 0

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        box_area = w * h
        if box_area < _MIN_SIGNATURE_AREA_PX:
            continue

        # A signature is a mark on the page, not a feature OF the page. Anything
        # spanning most of the sheet is furniture -- a border, a rule, a fold --
        # and cropping it would bake the body text into the "signature" asset.
        if w > max_w or h > max_h:
            continue

        ink = int(np.count_nonzero(mask[y : y + h, x : x + w]))
        if ink < _SIGNATURE_MIN_INK_PX:
            continue  # dust, a speck, a staple hole
        if ink / box_area < _SIGNATURE_MIN_INK_DENSITY:
            continue  # rattles around inside its own box: a sparse artifact

        # Among plausible candidates the signature is the inkiest -- but note
        # this ranking is only safe *because* the sprawling shapes were already
        # excluded above; on raw ink alone a page border would win outright.
        if ink > best_ink:
            best_ink = ink
            best = (x, y, x + w, y + h)

    if best is None:
        return None
    return OcrSignature(bbox=best)


def estimate_line_count(text: str, font_size: float, content_width: float) -> int:
    if not text:
        return 1
    avg_char_width = max(font_size * 0.5, 1.0)
    chars_per_line = max(1, int(content_width / avg_char_width))
    return max(1, ceil(len(text) / chars_per_line))


def ocr_page(pil_image: Image.Image, table_detector: TableDetector) -> OcrPageResult:
    """Runs the full Section 4/5.1 pipeline against a single page-sized
    image: preprocess -> detect script -> two-pass language OCR ->
    table extraction -> signature-region detection.
    """

    preprocessed = preprocess(pil_image)

    script = detect_script(preprocessed)
    shortlist = _SCRIPT_LANGUAGE_SHORTLISTS.get(script, _DEFAULT_LANGUAGE_SHORTLIST)
    rough_text = _rough_ocr_text(preprocessed, shortlist)
    language = detect_precise_language(rough_text, shortlist)

    words = _run_ocr_words(preprocessed, language)
    tables = table_detector.extract_tables(pil_image, language)
    table_bboxes = [t.bbox for t in tables]

    non_table_words = [w for w in words if not any(
        _overlap_ratio((w.left, w.top, w.left + w.width, w.top + w.height), tb) >= 0.5 for tb in table_bboxes
    )]
    blocks = _group_words_into_blocks(non_table_words)
    signature = _detect_signature(preprocessed, words)

    return OcrPageResult(
        blocks=blocks,
        tables=tables,
        signature=signature,
        language=language,
        iso_language=tesseract_lang_to_iso(language),
        script=script,
    )
