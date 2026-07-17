"""Phase 3 -- Document Understanding.

Enriches an already-normalized UDMDocument (Phase 2 output) with:
  - Language: refined via lingua-language-detector over the
    concatenation of all HEADING/PARAGRAPH/LIST block text (table
    cells are excluded -- they're often just numbers/short tokens that
    would pollute detection). This runs regardless of source type: for
    scanned_pdf/image documents it refines Phase 2's necessarily rough
    per-page OCR-language guess using the full extracted document text;
    for native_pdf/docx documents (which have no source_language yet)
    it sets it for the first time.
  - Reading order: native PDF/DOCX extraction order is usually already
    correct, but a multi-column page (common in scans) needs its blocks
    re-ordered so a whole left column is read before the right column
    starts, rather than interleaving both column's lines top-to-bottom
    across the full page width. Detected via horizontal gaps between
    blocks' x-ranges, per page.
  - Critical-block flags: tables, signatures, headers, and footers are
    guaranteed `is_critical=True` regardless of which Phase 2 normalizer
    produced the document.
  - Logical sections: a tree grouping contiguous blocks under the
    nearest preceding HEADING by hierarchy_level (Section 4 Phase 3),
    so Phase 4 can chunk translation units along real document
    structure instead of arbitrary page-sized slices.

This module never re-opens the original source file -- everything it
does operates purely on the UDMDocument Phase 2 already produced.
"""

from lingua import LanguageDetectorBuilder

from app.models.udm import Block, BlockType, Page, Section, UDMDocument, validate_udm

# Block types whose text is real prose, suitable for language detection.
# Table cells are excluded: they're often short numeric/label tokens
# that would skew or dilute detection.
_LANGUAGE_SOURCE_TYPES = {BlockType.HEADING, BlockType.PARAGRAPH, BlockType.LIST}

# Block types that must always be treated as critical (Section 4 Phase 3),
# regardless of whether the Phase 2 normalizer that produced them already
# set the flag.
_ALWAYS_CRITICAL_TYPES = {BlockType.TABLE, BlockType.SIGNATURE, BlockType.HEADER, BlockType.FOOTER}

# A block whose width covers at least this fraction of the page width is
# treated as a full-width/spanning element (e.g. a title above a
# multi-column body) rather than as belonging to one column -- without
# this, a single spanning block would bridge the horizontal gap between
# two real columns and defeat column detection entirely.
_SPANNING_WIDTH_RATIO = 0.65

# Minimum horizontal gap between blocks' x-ranges (as a fraction of page
# width) to consider them separate columns rather than the same column.
_COLUMN_GAP_RATIO = 0.03

_lingua_detector = None


def _get_lingua_detector():
    global _lingua_detector
    if _lingua_detector is None:
        _lingua_detector = LanguageDetectorBuilder.from_all_languages().build()
    return _lingua_detector


def _detect_document_language(document: UDMDocument) -> str | None:
    texts = [
        block.text
        for page in document.pages
        for block in page.blocks
        if block.type in _LANGUAGE_SOURCE_TYPES and block.text
    ]
    combined = "\n".join(texts).strip()
    if not combined:
        return document.source_language

    detected = _get_lingua_detector().detect_language_of(combined)
    if detected is None:
        return document.source_language
    return detected.iso_code_639_1.name.lower()


def _enforce_critical_flags(document: UDMDocument) -> None:
    for page in document.pages:
        for block in page.blocks:
            if block.type in _ALWAYS_CRITICAL_TYPES:
                block.is_critical = True


def _detect_columns(blocks: list[Block], page_width: float) -> list[tuple[float, float]] | None:
    """Returns left-to-right (x0, x1) column bands for `blocks`, or None
    if the page doesn't look multi-column."""
    spanning_width = page_width * _SPANNING_WIDTH_RATIO
    non_spanning = [b for b in blocks if (b.bbox.x1 - b.bbox.x0) < spanning_width]
    if len(non_spanning) < 2:
        return None

    intervals = sorted((b.bbox.x0, b.bbox.x1) for b in non_spanning)
    gap = page_width * _COLUMN_GAP_RATIO
    merged = [list(intervals[0])]
    for x0, x1 in intervals[1:]:
        if x0 <= merged[-1][1] + gap:
            merged[-1][1] = max(merged[-1][1], x1)
        else:
            merged.append([x0, x1])

    if len(merged) < 2:
        return None
    return [(lo, hi) for lo, hi in merged]


def _column_index(block: Block, columns: list[tuple[float, float]]) -> int:
    mid = (block.bbox.x0 + block.bbox.x1) / 2
    return min(range(len(columns)), key=lambda i: abs((columns[i][0] + columns[i][1]) / 2 - mid))


def _reorder_page_for_columns(page: Page) -> None:
    """Re-orders `page.blocks` in place: single-column (or ambiguous)
    pages are left as Phase 2 produced them; multi-column pages are
    split into bands at each spanning (full-width) block, and every
    band in between is read column-by-column, left to right, instead of
    strictly top-to-bottom across the whole page width.

    A Textract-structured page is SKIPPED outright: its LAYOUT graph already
    encodes reading order including multi-column flow (V2 Section 4.4 -- "Do
    NOT re-sort geometrically"), and this band heuristic re-sorting it would
    undo the ordering the Textract call was paid for."""
    if page.ocr_structured:
        return
    columns = _detect_columns(page.blocks, page.width)
    if columns is None:
        return

    spanning_width = page.width * _SPANNING_WIDTH_RATIO
    blocks_by_y = sorted(page.blocks, key=lambda b: b.bbox.y0)

    bands: list[list[Block]] = [[]]
    for block in blocks_by_y:
        if (block.bbox.x1 - block.bbox.x0) >= spanning_width:
            bands.append([block])  # a spanning block is its own single-item band
            bands.append([])
        else:
            bands[-1].append(block)

    ordered: list[Block] = []
    for band in bands:
        if len(band) == 1 and (band[0].bbox.x1 - band[0].bbox.x0) >= spanning_width:
            ordered.extend(band)
        else:
            ordered.extend(sorted(band, key=lambda b: (_column_index(b, columns), b.bbox.y0, b.bbox.x0)))

    page.blocks = ordered


def _renumber_reading_order(document: UDMDocument) -> None:
    counter = 0
    for page in document.pages:
        for block in page.blocks:
            block.reading_order = counter
            counter += 1


def _build_sections(document: UDMDocument) -> list[Section]:
    """Groups blocks, walked in (now-finalized) reading order, into a
    section tree keyed off HEADING blocks and their hierarchy_level. A
    heading closes any open section at the same or a shallower level,
    then opens a new one nested under whatever section remains open."""
    all_blocks = sorted(
        (block for page in document.pages for block in page.blocks),
        key=lambda b: b.reading_order,
    )

    preamble = Section(heading_block_id=None, title=None, hierarchy_level=-1)
    root_sections: list[Section] = [preamble]
    stack: list[tuple[Section, int]] = []
    current = preamble

    for block in all_blocks:
        if block.type == BlockType.HEADING:
            level = block.hierarchy_level
            while stack and stack[-1][1] >= level:
                stack.pop()
            new_section = Section(heading_block_id=block.id, title=block.text, hierarchy_level=level)
            if stack:
                stack[-1][0].subsections.append(new_section)
            else:
                root_sections.append(new_section)
            stack.append((new_section, level))
            current = new_section
        else:
            current.block_ids.append(block.id)

    if not preamble.block_ids and not preamble.subsections:
        root_sections = root_sections[1:]

    return root_sections


def understand(document: UDMDocument) -> UDMDocument:
    """Runs Phase 3 enrichment on an already-normalized UDMDocument and
    returns it (mutated in place)."""
    _enforce_critical_flags(document)

    for page in document.pages:
        _reorder_page_for_columns(page)
    _renumber_reading_order(document)

    document.source_language = _detect_document_language(document)
    document.sections = _build_sections(document)

    validate_udm(document)
    return document
