"""Unit tests for Phase 4 translation planning (app.pipeline.planning).

Builds UDMDocument fixtures directly and runs them through the real
Phase 3 understand() first, so the planner is exercised against exactly
the shape of UDM it will see in the pipeline (section tree populated,
reading order renumbered) without needing a real file on disk.
"""

import uuid

import pytest

from app.models.plan import validate_plan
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
from app.pipeline.planning import (
    estimate_tokens,
    extract_entities,
    infer_document_type,
    plan_translation,
)
from app.pipeline.understanding import understand

PAGE_WIDTH = 612.0
PAGE_HEIGHT = 792.0


def _bbox(x0, y0, x1, y1, page_index=0) -> BoundingBox:
    return BoundingBox(page_index=page_index, x0=x0, y0=y0, x1=x1, y1=y1)


def _typography() -> Typography:
    return Typography(
        font_family="Helvetica",
        font_size=11.0,
        is_bold=False,
        is_italic=False,
        color_hex="#000000",
        script="latin",
    )


def _block(type_, bbox, text=None, reading_order=0, hierarchy_level=0, table=None) -> Block:
    return Block(
        id=str(uuid.uuid4()),
        type=type_,
        bbox=bbox,
        typography=_typography() if text is not None else None,
        reading_order=reading_order,
        hierarchy_level=hierarchy_level,
        text=text,
        table=table,
    )


def _doc(blocks, source_language="en") -> UDMDocument:
    return UDMDocument(
        doc_id="doc-1",
        source_type="native_pdf",
        source_language=source_language,
        pages=[Page(index=0, width=PAGE_WIDTH, height=PAGE_HEIGHT, blocks=blocks)],
        asset_dir="/tmp/assets",
    )


def _rows(y0: float) -> list[Block]:
    """A small stack of body blocks starting at y0."""
    return [
        _block(BlockType.PARAGRAPH, _bbox(72, y0 + i * 20, 540, y0 + i * 20 + 14), text=f"Body line {i}.", reading_order=i)
        for i in range(3)
    ]


# --- Token estimation -------------------------------------------------


def test_estimate_tokens_is_script_aware():
    latin = "the quick brown fox jumps over the lazy dog again"  # 49 chars
    cjk = "这是一个很长的中文句子用来测试分词估算"  # 19 chars

    # Same-ish character counts must NOT produce same-ish token counts:
    # dense scripts cost far more tokens per character.
    assert estimate_tokens(latin) == pytest.approx(len(latin) / 4, abs=1)
    assert estimate_tokens(cjk) == len(cjk)
    assert estimate_tokens("") == 0
    assert estimate_tokens(None) == 0


# --- Entity extraction ------------------------------------------------


def test_extracts_urls_emails_and_dates():
    entities = extract_entities(
        "Verify at https://registry.example.edu/v/123. Or email records@example.edu. "
        "Issued on 14 March 2021, valid until 2026-03-14."
    )
    by_type = {(e.type, e.original_value) for e in entities}

    # The trailing sentence period is not part of the URL.
    assert ("URL", "https://registry.example.edu/v/123") in by_type
    assert ("EMAIL", "records@example.edu") in by_type
    assert ("DATE", "14 March 2021") in by_type
    assert ("DATE", "2026-03-14") in by_type
    # A date's digits must not be double-claimed as a bare NUMBER.
    assert not any(e.type == "NUMBER" and "2021" in e.original_value for e in entities)


def test_extracts_grades_and_marks_them_verbatim():
    entities = extract_entities("Final score: 87.5% with a GPA of 3.9 out of 4.0 in 6 subjects.")
    grades = {e.original_value for e in entities if e.type == "GRADE"}

    assert "87.5%" in grades
    assert any("3.9" in g for g in grades)
    assert all(e.preserve_verbatim for e in entities if e.type == "GRADE")


def test_name_candidates_are_flagged_but_not_preserved_verbatim():
    """A regex cannot reliably identify a personal name in an unknown
    language, so names are candidates for the LLM to confirm -- they must
    stay visible to it, not be swapped out for a placeholder."""
    entities = extract_entities("Awarded to Maria Elena Rodriguez for outstanding work.")

    names = [e for e in entities if e.type == "NAME"]
    assert [e.original_value for e in names] == ["Maria Elena Rodriguez"]
    assert names[0].preserve_verbatim is False


def test_stacked_name_labels_are_stripped_from_the_captured_name():
    """"Issued to Student Ana Lima" anchors on the first label, which
    leaves the second one ("Student") at the head of the captured value."""
    entities = extract_entities("Issued to Student Ana Lima on request.")

    assert [e.original_value for e in entities if e.type == "NAME"] == ["Ana Lima"]


def test_only_numbers_worth_protecting_are_hidden_from_the_model():
    """Regression, from a real Hindi form.

    A bare list number is not a value anyone will check. Protecting it costs a
    placeholder and buys nothing: a 26x7 form table ended up carrying 23
    tokens, thirteen of them single digits from list numbering, and the model
    -- handed a table riddled with opaque tokens -- eventually put one in the
    wrong cell and the whole job failed.

    An ID, a year, an amount: protect. The "1." numbering a list: don't.
    """
    entities = extract_entities("1. Section one. File 512345 issued in 2019 for 1,250.50 euros.")
    by_value = {e.original_value: e for e in entities if e.type == "NUMBER"}

    assert by_value["512345"].preserve_verbatim is True  # an ID
    assert by_value["2019"].preserve_verbatim is True  # a year
    assert by_value["1,250.50"].preserve_verbatim is True  # an amount
    assert by_value["1"].preserve_verbatim is False  # a list marker


def test_entities_are_deduplicated_within_a_block():
    entities = extract_entities("Due 2021-01-01. Reminder: 2021-01-01. Final: 2021-01-01.")
    assert [e.original_value for e in entities if e.type == "DATE"] == ["2021-01-01"]


# --- Entity attachment ------------------------------------------------


def test_entities_are_attached_to_their_owning_blocks():
    heading = _block(BlockType.HEADING, _bbox(72, 60, 540, 90), text="Certificate of Completion", hierarchy_level=1)
    body = _block(BlockType.PARAGRAPH, _bbox(72, 100, 540, 130), text="Issued on 2024-06-01 to Student Ana Lima.")
    image = _block(BlockType.IMAGE, _bbox(72, 200, 200, 260))
    document = understand(_doc([heading, body, image]))

    plan_translation(document)

    body_entities = {(e.type, e.original_value) for e in body.entities}
    assert ("DATE", "2024-06-01") in body_entities
    assert ("NAME", "Ana Lima") in body_entities
    assert heading.entities == []
    assert image.entities == []  # image blocks are never sent to the LLM


def test_table_cell_entities_are_attached_to_the_table_block():
    cells = [
        TableCell(row=0, col=0, row_span=1, col_span=1, text="Physics", bbox=_bbox(72, 200, 300, 220)),
        TableCell(row=0, col=1, row_span=1, col_span=1, text="92%", bbox=_bbox(300, 200, 540, 220)),
    ]
    table_block = _block(
        BlockType.TABLE,
        _bbox(72, 200, 540, 220),
        table=Table(bbox=_bbox(72, 200, 540, 220), cells=cells),
    )
    body = _block(BlockType.PARAGRAPH, _bbox(72, 100, 540, 130), text="Results follow.")
    document = understand(_doc([body, table_block]))

    plan_translation(document)

    assert ("GRADE", "92%") in {(e.type, e.original_value) for e in table_block.entities}


# --- Document type / formality ---------------------------------------


def test_certificate_is_inferred_as_formal():
    heading = _block(BlockType.HEADING, _bbox(72, 60, 540, 90), text="Certificate of Completion", hierarchy_level=1)
    body = _block(BlockType.PARAGRAPH, _bbox(72, 100, 540, 130), text="This certifies the bearer completed the course.")
    document = understand(_doc([heading, body]))

    plan = plan_translation(document)

    assert plan.document_type == "certificate"
    assert plan.formality == "formal"


def test_unrecognized_document_falls_back_to_generic_neutral():
    blocks = _rows(100)
    document = understand(_doc(blocks))

    plan = plan_translation(document)

    assert plan.document_type == "generic"
    assert plan.formality == "neutral"


@pytest.mark.parametrize(
    ("title", "body", "expected"),
    [
        ("Certificado de Estudios", "La universidad certifica que...", "certificate"),
        ("Certificat de Réussite", "L'université atteste que...", "certificate"),
        ("Abschlusszeugnis", "Die Universität verleiht hiermit...", "certificate"),
        ("Relevé de Notes", "Bulletin du semestre...", "transcript"),
        ("Expediente Académico", "Calificaciones del semestre...", "transcript"),
    ],
)
def test_document_type_is_inferred_from_non_english_source_text(title, body, expected):
    """The documents DocFlow exists to translate are not in English, so an
    English-only keyword list would classify essentially every real input
    as "generic" and never derive the formal register Phase 5 needs."""
    heading = _block(BlockType.HEADING, _bbox(72, 60, 540, 90), text=title, hierarchy_level=1)
    paragraph = _block(BlockType.PARAGRAPH, _bbox(72, 100, 540, 130), text=body)
    document = understand(_doc([heading, paragraph]))

    plan = plan_translation(document)

    assert plan.document_type == expected
    assert plan.formality == "formal"


def test_keywords_match_on_word_boundaries_not_substrings():
    """"carta" (letter) must not fire inside "descarta"."""
    heading = _block(BlockType.HEADING, _bbox(72, 60, 540, 90), text="Aviso", hierarchy_level=1)
    body = _block(BlockType.PARAGRAPH, _bbox(72, 100, 540, 130), text="El sistema descarta los datos.")
    document = understand(_doc([heading, body]))

    assert infer_document_type(document) == "generic"


def test_headings_outweigh_body_when_inferring_type():
    """A transcript that happens to mention the word "certificate" in its
    body is still a transcript -- the heading is the stronger signal."""
    heading = _block(BlockType.HEADING, _bbox(72, 60, 540, 90), text="Academic Transcript", hierarchy_level=1)
    body = _block(
        BlockType.PARAGRAPH,
        _bbox(72, 100, 540, 130),
        text="A certificate will be issued separately upon request.",
    )
    document = understand(_doc([heading, body]))

    assert infer_document_type(document) == "transcript"


# --- Chunking ---------------------------------------------------------


def test_plan_covers_every_translatable_block_exactly_once_in_reading_order():
    heading = _block(BlockType.HEADING, _bbox(72, 60, 540, 90), text="Reference Letter", hierarchy_level=1)
    body = _rows(100)
    signature = _block(BlockType.SIGNATURE, _bbox(72, 700, 200, 760))
    document = understand(_doc([heading, *body, signature]))

    plan = plan_translation(document)

    planned = [block_id for unit in plan.units for block_id in unit.block_ids]
    expected = [heading.id] + [b.id for b in body]
    assert planned == expected  # exact order, no duplicates, signature excluded
    validate_plan(plan, document)


def test_small_document_fits_in_a_single_unit():
    document = understand(_doc(_rows(100)))

    plan = plan_translation(document)

    assert len(plan.units) == 1
    assert plan.units[0].estimated_tokens <= plan.token_budget


def test_long_document_is_split_into_multiple_units_all_under_budget():
    blocks = [
        _block(
            BlockType.PARAGRAPH,
            _bbox(72, 60 + i * 10, 540, 68 + i * 10),
            text="Sentence with a reasonable amount of prose in it. " * 6,
            reading_order=i,
        )
        for i in range(30)
    ]
    document = understand(_doc(blocks))

    plan = plan_translation(document, token_budget=300)

    assert len(plan.units) > 1
    assert all(unit.estimated_tokens <= 300 for unit in plan.units)
    assert sum(len(unit.block_ids) for unit in plan.units) == 30
    validate_plan(plan, document)


def test_units_are_cut_along_the_section_tree_not_page_slices():
    """A section that fits in the budget is never split, and its heading
    travels with its body -- that's the whole point of chunking along
    Phase 3's tree instead of at arbitrary boundaries."""
    h1 = _block(BlockType.HEADING, _bbox(72, 60, 540, 80), text="Position Details", hierarchy_level=1)
    p1 = _block(BlockType.PARAGRAPH, _bbox(72, 90, 540, 110), text="Long body text for section one. " * 12)
    h2 = _block(BlockType.HEADING, _bbox(72, 130, 540, 150), text="Compensation", hierarchy_level=1)
    p2 = _block(BlockType.PARAGRAPH, _bbox(72, 160, 540, 180), text="Long body text for section two. " * 12)
    document = understand(_doc([h1, p1, h2, p2]))

    plan = plan_translation(document, token_budget=140)

    assert [unit.block_ids for unit in plan.units] == [[h1.id, p1.id], [h2.id, p2.id]]
    assert [unit.section_title for unit in plan.units] == ["Position Details", "Compensation"]


def test_block_larger_than_the_budget_gets_its_own_over_budget_unit():
    """A block is the smallest addressable unit of translation (output is
    keyed by block id), so an oversized one cannot be split -- it must
    still be emitted, alone, rather than silently dropped."""
    small = _block(BlockType.PARAGRAPH, _bbox(72, 60, 540, 80), text="Short intro.")
    huge = _block(BlockType.PARAGRAPH, _bbox(72, 90, 540, 700), text="word " * 2000)
    tail = _block(BlockType.PARAGRAPH, _bbox(72, 710, 540, 730), text="Short outro.")
    document = understand(_doc([small, huge, tail]))

    plan = plan_translation(document, token_budget=200)

    assert [unit.block_ids for unit in plan.units] == [[small.id], [huge.id], [tail.id]]
    assert plan.units[1].estimated_tokens > 200
    validate_plan(plan, document)  # an unsplittable single-block unit is allowed over budget


def test_document_without_headings_still_produces_units():
    """A bare scan has no headings, so Phase 3 emits no sections -- the
    planner must fall back to page order rather than emit nothing."""
    document = understand(_doc(_rows(100)))
    document.sections = []

    plan = plan_translation(document)

    assert sum(len(unit.block_ids) for unit in plan.units) == 3


def test_empty_document_produces_no_units():
    document = understand(_doc([_block(BlockType.IMAGE, _bbox(72, 100, 300, 300))]))

    plan = plan_translation(document)

    assert plan.units == []
    validate_plan(plan, document)


def test_plan_carries_the_source_language_through():
    document = understand(_doc(_rows(100)))

    plan = plan_translation(document)

    assert plan.source_language == document.source_language
    assert plan.target_language == "en"
    assert plan.doc_id == "doc-1"
