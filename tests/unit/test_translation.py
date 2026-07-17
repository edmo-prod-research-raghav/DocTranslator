"""Unit tests for Phase 5 context-aware translation (app.pipeline.translation).

Everything provider-specific lives behind TranslationBackend, so these tests
inject a fake backend and exercise the real machinery -- entity masking,
structural validation, stricter-prompt retry, glossary carry-over,
checkpointing and resume -- with no network and no API key.

The fake backends here deliberately misbehave (drop a block id, mangle a
placeholder, shuffle a table grid) because the whole point of Phase 5's
structured output is that those failures are *detectable*. A test suite
that only ever feeds it well-formed answers would prove nothing.
"""

import json
import uuid

import pytest

from app.models.plan import TranslationPlan, TranslationUnit
from app.models.translation import (
    GlossaryEntry,
    TranslatedBlock,
    TranslatedTable,
    TranslatedTableCell,
    TranslationResult,
)
from app.models.udm import (
    Block,
    BlockType,
    BoundingBox,
    Entity,
    Page,
    Table,
    TableCell,
    UDMDocument,
)
from app.pipeline.translation import (
    TranslationStructureError,
    translate_document,
)
from app.services.llm import TranslationBackend


# --- fixtures ---------------------------------------------------------


def _bbox(x0=72.0, y0=100.0, x1=540.0, y1=130.0) -> BoundingBox:
    return BoundingBox(page_index=0, x0=x0, y0=y0, x1=x1, y1=y1)


def _block(type_, text=None, entities=None, table=None, reading_order=0) -> Block:
    return Block(
        id=str(uuid.uuid4()),
        type=type_,
        bbox=_bbox(),
        reading_order=reading_order,
        hierarchy_level=0,
        text=text,
        table=table,
        entities=entities or [],
    )


def _table_block(cells: list[tuple[int, int, str]], entities=None) -> Block:
    table = Table(
        bbox=_bbox(),
        cells=[
            TableCell(row=r, col=c, row_span=1, col_span=1, text=t, bbox=_bbox(200, 200, 300, 220))
            for r, c, t in cells
        ],
    )
    return _block(BlockType.TABLE, table=table, entities=entities)


def _doc(blocks: list[Block]) -> UDMDocument:
    for i, block in enumerate(blocks):
        block.reading_order = i
    return UDMDocument(
        doc_id="doc-1",
        source_type="native_pdf",
        source_language="es",
        pages=[Page(index=0, width=612.0, height=792.0, blocks=blocks)],
        asset_dir="/tmp/assets",
    )


def _plan(units: list[TranslationUnit]) -> TranslationPlan:
    return TranslationPlan(
        doc_id="doc-1",
        source_language="es",
        document_type="certificate",
        formality="formal",
        token_budget=1200,
        units=units,
    )


def _unit(blocks: list[Block], unit_id="u000", section_title=None) -> TranslationUnit:
    return TranslationUnit(
        unit_id=unit_id,
        section_title=section_title,
        block_ids=[b.id for b in blocks],
        estimated_tokens=100,
    )


class RecordingBackend(TranslationBackend):
    """Echoes the prompt back as the "translation", so a test can assert
    on exactly what the model was (and was not) shown."""

    def __init__(self, respond):
        self.respond = respond
        self.calls: list[list[dict]] = []

    def complete(self, messages, response_model):
        self.calls.append(messages)
        return self.respond(messages, len(self.calls))

    @property
    def last_user_content(self) -> str:
        return self.calls[-1][1]["content"]

    @property
    def last_system_prompt(self) -> str:
        return self.calls[-1][0]["content"]


def _echo(prefix="EN: "):
    """A well-behaved model: returns every block id it was given, with the
    text prefixed (and any placeholder tokens carried through intact)."""

    def respond(messages, call_index):
        payload = json.loads(messages[1]["content"])
        return TranslationResult(
            blocks=[
                TranslatedBlock(block_id=b["id"], translated_text=prefix + b["source"])
                for b in payload["text_blocks"]
            ],
            tables=[
                TranslatedTable(
                    block_id=t["id"],
                    cells=[
                        TranslatedTableCell(row=c["row"], col=c["col"], translated_text=prefix + c["source"])
                        for c in t["cells"]
                    ],
                )
                for t in payload["table_blocks"]
            ],
        )

    return respond


# --- entity masking ---------------------------------------------------


def test_verbatim_entities_are_hidden_from_the_model_and_restored_after():
    """The LLM must never see a date or a URL -- it cannot corrupt what it
    cannot read. It sees placeholders; the real values are spliced back in
    afterwards."""
    block = _block(
        BlockType.PARAGRAPH,
        text="Emitido el 2024-06-01. Verificar en https://x.example/9 o al 92%.",
        entities=[
            Entity(type="DATE", original_value="2024-06-01"),
            Entity(type="URL", original_value="https://x.example/9"),
            Entity(type="GRADE", original_value="92%"),
        ],
    )
    document = _doc([block])
    backend = RecordingBackend(_echo())

    translate_document(document, _plan([_unit([block])]), backend=backend)

    sent = backend.last_user_content
    assert "2024-06-01" not in sent
    assert "https://x.example/9" not in sent
    assert "92%" not in sent
    assert "__ENTITY_0__" in sent

    # ...and every real value is back in the final translation.
    assert "2024-06-01" in block.translated_text
    assert "https://x.example/9" in block.translated_text
    assert "92%" in block.translated_text
    assert "__ENTITY_" not in block.translated_text


def test_name_entities_are_left_visible_to_the_model():
    """Phase 4 flags names as candidates (preserve_verbatim=False) -- they
    must stay in the prompt for the model to confirm/transliterate."""
    block = _block(
        BlockType.PARAGRAPH,
        text="Otorgado a Maria Elena Rodriguez.",
        entities=[Entity(type="NAME", original_value="Maria Elena Rodriguez", preserve_verbatim=False)],
    )
    backend = RecordingBackend(_echo())

    translate_document(_doc([block]), _plan([_unit([block])]), backend=backend)

    assert "Maria Elena Rodriguez" in backend.last_user_content


def test_overlapping_entity_values_mask_longest_first():
    """A bare NUMBER ("4.0") sits inside a GRADE ("3.9/4.0"). Masking the
    short one first would shred the long one; longest-first keeps both
    values intact through the round trip."""
    block = _block(
        BlockType.PARAGRAPH,
        text="Promedio 3.9/4.0 final.",
        entities=[
            Entity(type="NUMBER", original_value="4.0"),
            Entity(type="GRADE", original_value="3.9/4.0"),
        ],
    )
    backend = RecordingBackend(_echo())

    translate_document(_doc([block]), _plan([_unit([block])]), backend=backend)

    assert "3.9/4.0" not in backend.last_user_content
    assert block.translated_text == "EN: Promedio 3.9/4.0 final."


def test_repeated_entity_value_gets_one_placeholder_per_occurrence():
    block = _block(
        BlockType.PARAGRAPH,
        text="Vence 2024-06-01; renovar antes del 2024-06-01.",
        entities=[Entity(type="DATE", original_value="2024-06-01")],
    )
    backend = RecordingBackend(_echo())

    translate_document(_doc([block]), _plan([_unit([block])]), backend=backend)

    assert "__ENTITY_0__" in backend.last_user_content
    assert "__ENTITY_1__" in backend.last_user_content
    assert block.translated_text.count("2024-06-01") == 2


def test_placeholder_digits_are_not_themselves_masked():
    """A NUMBER entity of "1" must not go on to mask the "1" inside an
    already-emitted __ENTITY_1__ token."""
    block = _block(
        BlockType.PARAGRAPH,
        text="Nivel 1 de 1.",
        entities=[Entity(type="NUMBER", original_value="1")],
    )
    backend = RecordingBackend(_echo())

    translate_document(_doc([block]), _plan([_unit([block])]), backend=backend)

    assert block.translated_text == "EN: Nivel 1 de 1."


# --- structural validation & retry ------------------------------------


def test_dropped_block_id_is_rejected_and_retried_with_a_stricter_prompt():
    a = _block(BlockType.HEADING, text="Titulo")
    b = _block(BlockType.PARAGRAPH, text="Cuerpo del documento.")
    document = _doc([a, b])

    def respond(messages, call_index):
        if call_index == 1:  # first answer silently drops block b
            return TranslationResult(blocks=[TranslatedBlock(block_id=a.id, translated_text="Title")])
        return _echo()(messages, call_index)

    backend = RecordingBackend(respond)

    translate_document(document, _plan([_unit([a, b])]), backend=backend)

    assert len(backend.calls) == 2
    assert "your previous attempt" in backend.last_system_prompt
    assert "missing" in backend.last_system_prompt
    assert a.translated_text and b.translated_text  # the retry succeeded


def test_invented_block_id_is_rejected():
    a = _block(BlockType.PARAGRAPH, text="Cuerpo.")

    def respond(messages, call_index):
        return TranslationResult(
            blocks=[
                TranslatedBlock(block_id=a.id, translated_text="Body."),
                TranslatedBlock(block_id="hallucinated-id", translated_text="Extra."),
            ]
        )

    backend = RecordingBackend(respond)

    with pytest.raises(TranslationStructureError, match="unexpected"):
        translate_document(_doc([a]), _plan([_unit([a])]), backend=backend)


def test_mangled_placeholder_is_rejected():
    """The model "helpfully" reformats a protected date. That must be caught,
    not silently written into the document -- through the masked attempts AND
    through the unmasked fallback, which re-checks the value by inspection."""
    block = _block(
        BlockType.PARAGRAPH,
        text="Emitido el 2024-06-01.",
        entities=[Entity(type="DATE", original_value="2024-06-01")],
    )

    def respond(messages, call_index):
        return TranslationResult(
            blocks=[TranslatedBlock(block_id=block.id, translated_text="Issued on June 1, 2024.")]
        )

    backend = RecordingBackend(respond)

    with pytest.raises(TranslationStructureError, match="lost protected value"):
        translate_document(_doc([block]), _plan([_unit([block])]), backend=backend)

    assert block.translated_text is None  # nothing was committed


def test_an_empty_translation_of_non_empty_text_is_rejected():
    """Regression, from a real Hindi form.

    The model returned "" for a cell reading 'कारण'. An empty translation is
    not a translation, and it does not fail safely: the renderer falls back to
    the SOURCE text, so Devanagari landed on a page whose fonts cannot draw it
    and the reader got a tofu box. Retried with the stricter prompt, which
    tells the model to return the text unchanged rather than nothing.
    """
    block = _block(BlockType.PARAGRAPH, text="कारण")
    document = _doc([block])

    def respond(messages, call_index):
        if call_index == 1:
            return TranslationResult(blocks=[TranslatedBlock(block_id=block.id, translated_text="")])
        return _echo()(messages, call_index)

    backend = RecordingBackend(respond)

    translate_document(document, _plan([_unit([block])]), backend=backend)

    assert len(backend.calls) == 2
    assert "empty translation" in backend.last_system_prompt
    assert block.translated_text == "EN: कारण"  # the retry succeeded


def test_an_empty_table_cell_translation_is_rejected():
    table = _table_block([(0, 0, "कारण"), (0, 1, "Reason")])

    def respond(messages, call_index):
        return TranslationResult(
            blocks=[],
            tables=[
                TranslatedTable(
                    block_id=table.id,
                    cells=[
                        TranslatedTableCell(row=0, col=0, translated_text=""),  # dropped
                        TranslatedTableCell(row=0, col=1, translated_text="Reason"),
                    ],
                )
            ],
        )

    backend = RecordingBackend(respond)

    with pytest.raises(TranslationStructureError, match="empty translation"):
        translate_document(_doc([table]), _plan([_unit([table])]), backend=backend)

    assert all(cell.translated_text is None for cell in table.table.cells)  # nothing committed


def test_an_empty_source_cell_may_translate_to_empty():
    """A blank cell in a form is blank. Only NON-empty text must come back."""
    table = _table_block([(0, 0, ""), (0, 1, "Reason")])
    backend = RecordingBackend(_echo())

    translate_document(_doc([table]), _plan([_unit([table])]), backend=backend)

    assert len(backend.calls) == 1  # no retry needed


def test_rejected_unit_leaves_the_document_untouched():
    """A unit is committed all-or-nothing: one bad block must not leave
    its siblings half-translated."""
    a = _block(BlockType.PARAGRAPH, text="Uno.")
    b = _block(
        BlockType.PARAGRAPH,
        text="Expediente 512345.",
        entities=[Entity(type="NUMBER", original_value="512345")],
    )

    def respond(messages, call_index):
        return TranslationResult(
            blocks=[
                TranslatedBlock(block_id=a.id, translated_text="One."),
                TranslatedBlock(block_id=b.id, translated_text="File number omitted."),  # value dropped
            ]
        )

    backend = RecordingBackend(respond)

    with pytest.raises(TranslationStructureError):
        translate_document(_doc([a, b]), _plan([_unit([a, b])]), backend=backend)

    assert a.translated_text is None
    assert b.translated_text is None


def test_structure_failure_gives_up_after_the_attempt_cap():
    a = _block(BlockType.PARAGRAPH, text="Cuerpo.")  # no entities -> nothing to unmask

    def respond(messages, call_index):
        return TranslationResult(blocks=[])  # always drops everything

    backend = RecordingBackend(respond)

    with pytest.raises(TranslationStructureError):
        translate_document(_doc([a]), _plan([_unit([a])]), backend=backend)

    assert len(backend.calls) == 3  # _STRUCTURE_ATTEMPTS, then give up


# --- the unmasked fallback --------------------------------------------


def test_persistent_placeholder_trouble_falls_back_to_an_unmasked_pass():
    """Regression, from a real Hindi form.

    A dense form table carried dozens of placeholders; the model kept putting
    one in the wrong cell, and the user lost the entire document over it. A
    translation whose values are verified present beats no translation, so the
    last resort shows the model the real values -- and then checks they
    survived.
    """
    block = _block(
        BlockType.PARAGRAPH,
        text="Emitido el 2024-06-01.",
        entities=[Entity(type="DATE", original_value="2024-06-01")],
    )

    def respond(messages, call_index):
        payload = json.loads(messages[1]["content"])
        text = payload["text_blocks"][0]["source"]
        if "__ENTITY_" in text:
            # Every masked attempt invents a placeholder that was never issued.
            return TranslationResult(
                blocks=[TranslatedBlock(block_id=block.id, translated_text="Issued on __ENTITY_9__.")]
            )
        # The unmasked attempt reproduces the real value faithfully.
        return TranslationResult(
            blocks=[TranslatedBlock(block_id=block.id, translated_text="Issued on 2024-06-01.")]
        )

    backend = RecordingBackend(respond)

    translate_document(_doc([block]), _plan([_unit([block])]), backend=backend)

    assert len(backend.calls) == 4  # 3 masked attempts, then the unmasked one
    assert block.translated_text == "Issued on 2024-06-01."
    assert "2024-06-01" in backend.last_user_content  # the real value was shown


def test_the_unmasked_fallback_still_fails_if_a_protected_value_is_lost():
    """The fallback re-establishes the guarantee by inspection -- it never
    abandons it. A date the model quietly reformatted is still a failure."""
    block = _block(
        BlockType.PARAGRAPH,
        text="Emitido el 2024-06-01.",
        entities=[Entity(type="DATE", original_value="2024-06-01")],
    )

    def respond(messages, call_index):
        payload = json.loads(messages[1]["content"])
        if "__ENTITY_" in payload["text_blocks"][0]["source"]:
            return TranslationResult(
                blocks=[TranslatedBlock(block_id=block.id, translated_text="Issued on __ENTITY_9__.")]
            )
        return TranslationResult(  # "helpfully" localizes the date
            blocks=[TranslatedBlock(block_id=block.id, translated_text="Issued on June 1, 2024.")]
        )

    backend = RecordingBackend(respond)

    with pytest.raises(TranslationStructureError, match="lost protected value"):
        translate_document(_doc([block]), _plan([_unit([block])]), backend=backend)

    assert block.translated_text is None


def test_a_unit_that_keeps_failing_is_split_rather_than_losing_the_document():
    """Regression, from a real Hindi form.

    A dense page -- heading, paragraphs and a 63-cell table in one call -- made
    the model garble its function call on both models, every retry, and the
    user lost the whole document. The same content in smaller calls goes
    through. A unit that has exhausted its retries is not a dead document; it
    is a unit that is too big.
    """
    blocks = [_block(BlockType.PARAGRAPH, text=f"Parrafo {i}.") for i in range(4)]

    def respond(messages, call_index):
        payload = json.loads(messages[1]["content"])
        if len(payload["text_blocks"]) > 2:
            raise RuntimeError("tool_use_failed: the model garbled its function call")
        return _echo()(messages, call_index)

    backend = RecordingBackend(respond)

    translate_document(_doc(blocks), _plan([_unit(blocks)]), backend=backend)

    assert all(b.translated_text for b in blocks)  # every block still got translated


def test_splitting_gives_up_on_a_single_block_that_cannot_be_translated():
    """The split terminates: one block cannot be halved, so the error stands
    rather than looping forever."""
    block = _block(BlockType.PARAGRAPH, text="Parrafo.")

    def respond(messages, call_index):
        raise RuntimeError("tool_use_failed")

    backend = RecordingBackend(respond)

    with pytest.raises(RuntimeError, match="tool_use_failed"):
        translate_document(_doc([block]), _plan([_unit([block])]), backend=backend)


def test_a_split_that_partially_fails_rolls_the_whole_unit_back():
    """A unit stays all-or-nothing: half a translated page is not a result."""
    good = _block(BlockType.PARAGRAPH, text="Bueno.")
    bad = _block(BlockType.PARAGRAPH, text="Malo.")

    def respond(messages, call_index):
        payload = json.loads(messages[1]["content"])
        ids = [b["id"] for b in payload["text_blocks"]]
        if bad.id in ids:
            raise RuntimeError("tool_use_failed")
        return _echo()(messages, call_index)

    backend = RecordingBackend(respond)

    with pytest.raises(RuntimeError):
        translate_document(_doc([good, bad]), _plan([_unit([good, bad])]), backend=backend)

    assert good.translated_text is None  # rolled back, not left half-done
    assert bad.translated_text is None


# --- tables -----------------------------------------------------------


def test_table_is_sent_as_a_grid_and_translated_cell_by_cell():
    table = _table_block([(0, 0, "Materia"), (0, 1, "Nota"), (1, 0, "Fisica"), (1, 1, "92%")],
                         entities=[Entity(type="GRADE", original_value="92%")])
    backend = RecordingBackend(_echo())

    translate_document(_doc([table]), _plan([_unit([table])]), backend=backend)

    cells = {(c.row, c.col): c.translated_text for c in table.table.cells}
    assert cells[(0, 0)] == "EN: Materia"
    assert cells[(1, 0)] == "EN: Fisica"
    assert cells[(1, 1)] == "EN: 92%"  # protected grade restored into its own cell
    assert table.translated_text is None  # the grid is never flattened onto the block


def test_shuffled_table_grid_is_rejected():
    """Column misalignment is the classic table-translation failure. The
    row/col round trip is what makes it detectable."""
    table = _table_block([(0, 0, "Materia"), (0, 1, "Nota")])

    def respond(messages, call_index):
        return TranslationResult(
            blocks=[],
            tables=[
                TranslatedTable(
                    block_id=table.id,
                    cells=[
                        TranslatedTableCell(row=0, col=0, translated_text="Subject"),
                        TranslatedTableCell(row=9, col=9, translated_text="Grade"),  # invented coords
                    ],
                )
            ],
        )

    backend = RecordingBackend(respond)

    with pytest.raises(TranslationStructureError, match="grid mismatch"):
        translate_document(_doc([table]), _plan([_unit([table])]), backend=backend)


# --- glossary ---------------------------------------------------------


def test_glossary_from_earlier_units_is_injected_into_later_prompts():
    """Section 1's rendering of a term must reach section 4's prompt --
    that is the entire mechanism for cross-unit consistency."""
    a = _block(BlockType.PARAGRAPH, text="Universidad Nacional otorga este titulo.")
    b = _block(BlockType.PARAGRAPH, text="La Universidad Nacional confirma lo anterior.")
    document = _doc([a, b])

    def respond(messages, call_index):
        result = _echo()(messages, call_index)
        if call_index == 1:
            result.glossary = [
                GlossaryEntry(source_term="Universidad Nacional", target_term="National University")
            ]
        return result

    backend = RecordingBackend(respond)
    plan = _plan([_unit([a], unit_id="u000"), _unit([b], unit_id="u001")])

    translate_document(document, plan, backend=backend)

    first_prompt = backend.calls[0][0]["content"]
    second_prompt = backend.calls[1][0]["content"]
    assert "Universidad Nacional" not in first_prompt  # nothing learned yet
    assert "Universidad Nacional -> National University" in second_prompt


def test_glossary_keeps_the_first_rendering_of_a_term():
    """If unit 3 proposes a different English rendering for a term unit 1
    already settled, the original wins -- otherwise the "glossary" would
    drift and the document would end up inconsistent anyway."""
    a = _block(BlockType.PARAGRAPH, text="Licenciatura en Fisica.")
    b = _block(BlockType.PARAGRAPH, text="La Licenciatura fue otorgada.")
    c = _block(BlockType.PARAGRAPH, text="Licenciatura confirmada.")
    document = _doc([a, b, c])

    def respond(messages, call_index):
        result = _echo()(messages, call_index)
        renderings = {1: "Bachelor's Degree", 2: "Undergraduate Diploma", 3: "Licentiate"}
        result.glossary = [
            GlossaryEntry(source_term="Licenciatura", target_term=renderings[call_index])
        ]
        return result

    backend = RecordingBackend(respond)
    plan = _plan([_unit([a], "u000"), _unit([b], "u001"), _unit([c], "u002")])

    translate_document(document, plan, backend=backend)

    # Units 2 and 3 were both told to use unit 1's choice, not their own.
    for prompt in (backend.calls[1][0]["content"], backend.calls[2][0]["content"]):
        assert "Licenciatura -> Bachelor's Degree" in prompt
        assert "Undergraduate Diploma" not in prompt


def test_system_prompt_carries_document_type_and_formality():
    block = _block(BlockType.PARAGRAPH, text="Texto.")
    backend = RecordingBackend(_echo())

    translate_document(_doc([block]), _plan([_unit([block])]), backend=backend)

    prompt = backend.last_system_prompt
    assert "certificate" in prompt
    assert "formal" in prompt
    assert "English" in prompt


# --- checkpointing & resume -------------------------------------------


def test_checkpoint_runs_after_every_unit():
    a = _block(BlockType.PARAGRAPH, text="Uno.")
    b = _block(BlockType.PARAGRAPH, text="Dos.")
    document = _doc([a, b])
    plan = _plan([_unit([a], unit_id="u000"), _unit([b], unit_id="u001")])

    translated_counts: list[int] = []

    def checkpoint(doc):
        translated_counts.append(
            sum(1 for p in doc.pages for blk in p.blocks if blk.translated_text is not None)
        )

    translate_document(document, plan, backend=RecordingBackend(_echo()), checkpoint=checkpoint)

    # Checkpointed after unit 1 (1 block done) and after unit 2 (2 done) --
    # a crash between them would lose one unit's work, not the document's.
    assert translated_counts == [1, 2]


def test_already_translated_units_are_skipped_on_resume():
    """A job that died on unit 2 must not re-send (and re-pay for) unit 1."""
    a = _block(BlockType.PARAGRAPH, text="Uno.")
    b = _block(BlockType.PARAGRAPH, text="Dos.")
    a.translated_text = "One."  # unit 1 completed before the crash
    document = _doc([a, b])
    plan = _plan([_unit([a], unit_id="u000"), _unit([b], unit_id="u001")])

    backend = RecordingBackend(_echo())
    translate_document(document, plan, backend=backend)

    assert len(backend.calls) == 1  # only the unfinished unit was sent
    assert a.translated_text == "One."  # untouched
    assert b.translated_text == "EN: Dos."


def test_partially_translated_table_is_not_treated_as_done():
    table = _table_block([(0, 0, "Materia"), (0, 1, "Nota")])
    table.table.cells[0].translated_text = "Subject"  # crashed mid-unit

    backend = RecordingBackend(_echo())
    translate_document(_doc([table]), _plan([_unit([table])]), backend=backend)

    assert len(backend.calls) == 1
    assert all(cell.translated_text for cell in table.table.cells)
