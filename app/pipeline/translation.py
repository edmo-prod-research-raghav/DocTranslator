"""Phase 5 -- Context-Aware Translation.

Translates each Phase 4 unit into the plan's target language (the user's
upload-time choice, English by default -- app/core/languages.py) while
preserving meaning, tone, hierarchy, table structure and entity values --
reliably enough that the output can be validated and retried at unit level
rather than trusted.

The reliability story here rests on four mechanisms, in order of how much
they buy:

  1. **Structured output.** `instructor` forces the model to answer as a
     `TranslationResult`: one entry per block_id it was given, tables as a
     row/col grid rather than flattened text. That makes a bad answer
     *detectable* -- a missing block, an invented block id, a dropped table
     cell is a mechanical mismatch, not prose someone has to eyeball. Any
     mismatch raises `TranslationStructureError` and the unit is re-sent
     with a stricter prompt.

  2. **Entity placeholders.** Every entity Phase 4 marked
     `preserve_verbatim=True` (dates, grades, URLs, emails, numbers) is
     swapped for an `__ENTITY_n__` token *before* the call and restored
     *after*, so the LLM is never in a position to localize a date or
     "fix" a score -- it cannot alter what it cannot see. Each occurrence
     gets its own token, so "every token comes back exactly once" is an
     exact post-call assertion.

  3. **Glossary.** Terms translated in one unit are fed into the prompt of
     every later unit in the same document, so an institution or
     qualification named in section 1 doesn't get rendered differently in
     section 4.

  4. **Unit-scoped failure.** Results are written into the working UDM and
     checkpointed as each unit completes. A job that dies on unit 8 of 12
     resumes at unit 8 -- already-translated blocks are skipped, not
     re-billed (Section 5.3).

Which LLM answers is not this module's business. Transient-failure retry,
primary/fallback model selection and every vendor SDK live one layer down,
behind the `TranslationBackend` interface in app/services/llm/ -- so this
module reads identically whether the provider is OpenAI or Gemini, and it is
what lets the whole mechanism above be tested against a fake backend with
no network. `get_backend()` resolves the provider from config (LLM_PROVIDER).
"""

import json
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

from loguru import logger

from app.core.languages import target_name
from app.models.plan import TranslationPlan, TranslationUnit
from app.models.translation import TranslationResult
from app.models.udm import Block, BlockType, UDMDocument
from app.services.llm import TranslationBackend, get_backend

# How many times a unit is re-sent when the model returns structurally
# wrong output (missing block ids, mangled placeholders, dropped cells).
# The second and later attempts carry a stricter prompt naming the exact
# failure.
_STRUCTURE_ATTEMPTS = 3

# Cap on glossary terms injected into a prompt. A glossary that grows
# without bound would eventually crowd out the content it exists to make
# consistent -- the most recent terms are the ones nearest in context.
_MAX_GLOSSARY_TERMS = 40

# How many times a failing unit may be halved before the error stands. Depth 3
# turns one over-large call into at most eight small ones -- past that, the
# problem is not the size.
_MAX_SPLIT_DEPTH = 3

_PLACEHOLDER_RE = re.compile(r"__ENTITY_\d+__")


class TranslationStructureError(Exception):
    """The model's answer didn't match the input structurally. Retryable
    with a stricter prompt -- distinct from a provider/network failure."""


# --- Entity masking ---------------------------------------------------


def _mask_text(text: str, values: list[str], counter: Iterator[int]) -> tuple[str, dict[str, str]]:
    """Replace every occurrence of every preserve-verbatim value with its
    own placeholder token.

    Values are matched longest-first so a NUMBER entity ("4.0") can't
    partially consume the GRADE entity that contains it ("3.9/4.0"). The
    substitution is a single forward scan, so text already replaced is
    never rescanned -- which matters because a placeholder like
    `__ENTITY_1__` itself contains digits that a naive repeated-replace
    loop would happily mask again.
    """
    mapping: dict[str, str] = {}
    if not text or not values:
        return text, mapping

    pattern = re.compile("|".join(re.escape(value) for value in sorted(values, key=len, reverse=True)))

    def replace(match: re.Match[str]) -> str:
        token = f"__ENTITY_{next(counter)}__"
        mapping[token] = match.group(0)
        return token

    return pattern.sub(replace, text), mapping


def _unmask_text(text: str, mapping: dict[str, str]) -> str:
    for token, value in mapping.items():
        text = text.replace(token, value)
    return text


def _assert_placeholders_intact(context: str, translated: str, mapping: dict[str, str]) -> None:
    """Every token inserted pre-call must come back exactly once. A model
    that drops, duplicates, or invents one has corrupted an entity value,
    which is precisely the failure the placeholder scheme exists to catch.
    """
    for token in mapping:
        count = translated.count(token)
        if count != 1:
            raise TranslationStructureError(
                f"{context}: placeholder {token} appears {count} times in the translation (expected exactly 1)"
            )
    for stray in set(_PLACEHOLDER_RE.findall(translated)) - set(mapping):
        raise TranslationStructureError(f"{context}: translation invented placeholder {stray}")


def _assert_not_empty(context: str, source: str, translated: str) -> None:
    """A non-empty source may not translate to nothing.

    An empty translation is not a translation, and it does not fail safely: the
    renderer falls back to the source text, so the ORIGINAL-script string is
    what lands on the page -- and if the source is Hindi, Chinese or Arabic,
    the bundled Latin fonts cannot draw it and the reader gets tofu boxes.
    Observed on a real Hindi form: the model returned "" for a cell reading
    'कारण' and the PDF shipped an undrawable glyph.

    Retryable: the stricter prompt tells the model to return the source
    unchanged rather than nothing at all.
    """
    if source.strip() and not translated.strip():
        raise TranslationStructureError(
            f"{context}: the model returned an empty translation for non-empty source text "
            f"{source.strip()[:40]!r}"
        )


def _verbatim_values(block: Block) -> list[str]:
    return [entity.original_value for entity in block.entities if entity.preserve_verbatim]


# --- Prompt construction ----------------------------------------------


def _system_prompt(plan: TranslationPlan, glossary: dict[str, str], strict_reason: str | None) -> str:
    source = plan.source_language or "the source language"
    target = target_name(plan.target_language)
    lines = [
        f"You are a professional document translator. Translate from {source} into {target}.",
        f"The document is a {plan.document_type}. Use a {plan.formality} register throughout.",
        "",
        "The input gives you `text_blocks` (each with an `id` and its `source` text) and "
        "`table_blocks` (each with an `id` and `cells`). You must answer with the "
        "TranslationResult schema: `blocks` and `tables`, each carrying `block_id` and "
        "`translated_text`. Do NOT echo the input fields back.",
        "",
        "Rules:",
        "1. Return exactly one entry per id you are given. Never omit an id, never invent "
        "one, never merge two blocks into one entry.",
        "2. Copy every id back exactly as given, as `block_id`.",
        "3. Tokens of the form __ENTITY_7__ are protected values (dates, grades, URLs, emails, "
        "numbers). Reproduce each one character-for-character, exactly once, in the same place in "
        "the sentence. Never translate, reformat, renumber, or drop one.",
        "4. For tables, return every cell you are given with its row and col indices unchanged. "
        "Translate only the cell text. Never reorder, merge, or drop cells.",
        "5. Translate meaning, not words. Preserve the tone and the document's structure. "
        "Do not add commentary, notes, or explanations to the translated text.",
        f"6. If a block's text is already in {target}, return it unchanged.",
        "7. NEVER return an empty string for text that is not empty. If a fragment is "
        "untranslatable, ambiguous, or already correct, return it unchanged -- an empty "
        "answer drops the content from the document entirely.",
    ]

    if glossary:
        recent = list(glossary.items())[-_MAX_GLOSSARY_TERMS:]
        lines += [
            "",
            "Glossary -- these terms were already translated earlier in this document. "
            f"Use these exact {target} renderings so the document stays internally consistent:",
        ]
        lines += [f"  - {source_term} -> {rendering}" for source_term, rendering in recent]

    if strict_reason:
        lines += [
            "",
            "IMPORTANT: your previous attempt at this exact unit was rejected because: "
            f"{strict_reason}",
            "Fix precisely that problem. Return every block_id, every table cell, and every "
            "__ENTITY_n__ token exactly as instructed above.",
        ]

    return "\n".join(lines)


@dataclass
class _MaskedCell:
    row: int
    col: int
    text: str
    mapping: dict[str, str]


@dataclass
class _MaskedBlock:
    """A block with its protected entity values already swapped out for
    placeholder tokens -- the only form in which it is ever shown to the
    LLM. The mappings are what turn the answer back into real text.

    Mappings are tracked per *cell* for tables, not per block: the tokens
    in cell (1,1) have no business being asserted against the translation
    of cell (0,0), so each cell is validated only against its own.
    """

    block: Block
    mapping: dict[str, str] = field(default_factory=dict)  # token -> value, for non-table blocks
    text: str | None = None  # masked text, for non-table blocks
    cells: list[_MaskedCell] = field(default_factory=list)

    @property
    def is_table(self) -> bool:
        return self.block.type == BlockType.TABLE and self.block.table is not None


def _unit_payload(masked: list[_MaskedBlock], unit: TranslationUnit) -> str:
    """The unit as JSON -- tables as a real grid, never flattened, so the model
    cannot misalign a column.

    The input keys are deliberately NOT the output keys. An earlier version
    sent `{"blocks": [{"block_id", "type", "hierarchy_level", "text"}]}`, which
    is very nearly the shape of TranslationResult -- and on a large form the
    model simply echoed the input structure back as its function call, `"text"`
    field and all. The provider rejected it as a malformed tool call, on both
    models, every retry. Making the request look nothing like the response removes the
    temptation to copy it: the model has to actually fill in `translated_text`
    because nothing in front of it already has that name.
    """
    payload: dict = {
        "section": unit.section_title,
        "text_blocks": [],
        "table_blocks": [],
    }

    for item in masked:
        if item.is_table:
            payload["table_blocks"].append(
                {
                    "id": item.block.id,
                    "cells": [
                        {"row": cell.row, "col": cell.col, "source": cell.text} for cell in item.cells
                    ],
                }
            )
        else:
            payload["text_blocks"].append({"id": item.block.id, "source": item.text or ""})

    return json.dumps(payload, ensure_ascii=False, indent=2)


# --- Response validation ----------------------------------------------


def _apply_result(result: TranslationResult, masked: list[_MaskedBlock]) -> None:
    """Check the model's answer covers the input exactly, then write the
    unmasked translations onto the blocks. Nothing is written until every
    check has passed, so a rejected unit leaves the UDM untouched and the
    retry starts from clean state."""
    text_items = {item.block.id: item for item in masked if not item.is_table}
    table_items = {item.block.id: item for item in masked if item.is_table}

    returned = [entry.block_id for entry in result.blocks]
    if len(returned) != len(set(returned)):
        raise TranslationStructureError("model returned the same block_id more than once")

    missing = set(text_items) - set(returned)
    extra = set(returned) - set(text_items)
    if missing or extra:
        raise TranslationStructureError(
            f"block_id mismatch: missing {sorted(missing)}, unexpected {sorted(extra)}"
        )

    returned_tables = [table.block_id for table in result.tables]
    if len(returned_tables) != len(set(returned_tables)):
        raise TranslationStructureError("model returned the same table block_id more than once")
    missing_tables = set(table_items) - set(returned_tables)
    extra_tables = set(returned_tables) - set(table_items)
    if missing_tables or extra_tables:
        raise TranslationStructureError(
            f"table block_id mismatch: missing {sorted(missing_tables)}, unexpected {sorted(extra_tables)}"
        )

    # Stage everything first: validate the whole unit, then commit.
    staged_text: dict[str, str] = {}
    for entry in result.blocks:
        item = text_items[entry.block_id]
        _assert_not_empty(f"block {entry.block_id}", item.text, entry.translated_text)
        _assert_placeholders_intact(f"block {entry.block_id}", entry.translated_text, item.mapping)
        staged_text[entry.block_id] = _unmask_text(entry.translated_text, item.mapping)

    staged_cells: dict[str, dict[tuple[int, int], str]] = {}
    for table in result.tables:
        item = table_items[table.block_id]
        source_cells = {(cell.row, cell.col): cell for cell in item.cells}
        got = {(cell.row, cell.col) for cell in table.cells}
        if set(source_cells) != got:
            raise TranslationStructureError(
                f"table {table.block_id}: cell grid mismatch -- "
                f"missing {sorted(set(source_cells) - got)}, unexpected {sorted(got - set(source_cells))}"
            )
        staged_cells[table.block_id] = {}
        for cell in table.cells:
            source = source_cells[(cell.row, cell.col)]
            mapping = source.mapping
            _assert_not_empty(
                f"table {table.block_id} cell ({cell.row},{cell.col})", source.text, cell.translated_text
            )
            _assert_placeholders_intact(
                f"table {table.block_id} cell ({cell.row},{cell.col})",
                cell.translated_text,
                mapping,
            )
            staged_cells[table.block_id][(cell.row, cell.col)] = _unmask_text(cell.translated_text, mapping)

    for block_id, text in staged_text.items():
        text_items[block_id].block.translated_text = text
    for block_id, cells in staged_cells.items():
        table = table_items[block_id].block.table
        assert table is not None
        for cell in table.cells:
            cell.translated_text = cells[(cell.row, cell.col)]


# --- Unit translation -------------------------------------------------


def _mask_unit(blocks: list[Block], mask_entities: bool = True) -> list[_MaskedBlock]:
    """Mask every protected entity value in the unit, block by block.

    The placeholder counter is shared across the whole unit, so tokens are
    unique within one prompt -- two blocks can't both be handed an
    `__ENTITY_0__` meaning different things.
    """
    counter = iter(range(100_000))
    masked: list[_MaskedBlock] = []

    for block in blocks:
        # `mask_entities=False` is the last-resort mode (see translate_unit):
        # the model is shown the real values instead of placeholders, and the
        # values are verified to have survived afterwards.
        values = _verbatim_values(block) if mask_entities else []

        if block.type == BlockType.TABLE and block.table is not None:
            cells: list[_MaskedCell] = []
            for cell in block.table.cells:
                text, mapping = _mask_text(cell.text, values, counter)
                cells.append(_MaskedCell(row=cell.row, col=cell.col, text=text, mapping=mapping))
            masked.append(_MaskedBlock(block=block, cells=cells))
        else:
            text, mapping = _mask_text(block.text or "", values, counter)
            masked.append(_MaskedBlock(block=block, mapping=mapping, text=text))

    return masked


def _values_survived(blocks: list[Block]) -> None:
    """After an unmasked pass, check every protected value is still there.

    The placeholder scheme's guarantee is that a date or a grade cannot be
    altered. When we fall back to showing the model the real values, that
    guarantee has to be re-established by inspection instead -- otherwise the
    fallback would be a quiet hole in exactly the promise Phase 5 exists to
    keep.
    """
    for block in blocks:
        values = _verbatim_values(block)
        if not values:
            continue

        if block.type == BlockType.TABLE and block.table is not None:
            haystack = " ".join(cell.translated_text or "" for cell in block.table.cells)
        else:
            haystack = block.translated_text or ""

        missing = [value for value in values if value not in haystack]
        if missing:
            raise TranslationStructureError(
                f"block {block.id}: the unmasked fallback lost protected value(s) {missing[:3]}"
            )


def translate_unit(
    unit: TranslationUnit,
    blocks: list[Block],
    plan: TranslationPlan,
    backend: TranslationBackend,
    glossary: dict[str, str],
) -> None:
    """Translate one unit in place, retrying with a stricter prompt while the
    model's answer is structurally wrong.

    If every masked attempt fails, one final attempt is made WITHOUT
    placeholders -- and the protected values are then verified to have survived
    by inspection. The reason is proportionality: the placeholder scheme exists
    to stop a model corrupting a date, but on a dense form (a 26x7 table can
    carry dozens of tokens) a model that merely shuffles one token between
    cells would otherwise cost the user the entire document. A translation
    whose values are verified present is worth far more than no translation at
    all. If even that pass loses a value, the unit fails -- the guarantee is
    re-established, never abandoned.
    """
    strict_reason: str | None = None
    masked = _mask_unit(blocks)
    last_error: TranslationStructureError | None = None

    for attempt in range(1, _STRUCTURE_ATTEMPTS + 1):
        messages = [
            {"role": "system", "content": _system_prompt(plan, glossary, strict_reason)},
            {"role": "user", "content": _unit_payload(masked, unit)},
        ]
        result = backend.complete(messages, TranslationResult)

        try:
            _apply_result(result, masked)
        except TranslationStructureError as exc:
            strict_reason = str(exc)
            last_error = exc
            logger.warning(f"unit {unit.unit_id} attempt {attempt}/{_STRUCTURE_ATTEMPTS} rejected: {exc}")
            continue

        for entry in result.glossary:
            if entry.source_term and entry.target_term:
                glossary.setdefault(entry.source_term, entry.target_term)
        return

    if not _has_placeholders(masked):
        raise last_error  # nothing to fall back to: the failure isn't about masking

    logger.warning(
        f"unit {unit.unit_id}: {_STRUCTURE_ATTEMPTS} masked attempts failed ({last_error}); "
        "retrying without placeholders and verifying the protected values by inspection"
    )

    unmasked = _mask_unit(blocks, mask_entities=False)
    messages = [
        {
            "role": "system",
            "content": _system_prompt(plan, glossary, strict_reason)
            + "\n\nThe protected values now appear literally in the text instead of as "
            "__ENTITY_n__ tokens. Reproduce every date, number, grade, URL and email "
            "EXACTLY as written, character for character, in the same cell or block.",
        },
        {"role": "user", "content": _unit_payload(unmasked, unit)},
    ]
    result = backend.complete(messages, TranslationResult)

    # A unit stays all-or-nothing. _apply_result has to write to the blocks
    # before the values can be inspected, so take a snapshot first and roll
    # back if the inspection fails -- otherwise a rejected fallback would leave
    # the document half-translated, which is exactly what every other failure
    # path is careful not to do.
    snapshot = _snapshot(blocks)
    try:
        _apply_result(result, unmasked)
        _values_survived(blocks)
    except TranslationStructureError:
        _restore(blocks, snapshot)
        raise

    for entry in result.glossary:
        if entry.source_term and entry.target_term:
            glossary.setdefault(entry.source_term, entry.target_term)


def _snapshot(blocks: list[Block]) -> dict:
    return {
        block.id: (
            block.translated_text,
            [cell.translated_text for cell in block.table.cells] if block.table else [],
        )
        for block in blocks
    }


def _restore(blocks: list[Block], snapshot: dict) -> None:
    for block in blocks:
        text, cells = snapshot[block.id]
        block.translated_text = text
        if block.table:
            for cell, previous in zip(block.table.cells, cells, strict=False):
                cell.translated_text = previous


def _has_placeholders(masked: list[_MaskedBlock]) -> bool:
    return any(item.mapping for item in masked) or any(
        cell.mapping for item in masked for cell in item.cells
    )


# --- Document translation ---------------------------------------------


def _translate_unit_or_split(
    unit: TranslationUnit,
    blocks: list[Block],
    plan: TranslationPlan,
    backend: TranslationBackend,
    glossary: dict[str, str],
    depth: int = 0,
) -> None:
    """Translate a unit; if it keeps failing, cut it in half and translate the
    halves.

    Big units fail in ways small units don't. A dense page -- a heading, six
    paragraphs and a 63-cell table in one call -- is where the model garbles
    its function call or shuffles a placeholder between cells. The same content
    in two calls usually goes through without complaint.

    So a unit that has exhausted its own retries is not a dead document; it is
    a unit that is too big. Halving it is a strictly better move than failing
    the job, and it terminates: at depth _MAX_SPLIT_DEPTH, or at a single
    block, there is nothing left to split and the error stands.

    A unit stays all-or-nothing: if any half ultimately fails, the whole unit's
    blocks are rolled back to the state they were in before the attempt.
    """
    try:
        translate_unit(unit, blocks, plan, backend, glossary)
        return
    except Exception as exc:
        if len(blocks) <= 1 or depth >= _MAX_SPLIT_DEPTH:
            raise
        logger.warning(
            f"unit {unit.unit_id} failed as a whole ({type(exc).__name__}: {str(exc)[:120]}); "
            f"splitting its {len(blocks)} blocks in half and retrying"
        )

    snapshot = _snapshot(blocks)
    middle = len(blocks) // 2
    halves = (blocks[:middle], blocks[middle:])

    try:
        for index, half in enumerate(halves):
            sub_unit = TranslationUnit(
                unit_id=f"{unit.unit_id}.{depth}{index}",
                section_title=unit.section_title,
                hierarchy_level=unit.hierarchy_level,
                block_ids=[block.id for block in half],
                estimated_tokens=unit.estimated_tokens // 2,
            )
            _translate_unit_or_split(sub_unit, half, plan, backend, glossary, depth + 1)
    except Exception:
        _restore(blocks, snapshot)
        raise


def _is_translated(block: Block) -> bool:
    if block.type == BlockType.TABLE and block.table is not None:
        return all(cell.translated_text is not None for cell in block.table.cells)
    return block.translated_text is not None


def translate_document(
    document: UDMDocument,
    plan: TranslationPlan,
    backend: TranslationBackend | None = None,
    checkpoint: Callable[[UDMDocument], None] | None = None,
) -> UDMDocument:
    """Translate every unit of `plan` into `document` (mutated in place).

    `checkpoint` is called after each unit completes, so a crash mid-document
    loses at most one unit's work: on a re-run, units whose blocks already
    carry a translation are skipped rather than re-sent (and re-billed).
    """
    backend = backend or get_backend()
    blocks_by_id = {block.id: block for page in document.pages for block in page.blocks}
    glossary: dict[str, str] = {}

    for index, unit in enumerate(plan.units, start=1):
        blocks = [blocks_by_id[block_id] for block_id in unit.block_ids if block_id in blocks_by_id]
        if not blocks:
            continue

        if all(_is_translated(block) for block in blocks):
            logger.info(f"unit {unit.unit_id} ({index}/{len(plan.units)}) already translated; skipping")
            continue

        logger.info(
            f"translating unit {unit.unit_id} ({index}/{len(plan.units)}): "
            f"{len(blocks)} block(s), ~{unit.estimated_tokens} tokens, "
            f"glossary has {len(glossary)} term(s)"
        )
        _translate_unit_or_split(unit, blocks, plan, backend, glossary)

        if checkpoint:
            checkpoint(document)

    logger.info(f"translated {len(plan.units)} unit(s); glossary settled at {len(glossary)} term(s)")
    return document
