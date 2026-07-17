"""Phase 5 structured-output schemas.

These are the shapes `instructor` forces the model to return. The
point of every field here is that a wrong answer is *detectable*: the
model returns block ids and (row, col) coordinates it was given, so a
missing block, an invented block, or a shuffled table column is a
mechanical mismatch the caller can catch and retry -- rather than prose
that has to be trusted because nothing can be checked against it.
"""

from pydantic import BaseModel, Field


class TranslatedBlock(BaseModel):
    block_id: str = Field(description="The exact block_id from the input. Never invent or alter one.")
    translated_text: str = Field(
        description="That block's text translated into the requested target language."
    )


class TranslatedTableCell(BaseModel):
    row: int = Field(description="The exact row index from the input cell.")
    col: int = Field(description="The exact col index from the input cell.")
    translated_text: str = Field(
        description="That cell's text translated into the requested target language."
    )


class TranslatedTable(BaseModel):
    block_id: str = Field(description="The exact block_id of the table from the input.")
    cells: list[TranslatedTableCell] = Field(
        description="One entry per input cell, with row/col preserved exactly as given."
    )


class GlossaryEntry(BaseModel):
    """A term this unit translated that later units must translate the
    same way -- the mechanism behind cross-unit consistency."""

    source_term: str = Field(description="The recurring term as it appears in the source text.")
    # Named `target_term`, not `english_term`: the field name is part of the
    # schema the LLM fills in, and a name that says "english" would cue English
    # glossary entries even when the requested target is French or Turkish.
    target_term: str = Field(
        description="The target-language rendering chosen for it in this unit."
    )


class TranslationResult(BaseModel):
    blocks: list[TranslatedBlock] = Field(
        description="Exactly one entry per non-table block_id given in the input."
    )
    tables: list[TranslatedTable] = Field(
        default=[], description="Exactly one entry per table block_id given in the input."
    )
    glossary: list[GlossaryEntry] = Field(
        default=[],
        description=(
            "Key recurring terms (names of institutions, qualifications, job titles, "
            "subjects) translated in this unit, so later sections render them identically."
        ),
    )
