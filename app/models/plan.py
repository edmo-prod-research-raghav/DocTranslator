"""Translation plan -- the Phase 4 (app.pipeline.planning) output.

The UDM says what the document *is*; the plan says what gets sent to the
LLM in Phase 5 and how it's grouped. It is deliberately a separate
artifact rather than more fields on the UDM: a plan is disposable
(re-plannable at any time from the Phase 3 UDM, e.g. after a token-budget
change), whereas the UDM is the document itself.

A unit never carries block *text* -- only block ids. Phase 5 resolves ids
against the working UDM, so there is exactly one copy of every string in
the system and no way for the plan to drift out of sync with the document.
"""

from pydantic import BaseModel

from app.models.udm import UDMDocument


class TranslationUnit(BaseModel):
    """One LLM call's worth of work: a contiguous run of blocks, in
    reading order, whose combined estimated token cost fits the budget."""

    unit_id: str
    section_title: str | None = None  # title of the section this unit starts in, for prompt context
    hierarchy_level: int = 0
    block_ids: list[str]
    estimated_tokens: int


class TranslationPlan(BaseModel):
    doc_id: str
    source_language: str | None
    target_language: str = "en"
    document_type: str  # certificate | transcript | letter | invoice | generic
    formality: str  # formal | neutral -- passed as an instruction into the Phase 5 prompt
    token_budget: int
    units: list[TranslationUnit]


def validate_plan(plan: TranslationPlan, document: UDMDocument) -> None:
    """Structural sanity check of a plan against the document it was built
    from (Phase 4 DoD). Raises ValueError on the first inconsistency.

    A single block whose own text exceeds the budget is allowed to form an
    over-budget unit -- a block is the smallest addressable unit of
    translation (output is keyed by block id), so there is nothing smaller
    to split it into. The planner logs a warning in that case.
    """
    reading_order = {
        block.id: block.reading_order for page in document.pages for block in page.blocks
    }

    seen: set[str] = set()
    previous_order = -1
    for unit in plan.units:
        if not unit.block_ids:
            raise ValueError(f"unit {unit.unit_id} has no blocks")
        for block_id in unit.block_ids:
            if block_id not in reading_order:
                raise ValueError(f"unit {unit.unit_id} references unknown block {block_id}")
            if block_id in seen:
                raise ValueError(f"block {block_id} appears in more than one translation unit")
            seen.add(block_id)
            if reading_order[block_id] <= previous_order:
                raise ValueError(f"unit {unit.unit_id} breaks document reading order at block {block_id}")
            previous_order = reading_order[block_id]

        if unit.estimated_tokens > plan.token_budget and len(unit.block_ids) > 1:
            raise ValueError(
                f"unit {unit.unit_id} is over the token budget "
                f"({unit.estimated_tokens} > {plan.token_budget}) but is splittable"
            )
