"""Phase 4 -- Translation Planning.

Decides WHAT gets sent to the LLM and HOW it's grouped, and extracts the
entities that must survive translation untouched. Runs entirely on the
Phase 3 UDM -- it never re-opens the source file.

Three jobs:

  1. Entity extraction. Regex passes for URLs, emails, dates, grades and
     bare numbers run BEFORE translation, and the hits are attached to
     their owning Block as `Entity` objects. Phase 5 swaps every
     `preserve_verbatim=True` entity for a placeholder token before the
     LLM call and restores it afterwards, so the LLM can never
     "helpfully" localize a date, rewrite a score, or mangle a URL.

     Names are the exception. No regex can reliably find a personal name
     in an unknown source language and script, so name detection here is
     deliberately a *candidate* pass: capitalized multi-token runs sitting
     next to a label word ("Name:", "Awarded to:", "Student:") are
     recorded as NAME entities with `preserve_verbatim=False` -- meaning
     they stay in the text sent to the LLM, and Phase 5 asks the model to
     confirm/transliterate them rather than trusting this module's guess.

  2. Chunking. Translation units are cut along Phase 3's section tree, not
     along page boundaries, so a section's heading travels with its body
     and the model always sees coherent context. Units are packed greedily
     up to `settings.TRANSLATION_TOKEN_BUDGET`.

  3. Tone/formality. A keyword heuristic over headings and body text
     classifies the document (certificate / transcript / letter / invoice /
     generic) and derives a register from it. This is a cheap first pass by
     design -- spending an extra LLM round trip just to learn that a
     document titled "Certificate of Completion" is formal would be waste.

Token counts are estimates: the provider exposes no local tokenizer, and the
budget is set conservatively enough (well under any current model's
context window) that estimation error cannot push a call over the limit.
Estimation is script-aware because a chars-per-token ratio calibrated on
Latin text badly under-counts CJK.
"""

import re

from loguru import logger

from app.core.config import settings
from app.models.plan import TranslationPlan, TranslationUnit, validate_plan
from app.models.udm import Block, BlockType, Entity, Section, UDMDocument
from app.pipeline.classification import is_formal

# Blocks that carry no translatable text. Images and signatures are
# re-embedded verbatim by Phase 7, so sending them to the LLM would cost
# tokens and buy nothing.
_TRANSLATABLE_TYPES = {
    BlockType.HEADING,
    BlockType.PARAGRAPH,
    BlockType.LIST,
    BlockType.TABLE,
    BlockType.HEADER,
    BlockType.FOOTER,
}

# --- Token estimation -------------------------------------------------

# Latin/Cyrillic/Greek text runs ~4 characters per token on modern BPE
# vocabularies; CJK and other dense scripts run closer to 1.
_LATIN_CHARS_PER_TOKEN = 4.0
_DENSE_CHARS_PER_TOKEN = 1.0
_DENSE_SCRIPT_START = 0x2E80  # start of the CJK radical range

# Per-block and per-cell overhead for the JSON scaffolding (block ids,
# row/col indices, braces) each unit carries in the Phase 5 payload.
_BLOCK_OVERHEAD_TOKENS = 12
_CELL_OVERHEAD_TOKENS = 8


def estimate_tokens(text: str | None) -> int:
    if not text:
        return 0
    dense = sum(1 for char in text if ord(char) >= _DENSE_SCRIPT_START)
    latin = len(text) - dense
    return max(1, round(latin / _LATIN_CHARS_PER_TOKEN + dense / _DENSE_CHARS_PER_TOKEN))


def estimate_block_tokens(block: Block) -> int:
    if block.type == BlockType.TABLE and block.table is not None:
        cells = block.table.cells
        return _BLOCK_OVERHEAD_TOKENS + sum(
            estimate_tokens(cell.text) + _CELL_OVERHEAD_TOKENS for cell in cells
        )
    return _BLOCK_OVERHEAD_TOKENS + estimate_tokens(block.text)


# --- Entity extraction ------------------------------------------------

_MONTHS = (
    r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?"
    r"|Aug(?:ust)?|Sep(?:t)?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
)

_NAME_LABELS = (
    r"Name|Full Name|Student|Candidate|Recipient|Holder|Bearer|Employee"
    r"|Awarded to|Presented to|Issued to|Signed by|Mr|Mrs|Ms|Dr|Prof"
)

# Ordered most-specific-first: an earlier pattern's match consumes those
# characters, so NUMBER (the greediest) can never re-claim the digits
# inside an already-matched date, grade, or URL.
_ENTITY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # The final character class excludes sentence punctuation so a URL at
    # the end of a sentence doesn't swallow the period that follows it.
    ("URL", re.compile(r"(?:https?://|www\.)[^\s<>()\[\],]*[^\s<>()\[\],.;:!?'\"]", re.IGNORECASE)),
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]*\w", re.IGNORECASE)),
    ("DATE", re.compile(rf"\b\d{{1,2}}\s+(?:{_MONTHS})\.?,?\s+\d{{4}}\b", re.IGNORECASE)),
    ("DATE", re.compile(rf"\b(?:{_MONTHS})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}\b", re.IGNORECASE)),
    ("DATE", re.compile(r"\b\d{4}-\d{2}-\d{2}\b")),
    ("DATE", re.compile(r"\b\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2,4}\b")),
    ("GRADE", re.compile(r"\b\d{1,3}(?:\.\d+)?\s*%")),
    ("GRADE", re.compile(r"\b\d{1,3}(?:\.\d+)?\s*/\s*\d{1,3}(?:\.\d+)?\b")),
    (
        "GRADE",
        re.compile(
            r"\b(?:GPA|CGPA|Grade|Score|Mark|Marks|Result)\b\s*(?:of|is|are|[:=])?\s*"
            r"(?P<value>\d{1,3}(?:\.\d+)?|[A-F][+-]?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "NAME",
        re.compile(
            rf"\b(?:{_NAME_LABELS})\b\.?\s*:?\s*"
            r"(?P<value>[A-Z][\w'’-]+(?:\s+(?:[A-Z][\w'’-]+|[a-z]{1,3}\s+[A-Z][\w'’-]+)){1,3})"
        ),
    ),
    ("NUMBER", re.compile(r"\b\d+(?:,\d{3})*(?:\.\d+)?\b")),
]

# Entities the LLM must never see the value of. NAME is excluded on
# purpose: a regex-flagged name is only a *candidate*, so it stays in the
# prompt for Phase 5 to confirm or transliterate.
_VERBATIM_TYPES = {"URL", "EMAIL", "DATE", "GRADE", "NUMBER"}

# A bare number is only worth hiding from the model if getting it wrong would
# actually matter. An amount, an ID, a year: yes. The "1." that numbers a list
# item, or the "2" in a form's column header: no.
#
# This is not fussiness -- it is the difference between a document that
# translates and one that fails. On a real Hindi application form, a 26x7 table
# carried 23 placeholder tokens, THIRTEEN of which were single digits from list
# numbering:
#     '__ENTITY_0__. शैक्षणणक उपिजधधयां, __ENTITY_1__ ...'
# The model, handed a table riddled with two dozen opaque tokens, eventually
# put one in the wrong cell -- and the whole job failed. Protecting the digit
# "1" bought nothing and cost the document.
#
# A number is protected if it is long enough to be a value someone would check
# (an ID, a year, an amount) or carries a decimal/thousands separator.
_MIN_PROTECTED_DIGITS = 3


def _is_significant_number(value: str) -> bool:
    digits = sum(1 for char in value if char.isdigit())
    if digits >= _MIN_PROTECTED_DIGITS:
        return True
    return any(separator in value for separator in (".", ","))


def _preserve_verbatim(entity_type: str, value: str) -> bool:
    if entity_type not in _VERBATIM_TYPES:
        return False
    if entity_type == "NUMBER":
        return _is_significant_number(value)
    return True

# Labels can stack ("Issued to Student Maria Lima"): the outer pattern
# anchors on the first one, which leaves the second sitting at the head of
# the captured name. Strip any leading labels off the value.
_LEADING_NAME_LABEL = re.compile(rf"^(?:{_NAME_LABELS})\b\.?\s*:?\s*", re.IGNORECASE)


def _overlaps(span: tuple[int, int], taken: list[tuple[int, int]]) -> bool:
    return any(span[0] < end and start < span[1] for start, end in taken)


def _clean_name(value: str) -> str:
    previous = None
    while previous != value:
        previous = value
        value = _LEADING_NAME_LABEL.sub("", value).strip()
    return value


def extract_entities(text: str | None) -> list[Entity]:
    """Find every preserve-worthy span in `text`, most-specific pattern
    first, de-duplicated by (type, value) so a date repeated three times
    in one block yields one Entity rather than three."""
    if not text:
        return []

    taken: list[tuple[int, int]] = []
    found: list[Entity] = []
    seen: set[tuple[str, str]] = set()

    for entity_type, pattern in _ENTITY_PATTERNS:
        for match in pattern.finditer(text):
            if _overlaps(match.span(), taken):
                continue
            taken.append(match.span())
            groups = match.groupdict()
            value = (groups.get("value") or match.group(0)).strip()
            if entity_type == "NAME":
                value = _clean_name(value)
            if not value:
                continue
            key = (entity_type, value)
            if key in seen:
                continue
            seen.add(key)
            found.append(
                Entity(
                    type=entity_type,
                    original_value=value,
                    preserve_verbatim=_preserve_verbatim(entity_type, value),
                )
            )

    return found


def _attach_entities(document: UDMDocument) -> None:
    """Populate `Block.entities` in place for every translatable block.

    A table's entities are attached to the table Block itself (the UDM has
    no per-cell entity list), which is all Phase 5 needs: placeholder
    substitution is done per-string against the values recorded here.
    """
    for page in document.pages:
        for block in page.blocks:
            if block.type not in _TRANSLATABLE_TYPES:
                continue
            if block.type == BlockType.TABLE and block.table is not None:
                cell_texts = "\n".join(cell.text for cell in block.table.cells if cell.text)
                block.entities = extract_entities(cell_texts)
            else:
                block.entities = extract_entities(block.text)


# --- Document type & formality ---------------------------------------

# Keywords are matched against the document in its ORIGINAL language, which
# is the whole difficulty: an English-only keyword list would classify every
# real DocFlow input -- a Spanish certificate, a German transcript -- as
# "generic", and the formality instruction Phase 5 depends on would never
# fire on the documents it exists for. So each type carries its cognates
# across the Latin-script European languages DocFlow targets. This is still
# only a cheap first pass by design: it is a hint for the prompt, not a
# classification anyone downstream is betting correctness on.
_DOCUMENT_TYPE_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    (
        "transcript",
        (
            # en
            "transcript", "marksheet", "mark sheet", "grade report", "academic record", "semester",
            # es / pt
            "expediente", "calificaciones", "notas", "historial", "boletim", "histórico escolar",
            # fr
            "relevé de notes", "bulletin", "relevé",
            # de / it
            "zeugnis", "noten", "notenspiegel", "pagella", "libretto",
        ),
    ),
    (
        "certificate",
        (
            # en
            "certificate", "certifies", "certify", "diploma", "degree", "awarded", "conferred",
            "completion",
            # es / pt
            "certificado", "certifica", "constancia", "licenciatura", "título", "titulo",
            "diploma de", "otorga", "confiere",
            # fr
            "certificat", "certifie", "diplôme", "atteste", "attestation",
            # de / it
            "zertifikat", "urkunde", "bescheinigung", "abschluss", "verleiht", "laurea", "attestato",
        ),
    ),
    (
        "invoice",
        (
            "invoice", "receipt", "amount due", "bill to", "subtotal", "tax invoice",
            "factura", "recibo", "importe", "facture", "rechnung", "betrag", "fattura",
        ),
    ),
    (
        "letter",
        (
            "dear", "sincerely", "yours faithfully", "yours truly", "to whom it may concern", "letter",
            "estimado", "estimada", "atentamente", "cordialmente", "carta", "saluda",
            "lettre", "madame", "monsieur", "cordialement", "veuillez agréer",
            "sehr geehrte", "mit freundlichen grüßen", "brief", "lettera",
        ),
    ),
]

# Keywords are matched on word boundaries, not as bare substrings: "carta"
# must not fire inside "descarta", and "notas" must not fire inside a
# longer word that merely contains it.
_DOCUMENT_TYPE_PATTERNS: list[tuple[str, list[re.Pattern[str]]]] = [
    (doc_type, [re.compile(rf"\b{re.escape(keyword)}\b", re.IGNORECASE) for keyword in keywords])
    for doc_type, keywords in _DOCUMENT_TYPE_KEYWORDS
]

# Everything DocFlow is built for -- certificates, transcripts, official
# letters, invoices -- is a formal register document. "generic" is the
# only case where a neutral register is the safer default.
_FORMAL_DOCUMENT_TYPES = {"certificate", "transcript", "letter", "invoice"}


def infer_document_type(document: UDMDocument) -> str:
    """Keyword heuristic over the document's text in its source language,
    weighting headings heavily -- a document titled "Certificado de
    Estudios" is a certificate even if no body text says so."""
    headings = " ".join(
        block.text
        for page in document.pages
        for block in page.blocks
        if block.type == BlockType.HEADING and block.text
    )
    body = " ".join(
        block.text
        for page in document.pages
        for block in page.blocks
        if block.type in _TRANSLATABLE_TYPES and block.text
    )

    scores: dict[str, int] = {}
    for doc_type, patterns in _DOCUMENT_TYPE_PATTERNS:
        score = sum(3 for pattern in patterns if pattern.search(headings))
        score += sum(1 for pattern in patterns if pattern.search(body))
        if score:
            scores[doc_type] = score

    if not scores:
        return "generic"
    return max(scores.items(), key=lambda item: item[1])[0]


def infer_formality(document_type: str) -> str:
    return "formal" if is_formal(document_type) else "neutral"


# --- Chunking ---------------------------------------------------------


def _flatten_sections(sections: list[Section]) -> list[tuple[Section, list[str]]]:
    """Depth-first walk of the section tree, yielding each section paired
    with the block ids it owns directly (its heading, then its own
    content). Subsections follow as their own entries, so the resulting
    order is exactly the document's reading order."""
    flat: list[tuple[Section, list[str]]] = []
    for section in sections:
        ids = ([section.heading_block_id] if section.heading_block_id else []) + list(section.block_ids)
        flat.append((section, ids))
        flat.extend(_flatten_sections(section.subsections))
    return flat


def _ordered_segments(document: UDMDocument) -> list[tuple[Section | None, list[Block]]]:
    """Resolve the section tree into (section, translatable blocks) pairs.

    Falls back to one page-sized segment per page when Phase 3 produced no
    sections (a document with no headings at all, e.g. a bare scanned
    image), so planning never depends on the section tree being non-empty.
    """
    blocks_by_id = {block.id: block for page in document.pages for block in page.blocks}

    segments: list[tuple[Section | None, list[Block]]] = []
    if document.sections:
        for section, block_ids in _flatten_sections(document.sections):
            blocks = [
                blocks_by_id[block_id]
                for block_id in block_ids
                if block_id in blocks_by_id and blocks_by_id[block_id].type in _TRANSLATABLE_TYPES
            ]
            if blocks:
                segments.append((section, blocks))
    else:
        for page in document.pages:
            blocks = [block for block in page.blocks if block.type in _TRANSLATABLE_TYPES]
            if blocks:
                segments.append((None, blocks))

    for _, blocks in segments:
        blocks.sort(key=lambda block: block.reading_order)
    return segments


def _build_units(document: UDMDocument, token_budget: int) -> list[TranslationUnit]:
    """Pack whole sections into budget-sized units, splitting only when a
    section cannot fit in one.

    Packing is done at *section* granularity, not block granularity: a
    section that fits is added to the current unit whole, or starts a new
    one. Packing block-by-block instead would let a unit fill up right
    after a heading, stranding that heading at the end of one call while
    its body goes to the next -- exactly the loss of context that chunking
    along Phase 3's tree exists to prevent.

    A section too large for the budget is split at block boundaries and
    always ends its own unit, so a unit boundary never lands mid-section
    when it didn't have to. A single block larger than the whole budget
    gets a unit to itself and is logged -- a block is the smallest
    addressable unit of translation (output is keyed by block id), so
    there is nothing smaller to split it into.
    """
    units: list[TranslationUnit] = []
    current_blocks: list[Block] = []
    current_tokens = 0
    current_section: Section | None = None

    def flush() -> None:
        nonlocal current_blocks, current_tokens, current_section
        if not current_blocks:
            return
        units.append(
            TranslationUnit(
                unit_id=f"{document.doc_id}-u{len(units):03d}",
                section_title=current_section.title if current_section else None,
                hierarchy_level=max(current_section.hierarchy_level, 0) if current_section else 0,
                block_ids=[block.id for block in current_blocks],
                estimated_tokens=current_tokens,
            )
        )
        current_blocks = []
        current_tokens = 0
        current_section = None

    def add(block: Block, section: Section | None, tokens: int) -> None:
        nonlocal current_tokens, current_section
        if not current_blocks:
            current_section = section
        current_blocks.append(block)
        current_tokens += tokens

    for section, blocks in _ordered_segments(document):
        block_tokens = {block.id: estimate_block_tokens(block) for block in blocks}
        section_tokens = sum(block_tokens.values())

        if section_tokens <= token_budget:
            if current_blocks and current_tokens + section_tokens > token_budget:
                flush()
            for block in blocks:
                add(block, section, block_tokens[block.id])
            continue

        flush()
        for block in blocks:
            tokens = block_tokens[block.id]
            if tokens > token_budget:
                flush()
                logger.warning(
                    f"block {block.id} alone estimates {tokens} tokens, over the "
                    f"{token_budget}-token budget; emitting it as an over-budget single-block unit"
                )
                add(block, section, tokens)
                flush()
                continue
            if current_blocks and current_tokens + tokens > token_budget:
                flush()
            add(block, section, tokens)
        flush()

    flush()
    return units


def plan_translation(
    document: UDMDocument,
    token_budget: int | None = None,
    document_type: str | None = None,
    target_language: str = "en",
) -> TranslationPlan:
    """Build the Phase 5 work plan for an already-understood UDMDocument.

    Mutates `document` in place to attach extracted entities to their
    blocks, and returns the plan (units, document type, formality). Both
    halves matter: the plan tells Phase 5 what to call the LLM with, and
    the entities tell it what to hide from the LLM.

    `document_type`, when given, is the LLM classifier's answer (Section 7.1)
    and overrides the keyword heuristic; formality is derived from it either way.
    `target_language` is the user's upload-time choice (app/core/languages.py),
    stamped onto the plan -- Phase 5 reads it from there, never from the Job row.
    """
    budget = token_budget or settings.TRANSLATION_TOKEN_BUDGET

    _attach_entities(document)

    if document_type is None:
        document_type = infer_document_type(document)
    plan = TranslationPlan(
        doc_id=document.doc_id,
        source_language=document.source_language,
        target_language=target_language,
        document_type=document_type,
        formality=infer_formality(document_type),
        token_budget=budget,
        units=_build_units(document, budget),
    )

    validate_plan(plan, document)
    logger.info(
        f"planned {len(plan.units)} translation unit(s) for a {document_type} document "
        f"({plan.formality} register, budget {budget} tokens/unit)"
    )
    return plan
