"""Phase 4 -- LLM document-type classification + named-entity recognition (Section 7.1).

Both are one structured-output call through the EXISTING instructor-wrapped LLM
backend (app/services/llm) -- no new infrastructure, no training data. The LLM
classifier replaces the multilingual-keyword `infer_document_type` heuristic
(planning.py), and the NER supplements the deterministic regexes: it finds the
names, institutions and countries no regex can find in an unknown language,
which is exactly the "extract important features such as names and countries"
feature V2 adds. The regexes stay for URL/EMAIL/DATE/NUMBER, where they are
precise, free and deterministic.

This never breaks the pipeline: any LLM failure (provider down, malformed
output, no key configured) falls back to the keyword heuristic with no entities,
so a job still plans and translates.
"""

from loguru import logger

from app.models.classification import ClassificationResult, DocumentType
from app.models.udm import BlockType, UDMDocument

# Cap the text handed to the classifier: a document's type and principals are
# clear from its headings and first page or two, and this keeps the call cheap.
_MAX_CHARS = 6000

_SYSTEM_PROMPT = (
    "You are a document analyst. Classify the document into exactly one type and "
    "extract its named entities. Types: LOR (letter of recommendation), SOP "
    "(statement of purpose), TRANSCRIPT, MARKSHEET, ESSAY, CERTIFICATE, RESUME, "
    "LETTER, INVOICE, OTHER. Extract entities of these types only: PERSON, "
    "ORGANIZATION, INSTITUTION, COUNTRY, LOCATION, DATE, GRADE, COURSE, "
    "ID_NUMBER, EMAIL, URL. Return each entity's exact surface value from the "
    "text. Do not invent entities that are not present."
)

# LLM DocumentType (or legacy keyword) -> whether the register is formal.
_FORMAL_TYPES = {
    "lor", "sop", "transcript", "marksheet", "certificate", "resume", "letter", "invoice",
}


def is_formal(document_type: str | None) -> bool:
    return (document_type or "").lower() in _FORMAL_TYPES


def _document_text(document: UDMDocument, max_chars: int = _MAX_CHARS) -> str:
    headings: list[str] = []
    body: list[str] = []
    for page in document.pages:
        for block in page.blocks:
            if not block.text:
                continue
            (headings if block.type == BlockType.HEADING else body).append(block.text)
    text = "HEADINGS:\n" + "\n".join(headings) + "\n\nBODY:\n" + "\n".join(body)
    return text[:max_chars]


def classify_document(document: UDMDocument, backend) -> ClassificationResult:
    """Classify `document` and extract its entities via one structured LLM call."""
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": f"Classify this document and extract its named entities.\n\n{_document_text(document)}"},
    ]
    return backend.complete(messages, ClassificationResult)


def classify_document_safe(document: UDMDocument, backend) -> ClassificationResult:
    """`classify_document` with a keyword fallback -- classification must never
    fail a job."""
    try:
        result = classify_document(document, backend)
        logger.info(
            f"classified as {result.document_type.value} with {len(result.entities)} entity(ies)"
        )
        return result
    except Exception as exc:
        from app.pipeline.planning import infer_document_type

        keyword = infer_document_type(document)
        fallback = _KEYWORD_TO_TYPE.get(keyword, DocumentType.OTHER)
        logger.warning(
            f"LLM classification unavailable ({type(exc).__name__}: {exc}); "
            f"falling back to the keyword heuristic -> {fallback.value}"
        )
        return ClassificationResult(document_type=fallback, entities=[])


_KEYWORD_TO_TYPE = {
    "certificate": DocumentType.CERTIFICATE,
    "transcript": DocumentType.TRANSCRIPT,
    "letter": DocumentType.LETTER,
    "invoice": DocumentType.INVOICE,
    "generic": DocumentType.OTHER,
}
