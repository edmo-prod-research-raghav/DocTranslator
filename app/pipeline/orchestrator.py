"""Phase 9 -- Orchestration.

Advances a job through every status in the state machine, running each
phase in order and updating the Job row after each one completes. The
IDENTIFYING phase runs real Phase 1 classification
(app/pipeline/identify.py); the NORMALIZING phase runs real Phase 2
normalization for every source type: native_pdf and scanned_pdf both go
through the per-page router (app/pipeline/normalize/pdf_router.py, which sends
scanned/complex pages to Textract/Azure via pdf_textract.py), docx
(app/pipeline/normalize/docx.py), and image (wrapped to a one-page PDF by
source_pdf.py, then Textract'd). The retired V1 Tesseract normalizers
(pdf_scanned.py, image.py) now live under legacy/. The
UNDERSTANDING phase runs real Phase 3 enrichment
(app/pipeline/understanding.py), the PLANNING phase runs real Phase 4
translation planning (app/pipeline/planning.py) -- completing Milestone 4
-- the TRANSLATING phase runs real Phase 5 LLM translation
(app/pipeline/translation.py), completing Milestone 5, the LAYOUT phase
runs real Phase 6 adaptive layout (app/pipeline/layout.py), the RENDERING
phase runs real Phase 7 PDF rendering (app/pipeline/render.py) -- which
produces the job's actual deliverable, replacing the Milestone 1
placeholder result file -- and the VALIDATING phase runs real Phase 8
verification (app/pipeline/validate.py). Every phase is now real: this
completes Phase 9, full pipeline integration.

VALIDATING is a gate, not a formality. A document whose rendered PDF does
not faithfully represent its UDM is marked FAILED with the specific failed
checks in its error message -- it is never marked COMPLETED and handed to
a user as though it were fine. Its broken PDF stays on disk to be
diagnosed from; the download endpoint serves nothing that isn't COMPLETED.

The working UDM is persisted to disk as JSON after every phase that
touches it (Section 5.3), so a failure leaves diagnosable state behind
and no later phase ever needs to re-run an earlier one. Phase 4's
translation plan is persisted alongside it as plan.json, and Phase 5
checkpoints the UDM after every translation unit rather than once at the
end of the phase -- LLM calls cost money, so losing a whole document's
worth of them to a failure on the last unit would be indefensible.

Later milestones replace each remaining no-op in `_PHASES` with a call
into the matching app/pipeline module. The sequencing and job-state
bookkeeping built here does not change.
"""

import shutil
import threading
from collections.abc import Callable

from loguru import logger
from sqlmodel import Session

from app.core import db
from app.core.config import settings
from app.core.exceptions import PipelinePhaseError
from app.models.job import JobStatus
from app.models.plan import TranslationPlan
from app.models.udm import BlockType, UDMDocument
from app.pipeline import language_gate
from app.pipeline.classification import classify_document_safe
from app.pipeline.identify import identify
from app.pipeline.layout import adapt_layout
from app.pipeline.normalize.docx import normalize_docx
from app.pipeline.normalize import source_pdf
from app.pipeline.normalize.pdf_native import normalize_native_pdf
from app.pipeline.normalize.pdf_router import normalize_pdf
from app.pipeline.normalize.pdf_textract import normalize_textract_pdf
from app.pipeline.planning import plan_translation
from app.pipeline.render import render
from app.pipeline.render_inplace import render_inplace as render_in_place
from app.pipeline.render_inplace.verify import verify_inplace
from app.pipeline.translation import translate_document
from app.pipeline.understanding import understand
from app.pipeline.validate import ValidationFailedError, validate
from app.services import job_service, storage
from app.services.llm import TranslationBackend, get_backend


# The working UDM holds the document's text in its ORIGINAL script, so these
# files must be UTF-8 explicitly. Path.write_text() defaults to the platform
# encoding -- cp1252 on Windows -- which silently mangles Spanish accents and
# raises UnicodeEncodeError outright on Cyrillic, Greek or CJK. A Russian
# document would have failed at NORMALIZING for reasons having nothing to do
# with the document.
_ENCODING = "utf-8"


def _load_udm(job_id: str) -> UDMDocument:
    """Read back the working UDM a previous phase persisted to disk."""
    return UDMDocument.model_validate_json(storage.udm_path(job_id).read_text(encoding=_ENCODING))


def _save_udm(job_id: str, document: UDMDocument) -> None:
    storage.udm_path(job_id).write_text(document.model_dump_json(indent=2), encoding=_ENCODING)


def _load_plan(job_id: str) -> TranslationPlan:
    return TranslationPlan.model_validate_json(storage.plan_path(job_id).read_text(encoding=_ENCODING))


def _save_plan(job_id: str, plan: TranslationPlan) -> None:
    storage.plan_path(job_id).write_text(plan.model_dump_json(indent=2), encoding=_ENCODING)


def _translation_backend() -> TranslationBackend:
    """The LLM backend the TRANSLATING phase talks to -- whichever provider
    LLM_PROVIDER names (app/services/llm). A seam, not a ceremony: tests swap
    this for a fake so the pipeline can be exercised end-to-end without a
    network call or an API key."""
    return get_backend()


# Source types whose upload IS already a PDF the in-place renderer can edit.
_PDF_SOURCE_TYPES = {"native_pdf", "scanned_pdf"}


def _prepare_source_pdf(source_type: str, upload_path: str, job_id: str, document: UDMDocument) -> str | None:
    """The PDF the in-place renderer will edit, or None to stay on V1's path.

    PDF uploads ARE the source (never mutated -- the renderer writes result.pdf
    elsewhere). Image and DOCX uploads are converted to a PDF BEFORE
    normalization on their own branches of _run_normalize_phase and never reach
    this function.
    """
    if source_type in _PDF_SOURCE_TYPES:
        # Copy the upload to the canonical source.pdf so every in-place job has
        # ONE uniform source-of-truth PDF (plan Section 3: "Ingest always writes
        # it -- PDF: copy"). The upload is never mutated -- the renderer writes
        # result.pdf elsewhere -- so this buys a uniform contract, not safety.
        dest = storage.source_pdf_path(job_id)
        shutil.copyfile(upload_path, str(dest))
        return str(dest)
    # image and docx never reach here: both are wrapped/converted to a PDF
    # BEFORE normalization in _run_normalize_phase, on their own branches.
    return None


def _try_docx_to_pdf(upload_path: str, job_id: str) -> str | None:
    """Convert a DOCX upload to source.pdf via LibreOffice, or None to fall
    back to V1's DOCX normalizer + blank-canvas render.

    Falling back rather than failing is deliberate: a missing LibreOffice (or a
    conversion that errors) should degrade DOCX to the V1 experience, not take
    the job down. When LibreOffice IS present, the DOCX goes fully in-place.
    """
    try:
        dest = storage.source_pdf_path(job_id)
        return source_pdf.convert_docx_to_pdf(
            upload_path, str(dest), job_id, soffice_cmd=settings.SOFFICE_CMD
        )
    except source_pdf.LibreOfficeUnavailable as exc:
        logger.warning(f"DOCX->PDF conversion unavailable ({exc}); using V1 DOCX render")
        return None
    except Exception as exc:  # never let an ingest converter crash the pipeline
        logger.warning(f"DOCX->PDF conversion errored ({exc}); using V1 DOCX render")
        return None


def _stamp_inplace_metadata(document: UDMDocument, source_pdf: str) -> None:
    """Mark a UDM for the edit-in-place renderer (V2 build step 2/5).

    Stamped at NORMALIZE time, before any later phase can move a block: the
    renderer redacts/covers `origin` (where the source text physically sat) and
    draws the translation there, so `origin` must be captured while it still
    equals `bbox`. Setting `source_pdf` is also the toggle the LAYOUT, RENDER
    and VALIDATE phases read to choose the in-place path over V1's.
    """
    document.source_pdf = source_pdf
    # is_scanned is set PER PAGE by the PDF router (the hybrid-page fix, build
    # step 5), so it must NOT be flattened to a document-level value here. An
    # image upload is wholly scanned by definition; its Textract normalizer
    # already stamps the flag, so forcing it here is belt-and-braces for any
    # other path that labels a document "image".
    force_scanned = document.source_type == "image"
    for page in document.pages:
        page.source_index = page.index
        if force_scanned:
            page.is_scanned = True
        for block in page.blocks:
            if block.origin is None:
                block.origin = block.bbox.model_copy(deep=True)
            # A figure/signature's original pixels/vectors are never redacted,
            # covered, or moved. Stamp `protected` authoritatively here (this is
            # Phase 2) so it is a real UDM property, not something the renderer
            # has to re-derive from block.type at draw time.
            block.protected = block.type in (BlockType.IMAGE, BlockType.SIGNATURE)


def _is_inplace(document: UDMDocument) -> bool:
    """True when this document goes through the edit-in-place renderer -- i.e.
    normalize stamped a source PDF onto it."""
    return bool(document.source_pdf)


def _run_identify_phase(session: Session, job_id: str) -> None:
    """Refine the upload-validation category ("pdf"/"image"/"docx") into a
    concrete source_type ("native_pdf"/"scanned_pdf"/"image"/"docx")."""
    job = job_service.get_job(session, job_id)
    upload_path = storage.uploaded_file_path(job_id, job.filename)
    source_type = identify(str(upload_path), category=job.source_type)
    job_service.set_source_type(session, job_id, source_type)


def _run_normalize_phase(session: Session, job_id: str) -> None:
    """Normalize the upload into a UDMDocument, persisted to disk as JSON
    so diagnosis/resume never requires re-running normalization.

    Every source_type now has a real normalizer (Milestone 3).
    Dispatches by looking up the normalizer functions as module globals
    (rather than a dict built once at import time) so each call picks
    up the current module-level binding -- this matters for tests that
    monkeypatch a normalizer to simulate a phase failure.
    """
    job = job_service.get_job(session, job_id)
    upload_path = str(storage.uploaded_file_path(job_id, job.filename))
    assets_dir = str(storage.assets_dir(job_id))

    # DOCX (V2): convert to PDF at ingest and normalize THAT as a native PDF, so
    # the in-place renderer edits the exact pages the UDM describes. python-docx
    # and LibreOffice paginate differently, so normalizing the .docx directly
    # would yield origins that do not line up with the converted PDF the
    # renderer edits. Falls back to V1's DOCX normalizer + blank-canvas render
    # when LibreOffice is unavailable.
    if job.source_type == "docx":
        converted_pdf = _try_docx_to_pdf(upload_path, job_id)
        if converted_pdf is not None:
            document = normalize_native_pdf(converted_pdf, job_id, assets_dir)
            language_gate.assert_document_supported(document)
            _stamp_inplace_metadata(document, converted_pdf)
            _save_udm(job_id, document)
            return

    # IMAGE (V2): wrap the upload into a one-page source.pdf FIRST, then
    # normalize THAT through Textract exactly like a one-page scanned PDF --
    # the wrapped page is what the in-place renderer will edit, so the UDM must
    # describe it, not the bare image. The language gate runs inside the
    # Textract normalizer (an inky page with no recognized words is an
    # unsupported script). V1's Tesseract image path has been retired to
    # legacy/ (only its page-geometry helper survives, in image_geometry.py,
    # which source_pdf.wrap_image_as_pdf reuses).
    if job.source_type == "image":
        wrapped_pdf = source_pdf.wrap_image_as_pdf(upload_path, str(storage.source_pdf_path(job_id)))
        document = normalize_textract_pdf(wrapped_pdf, job_id, assets_dir)
        document.source_type = "image"  # the honest label: the upload was an image
        _stamp_inplace_metadata(document, wrapped_pdf)
        _save_udm(job_id, document)
        return

    normalizer = _normalizer_for(job.source_type)
    if normalizer is None:
        return
    document = normalizer(upload_path, job_id, assets_dir)
    language_gate.assert_document_supported(document)
    inplace_source = _prepare_source_pdf(job.source_type, upload_path, job_id, document)
    if inplace_source is not None:
        _stamp_inplace_metadata(document, inplace_source)
    _save_udm(job_id, document)


def _normalizer_for(source_type: str) -> "Callable[[str, str, str], UDMDocument] | None":
    """The Phase 2 normalizer for a source type, looked up through module
    globals at call time so a test can monkeypatch a normalizer to simulate a
    phase failure (the dispatch below reads the CURRENT binding, not one frozen
    at import)."""
    return {
        # V2: every PDF -- native, scanned, or hybrid -- goes through the
        # per-page router (build steps 5+6), which classifies and probes each
        # page and sends only the scanned/complex ones to Textract. The V1
        # Tesseract stack (pdf_scanned.py, image.py) has been retired to
        # legacy/; image uploads are wrapped + Textract'd on their own branch of
        # _run_normalize_phase, and docx here is only the LibreOffice-missing
        # fallback.
        "native_pdf": normalize_pdf,
        "docx": normalize_docx,
        "scanned_pdf": normalize_pdf,
    }.get(source_type)


def _run_understanding_phase(session: Session, job_id: str) -> None:
    """Enrich the normalized UDM with language, corrected reading order,
    critical-block flags, and the logical section tree (Phase 3)."""
    document = _load_udm(job_id)
    understand(document)
    _save_udm(job_id, document)
    job_service.set_source_language(session, job_id, document.source_language)


def _run_planning_phase(session: Session, job_id: str) -> None:
    """Build the Phase 5 work plan (translation units, document type,
    formality) and extract the entities that must survive translation
    verbatim (Phase 4).

    Two artifacts come out of this: the plan itself (plan.json) and the
    UDM re-persisted with each block's `entities` now populated -- the
    planner attaches those to the blocks, so the UDM must be written back
    or the extraction work would be lost at the phase boundary.
    """
    document = _load_udm(job_id)
    # LLM document-type classification + NER (Section 7.1). Its type overrides
    # the keyword heuristic in planning; the entities are mirrored onto the Job
    # row for the UI. Never fatal -- a failure falls back to the heuristic.
    classification = classify_document_safe(document, _translation_backend())
    job = job_service.get_job(session, job_id)
    plan = plan_translation(
        document,
        document_type=classification.document_type.value,
        # NULL on rows that predate the column (additive migration) means "en".
        target_language=job.target_language or "en",
    )
    _save_udm(job_id, document)
    _save_plan(job_id, plan)
    job_service.set_classification(session, job_id, classification.document_type.value, classification.entities)


def _run_translating_phase(session: Session, job_id: str) -> None:
    """Translate every planned unit into the working UDM (Phase 5).

    The UDM is re-persisted after each unit completes, not just at the end
    of the phase: a job that dies on unit 8 of 12 keeps the seven units it
    already paid the provider for, and a re-run resumes at unit 8
    (Section 5.3).
    """
    document = _load_udm(job_id)
    plan = _load_plan(job_id)
    translate_document(
        document,
        plan,
        backend=_translation_backend(),
        checkpoint=lambda doc: _save_udm(job_id, doc),
    )
    _save_udm(job_id, document)


def _run_rendering_phase(session: Session, job_id: str) -> None:
    """Draw the laid-out UDM into the final PDF (Phase 7).

    This is the job's actual deliverable, so it is written to the same
    result path the download endpoint serves, and the Job row is pointed at
    it here rather than after the loop -- the path is a fact about the file
    this phase just wrote, not about the job eventually succeeding. A job
    that later fails VALIDATING still has its broken PDF on disk to be
    diagnosed from; it simply never reaches COMPLETED, and the download
    endpoint refuses anything that isn't COMPLETED.
    """
    document = _load_udm(job_id)
    result_path = storage.result_path(job_id)
    if _is_inplace(document):
        # Edit the original PDF in place; re-persist the UDM so the degraded/
        # fit_scale annotations the renderer stamped survive into VALIDATING
        # and are available for diagnosis.
        render_in_place(document, document.source_pdf, str(result_path))
        _save_udm(job_id, document)
    else:
        render(document, str(result_path))
    job_service.set_result_path(session, job_id, str(result_path))


def _run_validating_phase(session: Session, job_id: str) -> None:
    """Check the PDF that was actually produced against the UDM it claims to
    render (Phase 8).

    This is the gate that stops a broken document being handed to a user as
    though it were fine: a job that fails validation is NOT marked
    COMPLETED. The failure is re-raised as a PipelinePhaseError carrying the
    specific failed checks, so `run_pipeline` records it against the
    VALIDATING phase with a diagnosable message rather than a bare
    "something went wrong".

    `source_page_count` was stamped by Phase 6 before it added any pages,
    which is what lets the pagination check tell a genuine expansion from a
    layout bug that turned two pages into forty.
    """
    document = _load_udm(job_id)
    result_path = str(storage.result_path(job_id))

    if _is_inplace(document):
        # V1's validator assumes a blank-canvas render (drawn table grids,
        # re-emitted furniture, asset-embedded images, exact page count) and
        # would fail good in-place output. The in-place gate instead asserts
        # the thing that actually matters here -- that redaction destroyed no
        # artwork -- as its one fatal check.
        report = verify_inplace(document, document.source_pdf, result_path)
        if not report.passed:
            for issue in report.issues:
                logger.bind(job_id=job_id).error(f"validation failed: {issue}")
            raise PipelinePhaseError(JobStatus.VALIDATING.value, report.summary())
        return

    try:
        validate(document, result_path, source_page_count=document.source_page_count)
    except ValidationFailedError as exc:
        for issue in exc.report.issues:
            logger.bind(job_id=job_id).error(f"validation failed: {issue}")
        raise PipelinePhaseError(JobStatus.VALIDATING.value, exc.report.summary()) from exc


def _run_layout_phase(session: Session, job_id: str) -> None:
    """Re-lay-out the translated UDM: fit expanded text, reflow, and grow
    the page count where it must (Phase 6). After this phase every block's
    bbox is final, so Phase 7 draws at absolute coordinates and makes no
    layout decisions of its own.

    The in-place path SKIPS V1's layout entirely: its flow/repaginate model
    moves blocks between pages and appends pages, which is precisely what
    breaks edit-in-place (a moved block leaves a redacted hole and divorces a
    form value from the ruling line it sat on). The in-place renderer does its
    own fit-in-place layout (extend into whitespace -> font scale ->
    continuation pages). We still stamp source_page_count here, because Phase 6
    is where V1 records it and the validator downstream expects it.
    """
    document = _load_udm(job_id)
    if _is_inplace(document):
        document.source_page_count = len(document.pages)
        _save_udm(job_id, document)
        return
    _save_udm(job_id, adapt_layout(document))


_PHASES: list[tuple[JobStatus, Callable[[Session, str], None]]] = [
    (JobStatus.IDENTIFYING, _run_identify_phase),
    (JobStatus.NORMALIZING, _run_normalize_phase),
    (JobStatus.UNDERSTANDING, _run_understanding_phase),
    (JobStatus.PLANNING, _run_planning_phase),
    (JobStatus.TRANSLATING, _run_translating_phase),
    (JobStatus.LAYOUT, _run_layout_phase),
    (JobStatus.RENDERING, _run_rendering_phase),
    (JobStatus.VALIDATING, _run_validating_phase),
]


# Bounds how many pipelines run at once (Section 7.2). A bulk upload queues one
# BackgroundTask per file; without this a large batch would start them all --
# each doing serial Textract calls and CPU-bound rendering against a
# write-serialized SQLite -- and swamp the process. Created once at import.
_job_semaphore = threading.Semaphore(settings.MAX_CONCURRENT_JOBS)


def run_pipeline(job_id: str) -> None:
    """Advance `job_id` through every phase to COMPLETED, or to FAILED on error.

    Runs under a process-wide concurrency semaphore so a bulk upload cannot start
    more pipelines at once than MAX_CONCURRENT_JOBS."""
    with _job_semaphore:
        log = logger.bind(job_id=job_id)
        with Session(db.engine) as session:
            current_phase = JobStatus.QUEUED.value
            try:
                for status, phase_fn in _PHASES:
                    current_phase = status.value
                    log.info(f"entering phase {current_phase}")
                    phase_fn(session, job_id)
                    job_service.advance_status(session, job_id, status)

                job_service.advance_status(session, job_id, JobStatus.COMPLETED)
                log.info("pipeline completed")
            except Exception as exc:
                log.exception("pipeline failed")
                job_service.mark_failed(session, job_id, str(exc), error_phase=current_phase)
