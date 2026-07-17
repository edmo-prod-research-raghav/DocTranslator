"""Unit tests for the pipeline orchestrator (Phase 9 wiring).

Exercises app.pipeline.orchestrator.run_pipeline directly -- independent
of the API layer -- against an isolated in-memory DB engine and a
temp storage directory, proving the IDENTIFYING phase's wiring to
app.pipeline.identify, the NORMALIZING phase's wiring to every Phase 2
normalizer (pdf_native, docx, pdf_scanned, image -- Milestone 3
complete), the UNDERSTANDING phase's wiring to app.pipeline.understanding
(Phase 3), and the FAILED path on bad input at each of those phases.
"""

import io
import json

import fitz
import pytest
from docx import Document
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from sqlmodel import Session, SQLModel, create_engine
from sqlmodel.pool import StaticPool

from app.core import db
from app.core.config import settings
from app.models.job import JobStatus
from app.pipeline import orchestrator
from app.pipeline.orchestrator import run_pipeline
from app.services import job_service, storage
from tests.fakes import EchoBackend


@pytest.fixture
def orchestrator_env(tmp_path, monkeypatch):
    test_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    SQLModel.metadata.create_all(test_engine)
    monkeypatch.setattr(db, "engine", test_engine)
    monkeypatch.setattr(settings, "STORAGE_DIR", str(tmp_path))

    # Phase 5 is the only phase that would reach the network. Swap the LLM
    # backend for an echo double: the real translation logic (masking,
    # validation, glossary, checkpointing) still runs, but no test calls a
    # paid API or depends on a key being present.
    backend = EchoBackend()
    monkeypatch.setattr(orchestrator, "_translation_backend", lambda: backend)
    return test_engine


def _native_pdf_bytes() -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    text = c.beginText(72, 720)
    text.setFont("Helvetica", 11)
    for i in range(20):
        text.textLine(f"Line {i}: certificate body text for line number {i}.")
    c.drawText(text)
    c.showPage()
    c.save()
    return buf.getvalue()


def _scanned_pdf_bytes() -> bytes:
    """A blank scanned page: no text at all -- valid input, just no
    OCR-legible content, used for the "does it complete" test."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.rect(0, 0, letter[0], letter[1], fill=1)
    c.showPage()
    c.save()
    return buf.getvalue()


def _render_page_to_png_bytes(build_canvas, dpi=200) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    build_canvas(c)
    c.showPage()
    c.save()
    doc = fitz.open(stream=buf.getvalue(), filetype="pdf")
    pix = doc[0].get_pixmap(dpi=dpi)
    return pix.tobytes("png")


def _heading_and_paragraph_canvas(c) -> None:
    c.setFont("Helvetica-Bold", 22)
    c.drawString(72, 720, "Certificate of Completion")
    text = c.beginText(72, 670)
    text.setFont("Helvetica", 13)
    for i in range(6):
        text.textLine(f"This is body paragraph line {i} of a scanned certificate document.")
    c.drawText(text)


def _scanned_pdf_with_text_bytes() -> bytes:
    """A genuine scanned (image-only, zero extractable text) PDF page
    whose baked-in pixels are still OCR-legible -- real vector text
    rendered via reportlab, rasterized through PyMuPDF, then
    re-embedded as a full-page image with no PDF text layer."""
    png_bytes = _render_page_to_png_bytes(_heading_and_paragraph_canvas)
    img_doc = fitz.open("png", png_bytes)
    pdf_bytes = img_doc.convert_to_pdf()
    out = fitz.open()
    out.insert_pdf(fitz.open("pdf", pdf_bytes))
    return out.tobytes()


def _image_bytes() -> bytes:
    png_bytes = _render_page_to_png_bytes(_heading_and_paragraph_canvas)
    return png_bytes


def _make_job(filename: str, source_type: str, content: bytes):
    with Session(db.engine) as session:
        job = job_service.create_job(session, filename=filename, source_type=source_type)
        upload_path = storage.uploaded_file_path(job.id, filename)
        upload_path.write_bytes(content)
        return job.id


def _get_job(job_id: str):
    with Session(db.engine) as session:
        return job_service.get_job(session, job_id)


def test_native_pdf_completes_with_refined_source_type(orchestrator_env):
    job_id = _make_job("sample.pdf", "pdf", _native_pdf_bytes())

    run_pipeline(job_id)

    job = _get_job(job_id)
    assert job.status == JobStatus.COMPLETED
    assert job.source_type == "native_pdf"
    assert job.result_path is not None


def test_native_pdf_normalization_persists_udm_json(orchestrator_env):
    job_id = _make_job("sample.pdf", "pdf", _native_pdf_bytes())

    run_pipeline(job_id)

    job = _get_job(job_id)
    assert job.status == JobStatus.COMPLETED

    udm_file = storage.udm_path(job_id)
    assert udm_file.exists()
    data = json.loads(udm_file.read_text())
    assert data["doc_id"] == job_id
    assert data["source_type"] == "native_pdf"
    assert len(data["pages"]) == 1
    assert len(data["pages"][0]["blocks"]) > 0


def test_normalization_failure_fails_cleanly_at_normalizing_phase(orchestrator_env, monkeypatch):
    job_id = _make_job("sample.pdf", "pdf", _native_pdf_bytes())

    def _boom(*args, **kwargs):
        raise RuntimeError("normalization exploded")

    monkeypatch.setattr(orchestrator, "normalize_native_pdf", _boom)

    run_pipeline(job_id)  # must not raise -- failures are caught and recorded on the job

    job = _get_job(job_id)
    assert job.status == JobStatus.FAILED
    assert job.error_phase == JobStatus.NORMALIZING.value
    assert "normalization exploded" in job.error_message


def test_scanned_pdf_completes_with_refined_source_type(orchestrator_env):
    job_id = _make_job("scan.pdf", "pdf", _scanned_pdf_bytes())

    run_pipeline(job_id)

    job = _get_job(job_id)
    assert job.status == JobStatus.COMPLETED
    assert job.source_type == "scanned_pdf"


def test_scanned_pdf_normalization_persists_udm_json(orchestrator_env):
    job_id = _make_job("cert.pdf", "pdf", _scanned_pdf_with_text_bytes())

    run_pipeline(job_id)

    job = _get_job(job_id)
    assert job.status == JobStatus.COMPLETED
    assert job.source_type == "scanned_pdf"

    udm_file = storage.udm_path(job_id)
    assert udm_file.exists()
    data = json.loads(udm_file.read_text())
    assert data["doc_id"] == job_id
    assert data["source_type"] == "scanned_pdf"
    assert len(data["pages"][0]["blocks"]) > 0


def test_scanned_pdf_normalization_failure_fails_cleanly_at_normalizing_phase(orchestrator_env, monkeypatch):
    job_id = _make_job("scan.pdf", "pdf", _scanned_pdf_bytes())

    def _boom(*args, **kwargs):
        raise RuntimeError("scanned pdf normalization exploded")

    monkeypatch.setattr(orchestrator, "normalize_scanned_pdf", _boom)

    run_pipeline(job_id)  # must not raise -- failures are caught and recorded on the job

    job = _get_job(job_id)
    assert job.status == JobStatus.FAILED
    assert job.error_phase == JobStatus.NORMALIZING.value
    assert "scanned pdf normalization exploded" in job.error_message


def test_image_completes_and_persists_udm_json(orchestrator_env):
    job_id = _make_job("scan.png", "image", _image_bytes())

    run_pipeline(job_id)

    job = _get_job(job_id)
    assert job.status == JobStatus.COMPLETED
    assert job.source_type == "image"

    udm_file = storage.udm_path(job_id)
    assert udm_file.exists()
    data = json.loads(udm_file.read_text())
    assert data["doc_id"] == job_id
    assert data["source_type"] == "image"
    assert len(data["pages"][0]["blocks"]) > 0


def test_image_normalization_failure_fails_cleanly_at_normalizing_phase(orchestrator_env, monkeypatch):
    job_id = _make_job("scan.png", "image", _image_bytes())

    def _boom(*args, **kwargs):
        raise RuntimeError("image normalization exploded")

    monkeypatch.setattr(orchestrator, "normalize_image", _boom)

    run_pipeline(job_id)  # must not raise -- failures are caught and recorded on the job

    job = _get_job(job_id)
    assert job.status == JobStatus.FAILED
    assert job.error_phase == JobStatus.NORMALIZING.value
    assert "image normalization exploded" in job.error_message


def test_docx_category_passes_through_unchanged(orchestrator_env):
    """docx isn't refined by identify() (it's already a concrete
    source_type), but Milestone 3 wiring means NORMALIZING now actually
    runs real normalization for it."""
    buf = io.BytesIO()
    doc = Document()
    doc.add_paragraph("Body text.")
    doc.save(buf)
    job_id = _make_job("letter.docx", "docx", buf.getvalue())

    run_pipeline(job_id)

    job = _get_job(job_id)
    assert job.status == JobStatus.COMPLETED
    assert job.source_type == "docx"


def test_docx_normalization_persists_udm_json(orchestrator_env):
    buf = io.BytesIO()
    doc = Document()
    doc.add_heading("Title", level=1)
    doc.add_paragraph("Body paragraph text.")
    doc.save(buf)
    job_id = _make_job("letter.docx", "docx", buf.getvalue())

    run_pipeline(job_id)

    job = _get_job(job_id)
    assert job.status == JobStatus.COMPLETED

    udm_file = storage.udm_path(job_id)
    assert udm_file.exists()
    data = json.loads(udm_file.read_text())
    assert data["doc_id"] == job_id
    assert data["source_type"] == "docx"
    assert len(data["pages"][0]["blocks"]) > 0


def test_docx_normalization_failure_fails_cleanly_at_normalizing_phase(orchestrator_env, monkeypatch):
    buf = io.BytesIO()
    Document().save(buf)
    job_id = _make_job("letter.docx", "docx", buf.getvalue())

    def _boom(*args, **kwargs):
        raise RuntimeError("docx normalization exploded")

    monkeypatch.setattr(orchestrator, "normalize_docx", _boom)

    run_pipeline(job_id)  # must not raise -- failures are caught and recorded on the job

    job = _get_job(job_id)
    assert job.status == JobStatus.FAILED
    assert job.error_phase == JobStatus.NORMALIZING.value
    assert "docx normalization exploded" in job.error_message


def test_corrupt_pdf_fails_cleanly_during_identifying(orchestrator_env):
    job_id = _make_job("corrupt.pdf", "pdf", b"%PDF-1.4 not a real pdf structure")

    run_pipeline(job_id)  # must not raise -- failures are caught and recorded on the job

    job = _get_job(job_id)
    assert job.status == JobStatus.FAILED
    assert job.error_phase == JobStatus.IDENTIFYING.value
    assert job.error_message


# --- UNDERSTANDING phase (Phase 3) wiring --------------------------------


def _structured_docx_bytes() -> bytes:
    buf = io.BytesIO()
    doc = Document()
    doc.add_heading("Chapter One", level=1)
    doc.add_paragraph("This is a clear English paragraph introducing the first chapter.")
    doc.add_heading("Section One Point One", level=2)
    doc.add_paragraph("This nested subsection also contains plain English prose text.")
    doc.add_heading("Chapter Two", level=1)
    doc.add_paragraph("The second chapter contains further English body text here.")
    doc.save(buf)
    return buf.getvalue()


def test_understanding_enriches_persisted_udm_with_sections_and_language(orchestrator_env):
    """The UNDERSTANDING phase must read the UDM the NORMALIZING phase
    wrote, enrich it, and persist the enriched version back."""
    job_id = _make_job("structured.docx", "docx", _structured_docx_bytes())

    run_pipeline(job_id)

    job = _get_job(job_id)
    assert job.status == JobStatus.COMPLETED

    data = json.loads(storage.udm_path(job_id).read_text())
    assert data["source_language"] == "en"

    sections = data["sections"]
    assert [s["title"] for s in sections] == ["Chapter One", "Chapter Two"]
    assert [s["title"] for s in sections[0]["subsections"]] == ["Section One Point One"]


def test_understanding_enforces_critical_flags_on_persisted_udm(orchestrator_env):
    buf = io.BytesIO()
    doc = Document()
    doc.add_paragraph("Intro paragraph.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Subject"
    table.cell(0, 1).text = "Grade"
    doc.save(buf)
    job_id = _make_job("table.docx", "docx", buf.getvalue())

    run_pipeline(job_id)

    data = json.loads(storage.udm_path(job_id).read_text())
    table_blocks = [b for p in data["pages"] for b in p["blocks"] if b["type"] == "table"]
    assert len(table_blocks) == 1
    assert table_blocks[0]["is_critical"] is True


def test_understanding_failure_fails_cleanly_at_understanding_phase(orchestrator_env, monkeypatch):
    job_id = _make_job("letter.docx", "docx", _structured_docx_bytes())

    def _boom(*args, **kwargs):
        raise RuntimeError("understanding exploded")

    monkeypatch.setattr(orchestrator, "understand", _boom)

    run_pipeline(job_id)  # must not raise -- failures are caught and recorded on the job

    job = _get_job(job_id)
    assert job.status == JobStatus.FAILED
    assert job.error_phase == JobStatus.UNDERSTANDING.value
    assert "understanding exploded" in job.error_message
    # The Phase 2 UDM is retained on disk for diagnosis (Section 5.3).
    assert storage.udm_path(job_id).exists()


# --- PLANNING phase (Phase 4) wiring -------------------------------------


def _certificate_docx_bytes() -> bytes:
    buf = io.BytesIO()
    doc = Document()
    doc.add_heading("Certificate of Completion", level=1)
    doc.add_paragraph("This certifies that Student Ana Lima completed the course on 2024-06-01.")
    doc.add_paragraph("Verify this certificate at https://verify.example.edu/ac-1029.")
    doc.save(buf)
    return buf.getvalue()


def test_planning_persists_a_translation_plan(orchestrator_env):
    job_id = _make_job("certificate.docx", "docx", _certificate_docx_bytes())

    run_pipeline(job_id)

    assert _get_job(job_id).status == JobStatus.COMPLETED

    plan = json.loads(storage.plan_path(job_id).read_text())
    assert plan["doc_id"] == job_id
    assert plan["source_language"] == "en"
    assert plan["target_language"] == "en"
    assert plan["document_type"] == "certificate"
    assert plan["formality"] == "formal"
    assert plan["units"]

    # Every unit references real UDM block ids and stays under budget.
    udm = json.loads(storage.udm_path(job_id).read_text())
    block_ids = {b["id"] for p in udm["pages"] for b in p["blocks"]}
    for unit in plan["units"]:
        assert set(unit["block_ids"]) <= block_ids
        assert unit["estimated_tokens"] <= plan["token_budget"]


def test_planning_persists_extracted_entities_back_onto_the_udm(orchestrator_env):
    """The planner attaches entities to blocks, so the PLANNING phase must
    re-persist the UDM -- otherwise the extraction is lost at the phase
    boundary and Phase 5 has nothing to protect."""
    job_id = _make_job("certificate.docx", "docx", _certificate_docx_bytes())

    run_pipeline(job_id)

    udm = json.loads(storage.udm_path(job_id).read_text())
    entities = [e for p in udm["pages"] for b in p["blocks"] for e in b["entities"]]
    by_type = {(e["type"], e["original_value"]) for e in entities}

    assert ("DATE", "2024-06-01") in by_type
    assert ("URL", "https://verify.example.edu/ac-1029") in by_type
    assert ("NAME", "Ana Lima") in by_type

    # Dates/URLs are hidden from the LLM; a regex-guessed name is not.
    verbatim = {e["type"]: e["preserve_verbatim"] for e in entities}
    assert verbatim["DATE"] is True
    assert verbatim["URL"] is True
    assert verbatim["NAME"] is False


def test_translating_writes_translations_into_the_persisted_udm(orchestrator_env):
    job_id = _make_job("certificate.docx", "docx", _certificate_docx_bytes())

    run_pipeline(job_id)

    assert _get_job(job_id).status == JobStatus.COMPLETED

    udm = json.loads(storage.udm_path(job_id).read_text())
    blocks = [b for p in udm["pages"] for b in p["blocks"]]
    translatable = [b for b in blocks if b["type"] not in ("image", "signature")]

    # 100% block coverage: every planned block came back translated.
    assert translatable
    assert all(b["translated_text"] for b in translatable)
    assert all(b["translated_text"].startswith("[EN] ") for b in translatable)

    # Protected entities survived the round trip untouched, and no
    # placeholder token leaked into the final document.
    body = next(b for b in translatable if b["type"] == "paragraph" and "2024-06-01" in (b["text"] or ""))
    assert "2024-06-01" in body["translated_text"]
    assert "__ENTITY_" not in body["translated_text"]


def test_translating_checkpoints_the_udm_after_each_unit(orchestrator_env, monkeypatch):
    """A crash mid-document must not throw away units already paid for:
    the UDM on disk carries unit 1's translation even though unit 2 blew
    up before the phase could finish."""
    job_id = _make_job("certificate.docx", "docx", _certificate_docx_bytes())

    real_backend = EchoBackend()
    calls = {"n": 0}

    class FailsOnSecondUnit(EchoBackend):
        def complete(self, messages, response_model):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("the model exploded on unit 2")
            return real_backend.complete(messages, response_model)

    monkeypatch.setattr(orchestrator, "_translation_backend", lambda: FailsOnSecondUnit())
    # Force multiple units so there is a checkpoint boundary to observe.
    monkeypatch.setattr(settings, "TRANSLATION_TOKEN_BUDGET", 30)

    run_pipeline(job_id)

    job = _get_job(job_id)
    assert job.status == JobStatus.FAILED
    assert job.error_phase == JobStatus.TRANSLATING.value

    udm = json.loads(storage.udm_path(job_id).read_text())
    translated = [b for p in udm["pages"] for b in p["blocks"] if b["translated_text"]]
    assert translated, "unit 1's translation should have been checkpointed before unit 2 failed"


def test_translation_resumes_from_the_first_untranslated_unit(orchestrator_env, monkeypatch):
    """Re-running a job whose UDM already carries some translations must
    only send the units that are still missing -- not re-bill the rest."""
    job_id = _make_job("certificate.docx", "docx", _certificate_docx_bytes())
    monkeypatch.setattr(settings, "TRANSLATION_TOKEN_BUDGET", 30)

    run_pipeline(job_id)
    assert _get_job(job_id).status == JobStatus.COMPLETED

    # Everything is translated now. Re-running the TRANSLATING phase alone
    # must make zero calls, because every unit is already done.
    backend = EchoBackend()
    monkeypatch.setattr(orchestrator, "_translation_backend", lambda: backend)

    with Session(db.engine) as session:
        orchestrator._run_translating_phase(session, job_id)

    assert backend.calls == []


def test_planning_failure_fails_cleanly_at_planning_phase(orchestrator_env, monkeypatch):
    job_id = _make_job("certificate.docx", "docx", _certificate_docx_bytes())

    def _boom(*args, **kwargs):
        raise RuntimeError("planning exploded")

    monkeypatch.setattr(orchestrator, "plan_translation", _boom)

    run_pipeline(job_id)  # must not raise

    job = _get_job(job_id)
    assert job.status == JobStatus.FAILED
    assert job.error_phase == JobStatus.PLANNING.value
    assert "planning exploded" in job.error_message
    # The Phase 3 UDM survives for diagnosis; no half-written plan is left behind.
    assert storage.udm_path(job_id).exists()
    assert not storage.plan_path(job_id).exists()


def test_layout_finalizes_every_bbox_in_the_persisted_udm(orchestrator_env):
    """After LAYOUT, every block's bbox is final and inside its page --
    Phase 7 draws at absolute coordinates and decides nothing."""
    job_id = _make_job("certificate.docx", "docx", _certificate_docx_bytes())

    run_pipeline(job_id)

    assert _get_job(job_id).status == JobStatus.COMPLETED

    udm = json.loads(storage.udm_path(job_id).read_text())
    for page in udm["pages"]:
        for block in page["blocks"]:
            assert block["bbox"]["page_index"] == page["index"]
            assert 0 <= block["bbox"]["y0"] < block["bbox"]["y1"] <= page["height"]
            assert block["bbox"]["x0"] < block["bbox"]["x1"]
            # Phase 6 records the leading it chose; Phase 7 must not re-derive it.
            if block["typography"]:
                assert block["typography"]["leading"] > 0


def test_rendering_produces_the_final_pdf_the_download_endpoint_serves(orchestrator_env):
    job_id = _make_job("certificate.docx", "docx", _certificate_docx_bytes())

    run_pipeline(job_id)

    job = _get_job(job_id)
    assert job.status == JobStatus.COMPLETED
    assert job.result_path == str(storage.result_path(job_id))

    result = storage.result_path(job_id)
    assert result.is_file()
    assert result.read_bytes().startswith(b"%PDF")

    with fitz.open(str(result)) as pdf:
        assert pdf.page_count >= 1
        text = "".join(page.get_text() for page in pdf)
        # The translated text is what got drawn, and the entity survived
        # all the way from Phase 4 through to the rendered page.
        assert "[EN]" in text
        assert "2024-06-01" in text
        # Real font programs are embedded -- not base-14 stand-ins.
        assert any("Noto" in font[3] for font in pdf[0].get_fonts())


def test_non_latin_document_survives_the_udm_round_trip(orchestrator_env):
    """The working UDM holds text in its ORIGINAL script. Persisting it with
    the platform's default encoding (cp1252 on Windows) mangles accents and
    raises UnicodeEncodeError outright on Cyrillic or CJK -- so a Russian
    document used to fail at NORMALIZING for reasons having nothing to do with
    the document."""
    # Cyrillic and accented Latin only: the bundled Noto faces cover these.
    # (CJK is deliberately not exercised here -- no CJK font is bundled, so
    # Phase 8 would rightly reject the render for undrawable glyphs, which is
    # a font-coverage limitation and has nothing to do with file encoding.)
    buf = io.BytesIO()
    doc = Document()
    doc.add_heading("Сертификат о завершении", level=1)
    doc.add_paragraph("Настоящим удостоверяется, что студент завершил программу обучения.")
    doc.add_paragraph("Émitido en Málaga con distinción académica.")
    doc.save(buf)
    job_id = _make_job("cyrillic.docx", "docx", buf.getvalue())

    run_pipeline(job_id)

    job = _get_job(job_id)
    assert job.status == JobStatus.COMPLETED, job.error_message

    # The original script survived the write/read round trip intact.
    udm = json.loads(storage.udm_path(job_id).read_text(encoding="utf-8"))
    text = " ".join(b["text"] or "" for p in udm["pages"] for b in p["blocks"])
    assert "Сертификат о завершении" in text


def test_validating_passes_a_real_rendered_document(orchestrator_env):
    """The full pipeline, end to end: the PDF it produced satisfies every
    Phase 8 check against the UDM it was rendered from."""
    job_id = _make_job("certificate.docx", "docx", _certificate_docx_bytes())

    run_pipeline(job_id)

    job = _get_job(job_id)
    assert job.status == JobStatus.COMPLETED
    assert job.error_message is None


def test_layout_stamps_the_source_page_count_before_adding_pages(orchestrator_env):
    job_id = _make_job("certificate.docx", "docx", _certificate_docx_bytes())

    run_pipeline(job_id)

    udm = json.loads(storage.udm_path(job_id).read_text())
    # Phase 8's runaway-pagination check depends on this being the PRE-layout
    # count -- the last moment it is knowable.
    assert udm["source_page_count"] == 1


def test_broken_pdf_is_not_marked_completed(orchestrator_env, monkeypatch):
    """The whole point of Phase 8: a document that does not render faithfully
    must never be handed to a user as though it were fine."""
    job_id = _make_job("certificate.docx", "docx", _certificate_docx_bytes())

    def _render_a_blank_pdf(document, output_path):
        # A structurally valid PDF that contains none of the document.
        blank = fitz.open()
        blank.new_page(width=612, height=792)
        blank.save(str(output_path))
        blank.close()
        return str(output_path)

    monkeypatch.setattr(orchestrator, "render", _render_a_blank_pdf)

    run_pipeline(job_id)  # must not raise

    job = _get_job(job_id)
    assert job.status == JobStatus.FAILED
    assert job.error_phase == JobStatus.VALIDATING.value
    # The message names the checks that failed, so the failure is diagnosable.
    assert "text_present" in job.error_message
    assert "validation checks failed" in job.error_message

    # The broken PDF is retained on disk for diagnosis...
    assert storage.result_path(job_id).is_file()
    # ...but the job never reached COMPLETED, so it cannot be downloaded.
    assert job.status != JobStatus.COMPLETED


def test_validation_failure_fails_cleanly_at_validating_phase(orchestrator_env, monkeypatch):
    job_id = _make_job("certificate.docx", "docx", _certificate_docx_bytes())

    def _boom(*args, **kwargs):
        raise RuntimeError("validator exploded")

    monkeypatch.setattr(orchestrator, "validate", _boom)

    run_pipeline(job_id)  # must not raise

    job = _get_job(job_id)
    assert job.status == JobStatus.FAILED
    assert job.error_phase == JobStatus.VALIDATING.value
    assert "validator exploded" in job.error_message


def test_rendering_failure_fails_cleanly_at_rendering_phase(orchestrator_env, monkeypatch):
    job_id = _make_job("certificate.docx", "docx", _certificate_docx_bytes())

    def _boom(*args, **kwargs):
        raise RuntimeError("render exploded")

    monkeypatch.setattr(orchestrator, "render", _boom)

    run_pipeline(job_id)  # must not raise

    job = _get_job(job_id)
    assert job.status == JobStatus.FAILED
    assert job.error_phase == JobStatus.RENDERING.value
    assert "render exploded" in job.error_message
    # A failed job must not advertise a downloadable result.
    assert job.result_path is None


def test_layout_failure_fails_cleanly_at_layout_phase(orchestrator_env, monkeypatch):
    job_id = _make_job("certificate.docx", "docx", _certificate_docx_bytes())

    def _boom(*args, **kwargs):
        raise RuntimeError("layout exploded")

    monkeypatch.setattr(orchestrator, "adapt_layout", _boom)

    run_pipeline(job_id)  # must not raise

    job = _get_job(job_id)
    assert job.status == JobStatus.FAILED
    assert job.error_phase == JobStatus.LAYOUT.value
    assert "layout exploded" in job.error_message
    # The translated UDM survives, so a re-run doesn't re-pay the LLM provider.
    udm = json.loads(storage.udm_path(job_id).read_text())
    assert any(b["translated_text"] for p in udm["pages"] for b in p["blocks"])


def test_translation_failure_fails_cleanly_at_translating_phase(orchestrator_env, monkeypatch):
    job_id = _make_job("certificate.docx", "docx", _certificate_docx_bytes())

    class Exploding(EchoBackend):
        def complete(self, messages, response_model):
            raise RuntimeError("the provider is down")

    monkeypatch.setattr(orchestrator, "_translation_backend", lambda: Exploding())

    run_pipeline(job_id)  # must not raise

    job = _get_job(job_id)
    assert job.status == JobStatus.FAILED
    assert job.error_phase == JobStatus.TRANSLATING.value
    assert "the provider is down" in job.error_message
    # The Phase 4 artifacts survive, so a re-run resumes rather than restarts.
    assert storage.udm_path(job_id).exists()
    assert storage.plan_path(job_id).exists()
