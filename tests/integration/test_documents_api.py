"""End-to-end integration test for the document job API.

Exercises upload -> status -> download -> delete against the real
FastAPI app. As of Milestone 3, every source_type (native_pdf, docx,
scanned_pdf, image) has a real Phase 2 normalizer wired into the
orchestrator, so these tests also assert a real UDMDocument gets
persisted. The DB engine and storage directory are swapped for isolated
test doubles so this never touches the real docflow.db or storage/
directory.
"""

import io
import json

import pytest
from fastapi.testclient import TestClient
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from sqlmodel import SQLModel, create_engine
from sqlmodel.pool import StaticPool

from app.core import db
from app.core.config import settings
from app.main import app
from app.pipeline import orchestrator
from app.services import storage
from tests.fakes import EchoBackend

PNG_BYTES = bytes.fromhex("89504e470d0a1a0a") + b"\x00" * 20


def _native_pdf_bytes() -> bytes:
    """A real, structurally valid PDF with extractable body text."""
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
    """A real, structurally valid PDF with a full-page image and no text."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.rect(0, 0, letter[0], letter[1], fill=1)
    c.showPage()
    c.save()
    return buf.getvalue()


def _ocr_legible_png_bytes() -> bytes:
    """A real, decodable PNG with genuine (rasterized, OCR-legible) text
    -- unlike PNG_BYTES below, which is just enough magic-byte header
    for upload validation and is never actually decoded as an image."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.setFont("Helvetica-Bold", 22)
    c.drawString(72, 720, "Certificate of Completion")
    text = c.beginText(72, 670)
    text.setFont("Helvetica", 13)
    for i in range(6):
        text.textLine(f"This is body paragraph line {i} of a scanned certificate document.")
    c.drawText(text)
    c.showPage()
    c.save()
    import fitz

    doc = fitz.open(stream=buf.getvalue(), filetype="pdf")
    return doc[0].get_pixmap(dpi=200).tobytes("png")


NATIVE_PDF_BYTES = _native_pdf_bytes()
SCANNED_PDF_BYTES = _scanned_pdf_bytes()
OCR_LEGIBLE_PNG_BYTES = _ocr_legible_png_bytes()


@pytest.fixture
def client(tmp_path, monkeypatch):
    test_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    SQLModel.metadata.create_all(test_engine)
    monkeypatch.setattr(db, "engine", test_engine)
    monkeypatch.setattr(settings, "STORAGE_DIR", str(tmp_path))
    # Never call the real LLM API from a test -- see tests/fakes.py.
    monkeypatch.setattr(orchestrator, "_translation_backend", lambda: EchoBackend())

    with TestClient(app) as test_client:
        # The API now sits behind a login gate. The demo user is seeded at
        # startup (lifespan) against this test engine; log in for REAL so the
        # session cookie persists on the client and exercises the actual gate.
        test_client.post(
            "/api/v1/auth/login",
            data={"username": settings.DEMO_USERNAME, "password": settings.DEMO_PASSWORD},
        )
        yield test_client


def _upload(client, filename="sample.pdf", content=NATIVE_PDF_BYTES, content_type="application/pdf"):
    return client.post(
        "/api/v1/documents",
        files={"file": (filename, io.BytesIO(content), content_type)},
    )


def test_upload_returns_job_id_and_valid_status(client):
    response = _upload(client)

    assert response.status_code == 202
    body = response.json()
    assert "job_id" in body
    assert body["status"] in {
        "QUEUED", "IDENTIFYING", "NORMALIZING", "UNDERSTANDING", "PLANNING",
        "TRANSLATING", "LAYOUT", "RENDERING", "VALIDATING", "COMPLETED",
    }


def test_full_lifecycle_reaches_completed_and_downloads(client):
    job_id = _upload(client).json()["job_id"]

    status_response = client.get(f"/api/v1/documents/{job_id}")
    assert status_response.status_code == 200
    body = status_response.json()
    assert body["job_id"] == job_id
    assert body["status"] == "COMPLETED"
    assert body["source_type"] == "native_pdf"
    assert body["error_message"] is None

    udm_file = storage.udm_path(job_id)
    assert udm_file.exists()
    udm_data = json.loads(udm_file.read_text())
    assert udm_data["doc_id"] == job_id
    assert udm_data["source_type"] == "native_pdf"
    assert len(udm_data["pages"][0]["blocks"]) > 0

    # The download is now the real Phase 7 PDF, not a placeholder: a valid
    # PDF whose text is the translated body.
    download = client.get(f"/api/v1/documents/{job_id}/download")
    assert download.status_code == 200
    assert download.content.startswith(b"%PDF")

    import fitz

    with fitz.open(stream=download.content, filetype="pdf") as pdf:
        assert pdf.page_count >= 1
        assert "[EN]" in pdf[0].get_text()  # the EchoBackend's translation marker

    delete_response = client.delete(f"/api/v1/documents/{job_id}")
    assert delete_response.status_code == 204
    assert not udm_file.exists()

    missing_status = client.get(f"/api/v1/documents/{job_id}")
    assert missing_status.status_code == 404


def test_scanned_pdf_is_refined_to_scanned_pdf_source_type(client):
    """Phase 1 identification must run for real during the pipeline,
    refining the generic "pdf" upload category into "scanned_pdf" for
    an image-only PDF with no extractable text."""
    response = _upload(client, filename="scan.pdf", content=SCANNED_PDF_BYTES)
    job_id = response.json()["job_id"]

    status = client.get(f"/api/v1/documents/{job_id}")
    body = status.json()
    assert body["status"] == "COMPLETED"
    assert body["source_type"] == "scanned_pdf"

    udm_file = storage.udm_path(job_id)
    assert udm_file.exists()
    udm_data = json.loads(udm_file.read_text())
    assert udm_data["source_type"] == "scanned_pdf"


def test_corrupt_pdf_fails_cleanly_at_identifying_phase(client):
    """Section 5.6: a corrupt PDF must FAIL cleanly with a clear error,
    not crash the worker. This file passes upload validation (real
    %PDF magic bytes) but has no valid internal structure, so it can
    only be caught once Phase 1 actually opens it."""
    response = _upload(client, filename="corrupt.pdf", content=b"%PDF-1.4 not a real pdf structure")
    job_id = response.json()["job_id"]

    status = client.get(f"/api/v1/documents/{job_id}")
    body = status.json()
    assert body["status"] == "FAILED"
    assert body["error_phase"] == "IDENTIFYING"
    assert body["error_message"]


def test_status_for_unknown_job_returns_404(client):
    response = client.get("/api/v1/documents/does-not-exist")
    assert response.status_code == 404


def test_download_before_complete_returns_409(client, monkeypatch):
    # Prevent the background pipeline from running so the job stays QUEUED.
    monkeypatch.setattr("app.api.routes_documents.run_pipeline", lambda job_id: None)

    job_id = _upload(client).json()["job_id"]

    download = client.get(f"/api/v1/documents/{job_id}/download")
    assert download.status_code == 409


def test_delete_unknown_job_returns_404(client):
    response = client.delete("/api/v1/documents/does-not-exist")
    assert response.status_code == 404


def test_upload_rejects_oversized_file(client, monkeypatch):
    monkeypatch.setattr(settings, "MAX_UPLOAD_MB", 0)  # any non-empty body is now "too large"

    response = _upload(client, content=b"more than zero bytes")

    assert response.status_code == 413


def test_upload_rejects_oversized_file_does_not_leave_orphan_job(client, monkeypatch):
    from sqlmodel import Session

    from app.services import job_service

    monkeypatch.setattr(settings, "MAX_UPLOAD_MB", 0)
    _upload(client, content=b"more than zero bytes")

    with Session(db.engine) as session:
        assert job_service.list_jobs(session) == []


def test_upload_rejects_unrecognized_content(client):
    response = _upload(
        client,
        filename="notes.pdf",
        content=b"just some plain text, not a real document at all",
        content_type="application/pdf",
    )
    assert response.status_code == 415


def test_upload_rejects_extension_content_mismatch(client):
    # real content is a PNG, but the filename/content-type both claim PDF
    response = _upload(client, filename="fake.pdf", content=PNG_BYTES, content_type="application/pdf")
    assert response.status_code == 415


def test_upload_rejects_unsupported_type_does_not_leave_orphan_job(client):
    from sqlmodel import Session

    from app.services import job_service

    _upload(client, filename="fake.pdf", content=PNG_BYTES, content_type="application/pdf")

    with Session(db.engine) as session:
        assert job_service.list_jobs(session) == []


def test_upload_png_is_accepted_with_image_source_type(client):
    response = _upload(client, filename="scan.png", content=OCR_LEGIBLE_PNG_BYTES, content_type="image/png")

    assert response.status_code == 202
    job_id = response.json()["job_id"]
    status = client.get(f"/api/v1/documents/{job_id}")
    body = status.json()
    assert body["status"] == "COMPLETED"
    assert body["source_type"] == "image"

    udm_file = storage.udm_path(job_id)
    assert udm_file.exists()
    udm_data = json.loads(udm_file.read_text())
    assert udm_data["source_type"] == "image"
    assert len(udm_data["pages"][0]["blocks"]) > 0


def test_upload_docx_is_accepted_with_docx_source_type(client):
    from docx import Document

    doc = Document()
    doc.add_heading("Reference Letter", level=1)
    doc.add_paragraph("This letter confirms the bearer's good standing.")
    buf = io.BytesIO()
    doc.save(buf)

    response = _upload(
        client,
        filename="letter.docx",
        content=buf.getvalue(),
        content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )

    assert response.status_code == 202
    job_id = response.json()["job_id"]
    status = client.get(f"/api/v1/documents/{job_id}")
    body = status.json()
    assert body["status"] == "COMPLETED"
    assert body["source_type"] == "docx"

    udm_file = storage.udm_path(job_id)
    assert udm_file.exists()
    udm_data = json.loads(udm_file.read_text())
    assert udm_data["doc_id"] == job_id
    assert udm_data["source_type"] == "docx"
    assert len(udm_data["pages"][0]["blocks"]) > 0

    # Phase 3 (understanding) ran too: the persisted UDM is enriched with
    # a detected language and a logical section tree.
    assert udm_data["source_language"] == "en"
    assert [s["title"] for s in udm_data["sections"]] == ["Reference Letter"]

    # ...as did Phase 4 (planning): a translation plan is persisted next to
    # the UDM, and its units reference real block ids from it.
    plan_data = json.loads(storage.plan_path(job_id).read_text())
    assert plan_data["doc_id"] == job_id
    assert plan_data["formality"] == "formal"  # a letter is a formal-register document
    block_ids = {b["id"] for p in udm_data["pages"] for b in p["blocks"]}
    planned_ids = [bid for unit in plan_data["units"] for bid in unit["block_ids"]]
    assert planned_ids and set(planned_ids) <= block_ids
