"""The web client is served, and every control on it maps to a real endpoint.

These tests deliberately assert the *contract the page depends on* rather than
its markup: that the page and its assets are served, and that each control's
backing endpoint exists and behaves. A test that asserted "the HTML contains a
div" would break on any restyle while proving nothing about whether the button
works.
"""

import pytest
from fastapi.testclient import TestClient
from sqlmodel import SQLModel, create_engine
from sqlmodel.pool import StaticPool

from app.core import db
from app.core.config import settings
from app.main import app
from app.pipeline import orchestrator
from tests.fakes import EchoBackend
from tests.integration.test_documents_api import _upload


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
    monkeypatch.setattr(orchestrator, "_translation_backend", lambda: EchoBackend())

    with TestClient(app) as test_client:
        # Log in for real: the page and API are behind the login gate now.
        test_client.post(
            "/api/v1/auth/login",
            data={"username": settings.DEMO_USERNAME, "password": settings.DEMO_PASSWORD},
        )
        yield test_client


def test_index_page_is_served(client):
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    body = response.text
    assert "DocTranslator" in body
    assert 'id="translate-btn"' in body  # the button that starts the pipeline
    assert 'id="download-btn"' in body
    assert 'id="dropzone"' in body


def test_static_assets_are_served(client):
    for path in ("/static/app.js", "/static/style.css"):
        response = client.get(path)
        assert response.status_code == 200, path
        assert response.text.strip()


def test_page_does_not_advertise_controls_the_backend_cannot_honour(client):
    """The mockup shipped chrome with nothing behind it -- a project switcher,
    a settings gear, an account avatar, a target-language dropdown. Promising a
    control the backend has no endpoint for is worse than omitting it."""
    body = client.get("/").text

    assert "Financial Reports Q3" not in body
    assert "Auto-saving" not in body
    assert "googleusercontent.com" not in body  # the stock avatar
    assert ">settings<" not in body
    assert ">help<" not in body


def test_status_endpoint_exposes_the_detected_source_language(client):
    """The "Original: Spanish" chip in the design is real data -- Phase 3
    detects it -- so it is surfaced rather than deleted."""
    job_id = _upload(client).json()["job_id"]

    body = client.get(f"/api/v1/documents/{job_id}").json()

    assert body["status"] == "COMPLETED"
    assert body["source_language"] == "en"  # the fixture PDF is English prose


def test_source_language_is_absent_before_understanding_runs(client, monkeypatch):
    monkeypatch.setattr("app.api.routes_documents.run_pipeline", lambda job_id: None)

    job_id = _upload(client).json()["job_id"]

    body = client.get(f"/api/v1/documents/{job_id}").json()
    assert body["status"] == "QUEUED"
    assert body["source_language"] is None


def test_the_download_button_gets_a_real_pdf(client):
    job_id = _upload(client).json()["job_id"]

    response = client.get(f"/api/v1/documents/{job_id}/download")

    assert response.status_code == 200
    assert response.content.startswith(b"%PDF")
    assert response.headers["content-type"] == "application/pdf"


def test_the_reset_button_deletes_the_job_on_the_server(client):
    job_id = _upload(client).json()["job_id"]

    assert client.delete(f"/api/v1/documents/{job_id}").status_code == 204
    assert client.get(f"/api/v1/documents/{job_id}").status_code == 404
