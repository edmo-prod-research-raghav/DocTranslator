"""Pydantic request/response models for the documents API (Section 3.4),
plus the result-editor API (Result Editor plan, section 4.5)."""

from typing import Literal

from pydantic import BaseModel, Field

from app.models.job import JobStatus


class UploadResponse(BaseModel):
    job_id: str
    status: JobStatus


class AuthUserResponse(BaseModel):
    """The identity of the logged-in user -- returned by login and /auth/me so
    the client can show who is signed in. Never carries the password hash."""

    username: str


class JobStatusResponse(BaseModel):
    job_id: str
    status: JobStatus
    current_phase: str | None
    filename: str | None = None
    source_type: str | None
    source_language: str | None  # ISO 639-1, detected by Phase 3; None until then
    target_language: str | None = "en"  # ISO 639-1, chosen by the user at upload
    document_type: str | None = None  # LLM classification (Phase 4); None until then
    entities: list[dict] | None = None  # LLM NER: [{type, value}]; None until Phase 4
    error_message: str | None
    error_phase: str | None


class BatchUploadResponse(BaseModel):
    batch_id: str
    job_ids: list[str]


class BatchStatusResponse(BaseModel):
    batch_id: str
    status: str  # COMPLETED | PARTIAL | FAILED | PROCESSING | EMPTY -- derived from the jobs
    total: int
    completed: int
    failed: int
    jobs: list[JobStatusResponse]


# --- Result editor (Result Editor plan, section 4.5) -------------------
#
# The editor speaks a deliberately NARROW typography dialect: exactly the two
# bundled font families (the renderer maps any family string onto Noto
# Sans/Serif anyway), a point size, bold/italic, and a #rrggbb colour. The
# service translates this dialect to/from the UDM's Typography.


class EditorTypography(BaseModel):
    family: Literal["sans", "serif"]
    size: float = Field(ge=1.0, le=200.0)
    bold: bool
    italic: bool
    color_hex: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")


class EditorBBox(BaseModel):
    """Block geometry in PAGE POINTS. The page it belongs to is contextual
    (the block's page for updates; `page_index` on the insert), so it is not
    repeated here -- the service stamps it server-side."""

    x0: float
    y0: float
    x1: float
    y1: float


class EditorBlock(BaseModel):
    id: str
    type: str
    page_index: int
    bbox: EditorBBox
    text: str | None
    translated_text: str | None
    typography: EditorTypography | None
    protected: bool
    inserted: bool
    locked: bool  # computed: protected artwork the editor must not touch
    image_asset_id: str | None
    degraded: str | None


class EditorPage(BaseModel):
    index: int
    width: float
    height: float
    is_scanned: bool
    blocks: list[EditorBlock]


class EditorStateResponse(BaseModel):
    job_id: str
    pages: list[EditorPage]
    pdf_page_count: int  # result.pdf's page count; pages beyond the UDM's are continuation pages
    edited: bool  # a pristine snapshot exists, i.e. the user has saved edits
    rev: int  # result.pdf mtime_ns -- the client's preview cache-buster


class BlockUpdate(BaseModel):
    block_id: str
    bbox: EditorBBox | None = None  # None == unchanged
    translated_text: str | None = None  # None == unchanged; "" == erase
    typography: EditorTypography | None = None  # None == unchanged


class BlockInsert(BaseModel):
    kind: Literal["text", "image"]
    page_index: int
    bbox: EditorBBox
    text: str | None = None  # text inserts
    typography: EditorTypography | None = None  # required for text inserts
    asset_id: str | None = None  # image inserts: an id from POST /editor/assets


class EditPatchRequest(BaseModel):
    updates: list[BlockUpdate] = []
    deletes: list[str] = []  # block ids
    inserts: list[BlockInsert] = []


class AssetUploadResponse(BaseModel):
    asset_id: str
