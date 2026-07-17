"""Typed, validated application configuration.

Settings is the ONLY place in the codebase allowed to read os.environ /
the .env file directly. Every other module imports the `settings`
singleton below instead of touching environment variables itself.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Translation LLM ---
    # Which provider app/services/llm hands the pipeline. The pipeline
    # itself never names a provider, so this is the only switch: set it to
    # any name registered in app/services/llm/registry.py ("openai",
    # "gemini") and nothing else in the codebase changes.
    LLM_PROVIDER: str = "openai"

    # Sampling temperature, shared by every provider. Translation is not a
    # creative task -- the same document should translate the same way twice.
    LLM_TEMPERATURE: float = 0.0

    # Model ids are configuration, never constants: hosted models are
    # rotated and deprecated on short notice, and a pinned id in code would
    # silently rot. Each provider falls back to its *_FALLBACK_MODEL when
    # the primary fails every retry; leave it empty to disable fallback.
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = ""
    GEMINI_FALLBACK_MODEL: str = ""

    OPENAI_API_KEY: str = ""
    OPENAI_MODEL: str = ""
    OPENAI_FALLBACK_MODEL: str = ""

    # Max estimated tokens of source content Phase 4 packs into a single
    # translation unit (i.e. a single LLM call). Deliberately far below
    # any current hosted model's context window: the budget only counts
    # source blocks, while the real call also carries the system prompt,
    # the glossary, and a response at least as long as the input.
    TRANSLATION_TOKEN_BUDGET: int = 1200

    # --- OCR ---
    TESSERACT_CMD: str | None = None

    # --- DOCX conversion (V2) ---
    # Path to the LibreOffice `soffice` binary used to convert DOCX uploads to
    # PDF at ingest (so the in-place renderer edits the real converted pages).
    # Leave unset to auto-detect on PATH / standard install locations; when no
    # LibreOffice is found, DOCX falls back to V1's blank-canvas renderer.
    SOFFICE_CMD: str | None = None

    # --- Document analysis (V2) ---
    # Which document-analysis backend app/services/ocr hands the pipeline.
    # Mirrors LLM_PROVIDER exactly: the pipeline never names a provider, so
    # this is the only switch -- set it to any name registered in
    # app/services/ocr/registry.py ("textract", "azure") and nothing else in
    # the codebase changes. Both analyzers map their own response INTO the same
    # neutral OcrPage graph, so the mapper and pipeline never learn which ran.
    OCR_PROVIDER: str = "textract"

    # Textract is a remote HTTPS API via boto3 -- nothing runs locally. These
    # four are read HERE (the only place allowed to touch the environment) and
    # passed EXPLICITLY to boto3.client() by the backend. This is not a style
    # choice: pydantic-settings loads .env into THIS object but does NOT export
    # it to os.environ, where boto3's implicit credential chain looks -- so a
    # key placed in .env is invisible to boto3 unless handed to boto3.client()
    # directly. A blank key is passed to boto3 as None, which lets it fall back
    # to its own chain (IAM instance role, ~/.aws/credentials); the same code
    # then runs locally with keys AND in production with an attached role.
    AWS_REGION: str = "ap-south-1"  # Textract is NOT in every region; Mumbai has it
    AWS_ACCESS_KEY_ID: str = ""
    AWS_SECRET_ACCESS_KEY: str = ""
    AWS_SESSION_TOKEN: str = ""  # only for temporary (STS) credentials

    # --- Document analysis: Azure Document Intelligence (V2) ---
    # The peer analyzer to Textract, selected with OCR_PROVIDER=azure. Same
    # explicit-credentials discipline as AWS above: pydantic-settings loads these
    # from .env into THIS object; the backend hands them straight to the Azure
    # SDK client. Endpoint + key are required when the provider is selected; the
    # model id is configuration, never a constant -- "prebuilt-layout" gives the
    # reading order, tables and figures we map, and could be swapped for a custom
    # model without a code change. API version is optional (blank -> SDK default).
    AZURE_DI_ENDPOINT: str = ""
    AZURE_DI_KEY: str = ""
    AZURE_DI_MODEL: str = "prebuilt-layout"
    AZURE_DI_API_VERSION: str = ""

    # Sync AnalyzeDocument is one page per call, billed per feature per page
    # (~2.5c/page). A large document is a throughput AND cost wall, so reject
    # beyond this many pages at ingest rather than discovering it minutes and
    # dollars in (Section 4.7). Enforced by the router/normalizer, not here.
    # Shared by every OCR provider -- Azure's per-page pricing is comparable.
    MAX_OCR_PAGES: int = 100

    # --- Per-page routing probe (V2, Section 6.2) ---
    # The structural probe routes each NATIVE page to Textract or to PyMuPDF
    # extraction. PROBE_FORCE overrides it wholesale -- "always" (Textract every
    # page), "never" (extract every page), or "auto" (use the probe). The soft
    # score only tips a page to Textract once it reaches PROBE_THRESHOLD; hard
    # signals (a table, a ruled grid, rotated text) tip it regardless.
    # Calibrate PROBE_THRESHOLD against a labelled page corpus before trusting it.
    PROBE_FORCE: str = "auto"
    PROBE_THRESHOLD: float = 0.6

    # --- Upload handling ---
    MAX_UPLOAD_MB: int = 25

    # Bulk upload runs N pipelines concurrently in-process (SQLite + FastAPI
    # BackgroundTasks). This bounds how many run at once so a large batch cannot
    # exhaust threads/memory or swamp the serialized SQLite writer (Section 7.2).
    MAX_CONCURRENT_JOBS: int = 4

    # --- Job / state persistence ---
    DB_PATH: str = "docflow.db"
    RESULT_TTL_HOURS: int = 24

    # --- File storage ---
    STORAGE_DIR: str = "storage"

    # --- Authentication (login gate) ---
    # A DB-backed session: an opaque token (app/core/security) stored in this
    # httpOnly cookie and in the AuthSession table. No signing key is needed --
    # the token IS the secret. SECURE should be True behind HTTPS so the cookie
    # is never sent over plain HTTP; left False for local http://localhost dev.
    SESSION_COOKIE_NAME: str = "doctranslator_session"
    SESSION_TTL_HOURS: int = 24
    SESSION_COOKIE_SECURE: bool = False

    # The demo account seeded at startup if absent (idempotent). Overridable in
    # .env; the password is hashed at seed time and never stored in plaintext.
    DEMO_USERNAME: str = "demo"
    DEMO_PASSWORD: str = "demo1234"


settings = Settings()
