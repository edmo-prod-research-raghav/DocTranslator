"""The Amazon Textract backend -- the ONLY module that imports boto3 (Section 4).

Textract is a remote HTTPS call: `boto3.client("textract").analyze_document` on
one page's image bytes, with a fixed feature set (LAYOUT + TABLES + SIGNATURES --
we are buying STRUCTURE, not just characters). boto3 is imported INSIDE this
module (and the module is resolved lazily by the registry) so a deployment that
does not use Textract never needs boto3 installed -- exactly as the LLM backends
treat their SDKs.

Three things this module gets deliberately right:

  * CREDENTIALS ARE PASSED EXPLICITLY (Section 4.0, "THE TRAP"). config.Settings
    loads .env but does NOT export it to os.environ, where boto3's implicit
    chain looks -- so keys in .env are invisible to boto3 unless handed to
    boto3.client() directly. A blank key is passed as None, which lets boto3
    fall back to its own chain (IAM role, ~/.aws/credentials); the same code
    then runs locally with keys and in production with an attached role.

  * RETRY MIRRORS THE LLM POLICY (Section 4.7 / llm/base.py). Throttling and 5xx
    become TransientOcrError and are retried with exponential backoff;
    everything else is wrapped in PermanentOcrError so tenacity stops at once.
    botocore's adaptive retry mode is enabled as a second, lower layer.

  * RESPONSES ARE CACHED TO DISK (Section 4.7). Textract costs money (~2.5c/page,
    billed per feature per page), so analyze_page checks an on-disk cache first
    and a re-run after a later-phase bug never re-pays. The RAW response is
    cached, so the cache survives changes to the neutral DTO shape.

Thread-safety: boto3 clients are not documented thread-safe, so the client is
NOT stored on the backend instance. Instead `_get_client` hands out ONE CLIENT
PER (THREAD, REGION, CREDENTIALS), cached in a module-level threading.local --
which makes a single TextractBackend instance safe to share across the
normalizer's worker pool (Section 4.7), and amortizes client construction
(HTTP connection-pool setup) across jobs, because the pool's threads -- and
therefore these cached clients -- outlive any one document.
"""

import json
import threading
from pathlib import Path

from loguru import logger
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.core.config import settings
from app.services.ocr.base import (
    DocumentAnalysisBackend,
    OcrBlock,
    OcrConfigurationError,
    OcrGeometry,
    OcrPage,
    OcrRelationship,
    PageRaster,
    PermanentOcrError,
    TransientOcrError,
)

# Fixed feature set (Section 1 decision): structure, not FORMS. LAYOUT gives
# reading order + region types, TABLES the grid, SIGNATURES the stamp/sign rects
# we must never cover.
_FEATURE_TYPES = ["LAYOUT", "TABLES", "SIGNATURES"]

# Textract error codes worth retrying (Section 4.7). Everything else is a
# certainty (bad credentials, oversized payload, unsupported document).
_TRANSIENT_CODES = {
    "ThrottlingException",
    "ProvisionedThroughputExceededException",
    "InternalServerError",
    "ServiceUnavailableException",
    "LimitExceededException",
}

_MAX_ATTEMPTS = 4
_BACKOFF_MULTIPLIER = 1.0
_BACKOFF_MAX_SECONDS = 20.0

# One boto3 client per (thread, region, credentials): boto3 clients are not
# documented thread-safe, and building one is not free (connection pool setup).
# threading.local keys the cache by thread; the dict inside keys it by config,
# so two backends with the same settings share a client on the same thread.
_THREAD_CLIENTS = threading.local()


class TextractBackend(DocumentAnalysisBackend):
    """A DocumentAnalysisBackend backed by Amazon Textract's synchronous
    AnalyzeDocument API."""

    provider = "textract"

    def __init__(
        self,
        region: str | None = None,
        aws_access_key_id: str | None = None,
        aws_secret_access_key: str | None = None,
        aws_session_token: str | None = None,
        cache_dir: str | Path | None = None,
        feature_types: list[str] | None = None,
    ) -> None:
        try:
            import boto3  # noqa: F401 -- fail fast at construction if missing
        except ImportError as exc:  # boto3 selectable but not installed
            raise OcrConfigurationError(
                f"the 'textract' OCR provider needs boto3 installed ({exc}) -- `pip install boto3`"
            ) from exc

        region = region or settings.AWS_REGION
        if not region:
            raise OcrConfigurationError(
                "AWS_REGION is required for Textract -- it is not available in every region "
                "(ap-south-1 / Mumbai has it)"
            )

        self._feature_types = feature_types or _FEATURE_TYPES
        # Namespace the cache by provider: two analyzers write the SAME filename
        # (page_000.json) but INCOMPATIBLE response shapes, so a job re-run after
        # OCR_PROVIDER changed must not feed a Textract dict to Azure's mapper (or
        # vice versa). One subfolder per provider keeps both caches side by side.
        self._cache_dir = Path(cache_dir) / self.provider if cache_dir is not None else None

        # THE TRAP (Section 4.0): credentials come explicitly from settings.
        # Blank -> None, so boto3 falls back to its own chain (IAM role,
        # ~/.aws/credentials) rather than choking on empty-string keys. Only
        # the CONFIG is stored here; the client itself is built lazily, one per
        # (thread, config), by _get_client -- which is what makes this instance
        # safe to share across the normalizer's worker pool.
        self._region = region
        self._key_id = (aws_access_key_id or settings.AWS_ACCESS_KEY_ID) or None
        self._secret = (aws_secret_access_key or settings.AWS_SECRET_ACCESS_KEY) or None
        self._token = (aws_session_token or settings.AWS_SESSION_TOKEN) or None

    def _get_client(self):
        """This thread's boto3 Textract client for this backend's config,
        created on first use and reused for every later call on the thread."""
        cache = getattr(_THREAD_CLIENTS, "clients", None)
        if cache is None:
            cache = _THREAD_CLIENTS.clients = {}
        key = (self._region, self._key_id, self._secret, self._token)
        client = cache.get(key)
        if client is None:
            import boto3
            from botocore.config import Config

            client = boto3.client(
                "textract",
                region_name=self._region,
                aws_access_key_id=self._key_id,
                aws_secret_access_key=self._secret,
                aws_session_token=self._token,
                config=Config(retries={"mode": "adaptive", "max_attempts": 3}),
            )
            cache[key] = client
        return client

    def analyze_page(self, raster: PageRaster) -> OcrPage:
        raw = self._cached_or_call(raster)
        return _to_ocr_page(raw, raster)

    # --- cache -------------------------------------------------------

    def _cache_path(self, page_index: int) -> Path | None:
        if self._cache_dir is None:
            return None
        return self._cache_dir / f"page_{page_index:03d}.json"

    def _cached_or_call(self, raster: PageRaster) -> dict:
        cache_path = self._cache_path(raster.page_index)
        if cache_path is not None and cache_path.is_file():
            logger.info(f"textract: cache hit for page {raster.page_index} ({cache_path})")
            return json.loads(cache_path.read_text(encoding="utf-8"))

        raw = self._call_textract(raster.image_bytes)

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(raw), encoding="utf-8")
        return raw

    # --- the billed call ---------------------------------------------

    @retry(
        retry=retry_if_exception_type(TransientOcrError),
        stop=stop_after_attempt(_MAX_ATTEMPTS),
        wait=wait_exponential(multiplier=_BACKOFF_MULTIPLIER, max=_BACKOFF_MAX_SECONDS),
        reraise=True,
    )
    def _call_textract(self, image_bytes: bytes) -> dict:
        from botocore.exceptions import BotoCoreError, ClientError

        try:
            return self._get_client().analyze_document(
                Document={"Bytes": image_bytes},
                FeatureTypes=self._feature_types,
            )
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code in _TRANSIENT_CODES:
                logger.warning(f"transient Textract failure ({code}); retrying")
                raise TransientOcrError(code) from exc
            raise PermanentOcrError(exc) from exc
        except BotoCoreError as exc:
            # Connection/endpoint/credential-resolution problems: not a specific
            # ClientError, and not worth retrying blindly.
            raise PermanentOcrError(exc) from exc


# --- raw Textract response -> neutral DTO ----------------------------


def _to_ocr_page(raw: dict, raster: PageRaster) -> OcrPage:
    """Convert a raw AnalyzeDocument response into the provider-neutral OcrPage.

    Nothing here interprets the graph (that is the mapper's job, Section 4.4);
    it only renames Textract's fields onto the neutral DTO."""
    blocks = [_to_ocr_block(block) for block in raw.get("Blocks", [])]
    return OcrPage(
        page_index=raster.page_index,
        page_width_pt=raster.page_width_pt,
        page_height_pt=raster.page_height_pt,
        blocks=blocks,
    )


def _to_ocr_block(block: dict) -> OcrBlock:
    geometry = None
    bounding_box = block.get("Geometry", {}).get("BoundingBox")
    if bounding_box:
        geometry = OcrGeometry(
            left=bounding_box["Left"],
            top=bounding_box["Top"],
            width=bounding_box["Width"],
            height=bounding_box["Height"],
        )
    relationships = [
        OcrRelationship(type=relationship.get("Type", ""), ids=relationship.get("Ids", []))
        for relationship in block.get("Relationships", [])
    ]
    return OcrBlock(
        id=block.get("Id", ""),
        block_type=block.get("BlockType", ""),
        text=block.get("Text"),
        confidence=block.get("Confidence"),
        geometry=geometry,
        relationships=relationships,
        row_index=block.get("RowIndex"),
        column_index=block.get("ColumnIndex"),
        row_span=block.get("RowSpan"),
        column_span=block.get("ColumnSpan"),
        selection_status=block.get("SelectionStatus"),
        text_type=block.get("TextType"),
        entity_types=block.get("EntityTypes") or [],
    )
