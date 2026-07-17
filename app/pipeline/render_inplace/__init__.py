"""In-place renderer (V2, section 5) -- the crux of the whole version.

Where V1's Phase 7 drew the UDM onto a BLANK ReportLab canvas -- and could
therefore only reproduce what the extractor modelled, losing every seal, logo,
stamp, watermark and vector rule by construction -- this renderer EDITS THE
ORIGINAL DOCUMENT. The source page is the canvas. Text is removed and the
translation drawn back in its place; everything else is never touched, so it
survives because it is never removed.

    render_inplace(document, source_pdf, output_path) -> output_path

Per page it dispatches to one of two strategies, chosen by `Page.is_scanned`
(the per-page flag that fixes V1's hybrid-PDF bug, where one file mixes a
scanned cover with native text pages):

    native  (native.py)   redact-then-insert -- glyphs removed, art kept
    scanned (scanned.py)  cover-then-insert  -- paper repainted, image kept

Continuation pages the fit engine had to append (section 5.5) land at the end
of the document, never interleaved.

This module also owns the ORIGINALS-PRESERVED self-check: the scariest failure
in V2 is `apply_redactions` quietly eating a ruling line or a seal, so after
editing we ASSERT that every source page still carries at least as many images
and vector drawings as it started with. The redaction flags are not taken on
trust; they are verified. A regression here is logged loudly (and, in the real
pipeline, becomes the FATAL `originals_preserved` check in Phase 8).

This renderer is intentionally standalone -- it takes a UDM plus the source PDF
and returns an edited PDF, so it can be exercised directly on a real document
without the Textract half of V2 in place. The orchestrator routes every
in-place document through it (V1's `app/pipeline/render.py` remains only as
the DOCX-without-LibreOffice fallback), and the human result editor re-runs it
from the pristine source.pdf after every user edit -- re-rendering is cheap and
deterministic, which is what makes post-completion editing possible at all.
"""

from dataclasses import dataclass
from pathlib import Path

import fitz
from loguru import logger

from app.models.udm import Page, UDMDocument
from app.pipeline.render_inplace import common, fonts, native, scanned

# Raster DPI for background estimation on scanned pages. 200 matches the
# Textract raster (section 4.2); the point<->pixel mapping cancels DPI out, so
# this only trades patch sharpness against memory.
_RASTER_DPI = 200


@dataclass
class _PageSnapshot:
    image_xrefs: set[int]
    n_images: int
    n_drawings: int


def _snapshot(fpage: fitz.Page) -> _PageSnapshot:
    images = fpage.get_images(full=True)
    try:
        n_drawings = len(fpage.get_drawings())
    except Exception:
        n_drawings = 0
    return _PageSnapshot({img[0] for img in images}, len(images), n_drawings)


def _check_originals_preserved(fpage: fitz.Page, before: _PageSnapshot) -> list[str]:
    """Assert the edit destroyed no artwork on `fpage`. Returns human-readable
    problems (empty == clean).

    Uses ">=" not "==": the output legitimately has MORE drawings than the
    source (scanned cover rects) and never fewer. Image xrefs survive
    apply_redactions under PDF_REDACT_IMAGE_NONE, so the xref set should still
    contain every original one; if a build renumbers xrefs we fall back to the
    count, which is why both are recorded.
    """
    problems: list[str] = []
    after = _snapshot(fpage)

    if not before.image_xrefs.issubset(after.image_xrefs):
        if after.n_images < before.n_images:
            problems.append(
                f"artwork destroyed: {before.n_images} image(s) before, {after.n_images} after"
            )
        else:
            logger.debug("image xrefs renumbered but count preserved; accepting on count")

    if after.n_drawings < before.n_drawings:
        problems.append(
            f"line-art redacted: {before.n_drawings} drawing(s) before, {after.n_drawings} after"
        )
    return problems


def _resolve_source(document: UDMDocument, source_pdf: str | None) -> str:
    src = source_pdf or document.source_pdf
    if not src:
        raise ValueError(
            "render_inplace needs the source PDF (pass source_pdf=..., or set "
            "document.source_pdf); the in-place renderer edits it rather than "
            "drawing a new page."
        )
    if not Path(src).is_file():
        raise FileNotFoundError(f"source PDF not found: {src}")
    return src


def _default_output(source: str) -> str:
    p = Path(source)
    return str(p.with_name(f"{p.stem}.translated.pdf"))


def _is_scanned(document: UDMDocument, page: Page) -> bool:
    """Per-page routing. A document-level scanned type forces every page
    scanned; otherwise the per-page flag decides (hybrid-PDF safe)."""
    return page.is_scanned or document.source_type in ("scanned_pdf", "image")


def render_inplace(
    document: UDMDocument,
    source_pdf: str | None = None,
    output_path: str | None = None,
) -> str:
    """Edit `source_pdf` in place from `document`'s translations; write the
    result to `output_path` (defaults next to the source) and return it."""
    source = _resolve_source(document, source_pdf)
    output = output_path or _default_output(source)
    if Path(output).resolve() == Path(source).resolve():
        raise ValueError("output_path must differ from the source PDF (the source is not modified)")

    fdoc = fitz.open(source)
    if not fdoc.is_pdf:
        raise ValueError(
            f"source is not a PDF ({source}); images/DOCX must be converted to PDF at "
            "ingest before the in-place renderer runs (section 1)."
        )

    archive, css = fonts.archive_and_css()
    if not fonts.fonts_available():
        logger.warning(
            "bundled Noto fonts missing -- text will render in a base font and NOT embed; "
            "this is a degraded render (validate.py's fonts_embedded check would fail)"
        )
    ctx = common.RenderContext(
        fdoc=fdoc, archive=archive, css=css, dpi=_RASTER_DPI, asset_dir=document.asset_dir
    )

    n_source_pages = fdoc.page_count
    snapshots: dict[int, _PageSnapshot] = {}
    degraded_blocks: list[tuple[str, str]] = []

    for page in document.pages:
        source_index = page.source_index if page.source_index is not None else page.index
        if source_index is None or not (0 <= source_index < n_source_pages):
            logger.warning(
                f"UDM page {page.index} maps to source page {source_index}, which is out of "
                f"range for a {n_source_pages}-page source; skipping"
            )
            continue

        fpage = fdoc[source_index]
        if source_index not in snapshots:
            snapshots[source_index] = _snapshot(fpage)

        if _is_scanned(document, page):
            scanned.render_scanned_page(ctx, fpage, page)
        else:
            native.render_native_page(ctx, fpage, page)

        for block in page.blocks:
            if block.degraded:
                degraded_blocks.append((block.id, block.degraded))

    # Materialize queued continuation spills now -- appending pages here cannot
    # invalidate a source-page handle, because we are done editing them.
    common.flush_continuations(ctx)

    # Verify the redaction flags did what they promised, per edited source page.
    all_problems: list[str] = []
    for source_index, before in snapshots.items():
        problems = _check_originals_preserved(fdoc[source_index], before)
        for problem in problems:
            all_problems.append(f"page {source_index}: {problem}")

    if all_problems:
        for problem in all_problems:
            logger.error(f"originals_preserved FAILED -- {problem}")
    else:
        logger.info(f"originals_preserved: OK across {len(snapshots)} edited page(s)")

    if degraded_blocks:
        logger.warning(f"{len(degraded_blocks)} block(s) rendered with degradation:")
        for block_id, reason in degraded_blocks:
            logger.warning(f"  {block_id}: {reason}")

    Path(output).parent.mkdir(parents=True, exist_ok=True)
    # garbage=3 + deflate: drop the glyphs redaction orphaned and recompress;
    # clean=True tidies the content streams apply_redactions rewrote.
    fdoc.save(output, garbage=3, deflate=True, clean=True)
    fdoc.close()

    logger.info(
        f"rendered {len(document.pages)} UDM page(s) in place to {output} "
        f"(+{len(ctx.continuation_page_numbers)} continuation page(s))"
    )
    return output


__all__ = ["render_inplace"]
