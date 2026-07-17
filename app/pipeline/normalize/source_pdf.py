"""Ingest-time `source.pdf` builder for the V2 in-place renderer.

The in-place renderer (`app/pipeline/render_inplace`) EDITS a PDF: it removes
source text and draws the translation back onto the original page. So whatever
was uploaded has to become a PDF before it can be rendered. The V2 plan spells
out two of the three conversions (PDF: copy; DOCX: LibreOffice) and is silent
on the third -- a standalone image -- which is what this module supplies.

An image is NOT converted with LibreOffice (that is a document-format tool);
it is WRAPPED into a one-page PDF with PyMuPDF, which is already the one PDF
engine V2 standardizes on and embeds the image losslessly.

THE ONE THING THAT MUST BE RIGHT is the page geometry. The renderer maps UDM
bounding boxes (in points) 1:1 onto fitz page coordinates, so the wrapped page
must be in the SAME point space the image normalizer used. That is why we do
NOT use `Document.convert_to_pdf()` (which makes a pixels-as-points page --
e.g. 1700x2200pt -- and would throw every translation ~2.7x off), and why we
reuse `normalize.image_geometry.page_geometry`: it is the exact geometry the V1
image normalizer used to size the UDM page, so the wrapped page agrees with the
UDM by construction. The image is placed at (0,0)-(px*scale) -- the same
top-left, uniformly-scaled rect the normalizer assumed -- never stretched to
fill a standard-paper page whose aspect ratio differs from the scan's.
"""

import io
import shutil
import subprocess
import tempfile
from pathlib import Path

import fitz
from loguru import logger
from PIL import Image

from app.pipeline.normalize.image_geometry import page_geometry


class LibreOfficeUnavailable(RuntimeError):
    """LibreOffice could not be found, or the DOCX->PDF conversion failed.

    Raised (never swallowed here) so the caller can decide the policy -- the
    orchestrator catches it and falls back to V1's DOCX renderer rather than
    failing the job outright."""


# soffice binary names, in order, plus the default Windows install locations
# (LibreOffice is not normally added to PATH by its installer).
_SOFFICE_CANDIDATES = ("soffice", "soffice.exe", "libreoffice")
_SOFFICE_INSTALL_PATHS = (
    r"C:\Program Files\LibreOffice\program\soffice.exe",
    r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
    "/usr/bin/soffice",
    "/usr/local/bin/soffice",
    "/Applications/LibreOffice.app/Contents/MacOS/soffice",
)

# Cold-start conversion is slow (2-8s per the plan, more on first launch); give
# it generous headroom rather than fail a legitimate slow conversion.
_CONVERT_TIMEOUT_S = 180

# A modern phone photo can be 50-100 MP; embedded as lossless PNG it balloons
# source.pdf (and result.pdf, which carries the same pixels) past 100 MB and
# buys nothing -- the page is paper-sized, so anything beyond ~4500px on the
# long side exceeds 500 DPI at Letter size. Downscale the EMBEDDED STREAM only;
# the page geometry is computed from the ORIGINAL pixels first, so every UDM
# coordinate and the placement rect are unchanged.
_MAX_EMBED_DIM_PX = 4500


def resolve_soffice(explicit: str | None = None) -> str | None:
    """The LibreOffice executable to use, or None if none can be found.

    An explicit `settings.SOFFICE_CMD` wins (resolved via PATH or taken as a
    literal path); otherwise the usual names on PATH, then the standard install
    locations. Returning None -- not raising -- lets the caller choose to fall
    back rather than fail."""
    if explicit:
        found = shutil.which(explicit)
        if found:
            return found
        if Path(explicit).is_file():
            return explicit
        return None
    for candidate in _SOFFICE_CANDIDATES:
        found = shutil.which(candidate)
        if found:
            return found
    for path in _SOFFICE_INSTALL_PATHS:
        if Path(path).is_file():
            return path
    return None


def convert_docx_to_pdf(
    docx_path: str, dest_path: str, job_id: str, soffice_cmd: str | None = None
) -> str:
    """Convert a DOCX to a PDF at `dest_path` via LibreOffice; return the path.

    Runs `soffice --headless --convert-to pdf` in a per-job profile directory.
    The per-job `-env:UserInstallation` is not optional: LibreOffice serializes
    (or corrupts) concurrent invocations that share one profile, and DocFlow
    runs jobs concurrently in-process (V2 plan risk 5). Raises
    LibreOfficeUnavailable when soffice is missing or the conversion fails, so
    the caller can fall back.

    Caveat, stated in the plan: LibreOffice re-paginates and substitutes fonts,
    so the converted PDF is its own faithful-but-not-identical rendering of the
    DOCX. That is acceptable precisely because we then normalize THAT PDF -- the
    UDM and the page the renderer edits are the same artifact.
    """
    exe = resolve_soffice(soffice_cmd)
    if exe is None:
        raise LibreOfficeUnavailable(
            "LibreOffice (soffice) was not found on PATH or in a standard install "
            "location; set SOFFICE_CMD to its path to enable DOCX in-place rendering"
        )

    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"lo_{job_id}_") as workdir:
        profile_uri = (Path(workdir) / "profile").as_uri()
        cmd = [
            exe,
            "--headless",
            "--norestore",
            "--nolockcheck",
            f"-env:UserInstallation={profile_uri}",
            "--convert-to",
            "pdf",
            "--outdir",
            workdir,
            str(docx_path),
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, timeout=_CONVERT_TIMEOUT_S, check=False)
        except subprocess.TimeoutExpired as exc:
            raise LibreOfficeUnavailable(
                f"LibreOffice conversion timed out after {_CONVERT_TIMEOUT_S}s"
            ) from exc
        except OSError as exc:
            raise LibreOfficeUnavailable(f"could not launch LibreOffice ({exe}): {exc}") from exc

        produced = Path(workdir) / f"{Path(docx_path).stem}.pdf"
        if result.returncode != 0 or not produced.is_file():
            stderr = result.stderr.decode("utf-8", "replace").strip()[:500]
            raise LibreOfficeUnavailable(
                f"LibreOffice conversion failed (exit {result.returncode}): {stderr or 'no output produced'}"
            )
        shutil.move(str(produced), str(dest))

    logger.info(f"converted {Path(docx_path).name} to PDF via LibreOffice at {dest}")
    return str(dest)


def wrap_image_as_pdf(image_path: str, dest_path: str) -> str:
    """Embed `image_path` as a single-page PDF at `dest_path`; return the path.

    The page is sized (in points) to match what `normalize_image` computed for
    the same file, and the image is placed at the identical rect, so the UDM's
    point coordinates land exactly on it. The image is embedded as PNG bytes
    (lossless over the decoded pixels) via PIL, which -- unlike fitz's direct
    file readers -- handles every input format the normalizer accepts (incl.
    TIFF) and normalizes odd colour spaces (CMYK, palette) to RGB.
    """
    with Image.open(image_path) as source_image:
        source_image.load()
        pixel_width, pixel_height = source_image.size
        # Geometry from the ORIGINAL pixels -- the page size and the placement
        # rect below must describe the upload, whatever we embed.
        page_width, page_height, scale_x, scale_y = page_geometry(source_image)

        embed = source_image.convert("RGB")
        if max(embed.size) > _MAX_EMBED_DIM_PX:
            original_size = embed.size
            embed.thumbnail((_MAX_EMBED_DIM_PX, _MAX_EMBED_DIM_PX), Image.LANCZOS)
            logger.info(
                f"downscaled oversized image {original_size[0]}x{original_size[1]}px -> "
                f"{embed.size[0]}x{embed.size[1]}px for embedding (page geometry unchanged)"
            )
        buffer = io.BytesIO()
        embed.save(buffer, format="PNG")
        png_bytes = buffer.getvalue()

    image_rect = fitz.Rect(0.0, 0.0, pixel_width * scale_x, pixel_height * scale_y)

    doc = fitz.open()
    page = doc.new_page(width=page_width, height=page_height)
    page.insert_image(image_rect, stream=png_bytes)

    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(dest), garbage=3, deflate=True)
    doc.close()

    logger.info(
        f"wrapped image {Path(image_path).name} ({pixel_width}x{pixel_height}px) into a "
        f"{page_width:.0f}x{page_height:.0f}pt source.pdf at {dest}"
    )
    return str(dest)
