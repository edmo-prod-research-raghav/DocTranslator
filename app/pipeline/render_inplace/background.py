"""Background estimation and patch synthesis for SCANNED pages (section 5.3).

A scanned page is one big image XObject. We must NOT redact it -- MuPDF's
image redaction blanks the covered pixels and RE-ENCODES the whole page image,
losing quality everywhere and voiding the "untouched" guarantee for the entire
page. So instead of removing the source glyphs we COVER them, and the only
question is *what colour* to paint over them with so the patch is invisible.

The overwhelmingly common answer is "the paper colour just outside the text,"
sampled as the MEDIAN of a ring around the text rect (median, not mean, so a
stray glyph clipping into the ring cannot drag it). If that ring is uniform
(low per-channel std) a flat vector rectangle in that colour is drawn straight
onto the page -- the page image is never touched. If the ring is textured,
ruled or a gradient, a small patch is SYNTHESIZED in numpy and inserted as a
tiny image, leaving the rest of the page image still untouched.

Everything here works on a numpy view of a raster we make once per page. UDM
geometry is in points; the raster is in pixels at `dpi`, so `scale = dpi/72`
converts between them. No cropping, deskew or rotation is ever applied to the
raster -- that would break the point<->pixel mapping the whole design rests on.
"""

import numpy as np
import fitz
from loguru import logger

# Below this per-channel std (0-255) the ring is "flat" and a vector fill is
# indistinguishable from the paper. Above it, synthesize.
TEXTURE_THRESHOLD = 12.0

# Width of the sampled ring, in points, and how far the ring sits outside the
# (already dilated) text rect.
_RING_PT = 6.0


def page_raster(fpage: fitz.Page, dpi: int) -> tuple[np.ndarray, float]:
    """RGB numpy view (H, W, 3) of `fpage` at `dpi`, plus the point->pixel
    scale. Alpha is dropped: we only need colour to estimate paper."""
    pix = fpage.get_pixmap(dpi=dpi, colorspace=fitz.csRGB, alpha=False)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    return arr[:, :, :3].copy(), dpi / 72.0


def _clamp_px(rect: fitz.Rect, scale: float, h: int, w: int) -> tuple[int, int, int, int]:
    x0 = max(0, min(w, int(round(rect.x0 * scale))))
    y0 = max(0, min(h, int(round(rect.y0 * scale))))
    x1 = max(x0, min(w, int(round(rect.x1 * scale))))
    y1 = max(y0, min(h, int(round(rect.y1 * scale))))
    return x0, y0, x1, y1


def estimate(arr: np.ndarray, rect: fitz.Rect, scale: float) -> tuple[tuple[float, float, float], float]:
    """(median RGB 0-1, sigma) of the ring just outside `rect`.

    sigma is the max per-channel std in the ring (0-255): a single number that
    says "is this background flat enough to paint flat over." A degenerate ring
    (rect at the page edge) falls back to a white estimate with zero sigma."""
    h, w = arr.shape[:2]
    ring_px = max(2, int(round(_RING_PT * scale)))
    x0, y0, x1, y1 = _clamp_px(rect, scale, h, w)

    ox0, oy0 = max(0, x0 - ring_px), max(0, y0 - ring_px)
    ox1, oy1 = min(w, x1 + ring_px), min(h, y1 + ring_px)
    outer = arr[oy0:oy1, ox0:ox1]
    if outer.size == 0:
        return (1.0, 1.0, 1.0), 0.0

    # Mask out the inner (text) region so only the ring contributes.
    mask = np.ones(outer.shape[:2], dtype=bool)
    iy0, iy1 = y0 - oy0, y1 - oy0
    ix0, ix1 = x0 - ox0, x1 - ox0
    mask[iy0:iy1, ix0:ix1] = False
    ring = outer[mask]
    if ring.size == 0:
        ring = outer.reshape(-1, outer.shape[-1])

    median = np.median(ring, axis=0)
    sigma = float(np.std(ring, axis=0).max())
    return (float(median[0] / 255), float(median[1] / 255), float(median[2] / 255)), sigma


def cover_rect(
    fpage: fitz.Page,
    rect: fitz.Rect,
    arr: np.ndarray,
    scale: float,
    bg: tuple[float, float, float],
    sigma: float,
) -> None:
    """Hide the text under `rect` without touching the page image.

    Flat background -> a vector rectangle in the sampled paper colour (the
    page image is painted over, never modified). Textured/ruled/gradient ->
    a synthesized patch inserted as a small image; the rest of the page image
    still never re-encodes.
    """
    if sigma < TEXTURE_THRESHOLD or arr is None:
        fpage.draw_rect(rect, color=None, fill=bg, width=0, overlay=True)
        return
    try:
        patch = _synthesize_patch(arr, rect, scale)
        pix = fitz.Pixmap(fitz.csRGB, patch.shape[1], patch.shape[0], patch.tobytes(), False)
        fpage.insert_image(rect, pixmap=pix, overlay=True)
    except Exception as exc:  # never let patch synthesis sink a whole render
        logger.warning(f"patch synthesis failed ({exc}); falling back to flat fill")
        fpage.draw_rect(rect, color=None, fill=bg, width=0, overlay=True)


def _otsu(gray: np.ndarray) -> float:
    """Otsu threshold on a 0-255 grayscale array (pure numpy, no cv2)."""
    hist, _ = np.histogram(gray, bins=256, range=(0, 256))
    total = gray.size
    if total == 0:
        return 128.0
    sum_all = np.dot(np.arange(256), hist)
    w_bg = 0.0
    sum_bg = 0.0
    best_thr, best_var = 128.0, -1.0
    for t in range(256):
        w_bg += hist[t]
        if w_bg == 0:
            continue
        w_fg = total - w_bg
        if w_fg == 0:
            break
        sum_bg += t * hist[t]
        m_bg = sum_bg / w_bg
        m_fg = (sum_all - sum_bg) / w_fg
        var = w_bg * w_fg * (m_bg - m_fg) ** 2
        if var > best_var:
            best_var, best_thr = var, float(t)
    return best_thr


def _synthesize_patch(arr: np.ndarray, rect: fitz.Rect, scale: float) -> np.ndarray:
    """A poor-man's inpaint (section 5.3): remove ink, keep the background.

    1. crop the region        2. Otsu -> ink mask
    3. dilate ink to kill the anti-alias halo
    4. per row, replace ink pixels with the median of that row's NON-ink pixels
       (all-ink rows borrow from the nearest usable row)
    5. box-blur the replaced pixels to hide the seam
    6. blend a per-channel bilinear plane fitted to the four corners, so a
       coloured gradient does not become a flat rectangle.

    Adequate for text on textured/ruled/gradient paper (~90% of non-white
    cases). It cannot recover text over a photograph -- neither can Telea --
    and section 5.4 refuses that case upstream rather than smearing a face.
    """
    h, w = arr.shape[:2]
    x0, y0, x1, y1 = _clamp_px(rect, scale, h, w)
    region = arr[y0:y1, x0:x1].astype(np.float32)
    if region.size == 0:
        return np.full((1, 1, 3), 255, dtype=np.uint8)

    gray = region.mean(axis=2)
    thr = _otsu(gray.astype(np.uint8))
    # Ink is the darker class only if the region is mostly light paper.
    ink = gray < thr if gray.mean() > thr else gray > thr
    ink = _dilate(ink, 2)

    out = region.copy()
    rows = region.shape[0]
    last_good: np.ndarray | None = None
    for r in range(rows):
        row_ink = ink[r]
        non_ink = region[r][~row_ink]
        if non_ink.shape[0] >= 2:
            fill = np.median(non_ink, axis=0)
            last_good = fill
        elif last_good is not None:
            fill = last_good
        else:
            continue
        out[r][row_ink] = fill

    out = _box_blur_masked(out, ink)
    out = _blend_bilinear_plane(out, region)
    return np.clip(out, 0, 255).astype(np.uint8)


def _dilate(mask: np.ndarray, iterations: int) -> np.ndarray:
    """3x3 max-filter dilation, `iterations` times -- widens the ink mask so
    the grey anti-alias fringe around glyphs is treated as ink too."""
    m = mask.copy()
    for _ in range(iterations):
        d = m.copy()
        d[:-1, :] |= m[1:, :]
        d[1:, :] |= m[:-1, :]
        d[:, :-1] |= m[:, 1:]
        d[:, 1:] |= m[:, :-1]
        m = d
    return m


def _box_blur_masked(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """3x3 mean blur, applied ONLY where `mask` is set -- softens the seam
    between replaced and original pixels without smearing genuine detail."""
    padded = np.pad(arr, ((1, 1), (1, 1), (0, 0)), mode="edge")
    acc = np.zeros_like(arr, dtype=np.float32)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            acc += padded[dy:dy + arr.shape[0], dx:dx + arr.shape[1]]
    blurred = acc / 9.0
    out = arr.copy()
    out[mask] = blurred[mask]
    return out


def _blend_bilinear_plane(out: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Fit a per-channel bilinear plane to the region's four corners and pull
    the filled patch a third of the way toward it. On flat paper this is a
    no-op; on a gradient it removes the visible flat-rectangle seam."""
    h, w = out.shape[:2]
    if h < 2 or w < 2:
        return out
    ys = np.linspace(0.0, 1.0, h)[:, None, None]
    xs = np.linspace(0.0, 1.0, w)[None, :, None]
    tl, tr = region[0, 0], region[0, -1]
    bl, br = region[-1, 0], region[-1, -1]
    top = tl * (1 - xs) + tr * xs
    bot = bl * (1 - xs) + br * xs
    plane = top * (1 - ys) + bot * ys
    return out * 0.67 + plane * 0.33
