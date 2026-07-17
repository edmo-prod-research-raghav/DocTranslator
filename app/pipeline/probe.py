"""The structural probe -- per-page native vs. Textract routing (Section 6.2).

Deterministic, PyMuPDF-only, per page. No LLM, no network, no new failure mode.
It answers one question about a NATIVE page (scanned pages skip it and go to
Textract unconditionally): is this page structurally complex enough -- a table,
a form, a multi-column layout -- that PyMuPDF's own extraction would shred it,
so it is worth the ~2.5c to send it to Textract for real structure?

WHY NOT AN LLM CLASSIFIER as the gate (Section 6.2): document TYPE is a
stereotype; structure is a FACT. An essay with an appendix table exists; an LOR
on letterhead with a grades table exists. And an LLM gate would put a network
call (and a new outage mode) on the critical path before extraction. The probe
reads structure directly from the page, for free.

POLICY: FAIL TOWARD TEXTRACT. The costs are wildly asymmetric -- a page wrongly
sent to Textract wastes ~2.5c, a page wrongly kept native ships a SHREDDED table
to a customer. So any single HARD signal forces Textract on its own, an
unhandled exception in the probe forces Textract, and the soft score only has to
reach the threshold to tip.

    HARD signals (any one forces Textract):
        - a find_tables() hit
        - a >=2x2 ruled grid (from thin FILLED RECTANGLES -- see below)
        - >= 4 aligned text columns
        - any rotated text (a table's vertical column headers)

    NON-OBVIOUS SIGNAL -- ruling lines as filled rects: real-world forms
    overwhelmingly draw their grids as 0.5pt-tall FILLED RECTANGLES, which
    find_tables(strategy="lines") MISSES ENTIRELY. That is exactly the page we
    cannot afford to miss, so the drawings signal is NOT redundant with the
    find_tables signal.

The signals dict is logged for every page from day one -- that dict IS the
calibration dataset. PROBE_THRESHOLD and PROBE_FORCE (always|never|auto) are in
config so the soft threshold can be tuned, and the whole probe A/B'd or forced,
without a code change. Calibrate the threshold against ~50 labelled pages before
trusting the soft score.
"""

from dataclasses import dataclass, field

import fitz  # PyMuPDF
from loguru import logger

from app.core.config import settings

# A drawing counts as a ruling line if one side is <= this (points) and the
# other is long -- i.e. a thin filled bar, how forms actually draw grid rules.
_RULE_THICKNESS_PT = 2.5
_RULE_MIN_LENGTH_PT = 20.0

# x0 values are binned to this width (points) to cluster text into columns.
_COLUMN_BIN_PT = 10.0
_COLUMN_MIN_SPANS = 3  # a bin needs at least this many spans to be a "column"

# A span this short (stripped characters) is a stub -- grids are full of them,
# prose is not.
_SHORT_SPAN_CHARS = 3

# A line whose direction deviates from horizontal by more than this is "rotated".
_ROTATION_TOLERANCE = 0.05

# HARD-signal thresholds.
_HARD_COLUMNS = 4
_HARD_RULES_PER_AXIS = 2  # >=2 horizontal AND >=2 vertical rules == a grid


@dataclass
class ProbeResult:
    needs_ocr: bool
    reason: str
    signals: dict = field(default_factory=dict)


def probe_page(page: fitz.Page, threshold: float | None = None) -> ProbeResult:
    """Decide whether a NATIVE page should be routed to Textract.

    Honours PROBE_FORCE first (always|never|auto); in auto mode collects the
    structural signals and applies the fail-toward-Textract policy. Any error is
    itself a route-to-Textract signal -- the probe never blocks extraction."""
    force = (settings.PROBE_FORCE or "auto").strip().lower()
    if force == "always":
        return ProbeResult(True, "PROBE_FORCE=always", {"force": "always"})
    if force == "never":
        return ProbeResult(False, "PROBE_FORCE=never", {"force": "never"})

    threshold = settings.PROBE_THRESHOLD if threshold is None else threshold

    try:
        signals = _collect_signals(page)
    except Exception as exc:  # a broken page is a reason to use Textract, not to crash
        logger.warning(f"probe error on page {getattr(page, 'number', '?')} ({exc}); routing to Textract")
        return ProbeResult(True, f"probe error: {exc}", {"error": str(exc)})

    logger.info(f"probe page {getattr(page, 'number', '?')}: {signals}")

    # --- HARD signals: any one forces Textract ---
    if signals["find_tables"] > 0:
        return ProbeResult(True, f"find_tables hit ({signals['find_tables']})", signals)
    if signals["h_rules"] >= _HARD_RULES_PER_AXIS and signals["v_rules"] >= _HARD_RULES_PER_AXIS:
        return ProbeResult(True, f"ruled grid ({signals['h_rules']}x{signals['v_rules']} rules)", signals)
    if signals["aligned_columns"] >= _HARD_COLUMNS:
        return ProbeResult(True, f"{signals['aligned_columns']} aligned columns", signals)
    if signals["rotated_lines"] > 0:
        return ProbeResult(True, f"rotated text ({signals['rotated_lines']} line(s))", signals)

    # --- SOFT score ---
    score = _soft_score(signals)
    signals["soft_score"] = round(score, 3)
    if score >= threshold:
        return ProbeResult(True, f"soft score {score:.2f} >= {threshold}", signals)
    return ProbeResult(False, f"soft score {score:.2f} < {threshold}", signals)


def _collect_signals(page: fitz.Page) -> dict:
    data = page.get_text("dict")
    spans = [
        span
        for block in data.get("blocks", [])
        if block.get("type") == 0
        for line in block.get("lines", [])
        for span in line.get("spans", [])
        if span.get("text", "").strip()
    ]
    lines = [
        line
        for block in data.get("blocks", [])
        if block.get("type") == 0
        for line in block.get("lines", [])
    ]

    total_spans = len(spans)
    short_spans = sum(1 for s in spans if len(s["text"].strip()) <= _SHORT_SPAN_CHARS)
    short_span_ratio = short_spans / total_spans if total_spans else 0.0

    rotated_lines = sum(1 for line in lines if _is_rotated(line.get("dir", (1.0, 0.0))))

    # Column clustering on span x0.
    bins: dict[int, int] = {}
    for span in spans:
        key = int(span["bbox"][0] // _COLUMN_BIN_PT)
        bins[key] = bins.get(key, 0) + 1
    aligned_columns = sum(1 for count in bins.values() if count >= _COLUMN_MIN_SPANS)

    h_rules, v_rules = _rule_counts(page)

    try:
        find_tables = len(page.find_tables().tables)
    except Exception:
        find_tables = 0

    page_area = page.rect.width * page.rect.height
    image_area = sum(
        max(0.0, b["bbox"][2] - b["bbox"][0]) * max(0.0, b["bbox"][3] - b["bbox"][1])
        for b in data.get("blocks", [])
        if b.get("type") == 1
    )
    image_area_fraction = (image_area / page_area) if page_area > 0 else 0.0

    return {
        "spans": total_spans,
        "short_span_ratio": round(short_span_ratio, 3),
        "rotated_lines": rotated_lines,
        "aligned_columns": aligned_columns,
        "h_rules": h_rules,
        "v_rules": v_rules,
        "find_tables": find_tables,
        "image_area_fraction": round(image_area_fraction, 3),
    }


def _is_rotated(direction) -> bool:
    try:
        dx, dy = float(direction[0]), float(direction[1])
    except (TypeError, ValueError, IndexError):
        return False
    return abs(dy) > _ROTATION_TOLERANCE or dx < 1.0 - _ROTATION_TOLERANCE


def _rule_counts(page: fitz.Page) -> tuple[int, int]:
    """Count thin FILLED rectangles acting as horizontal/vertical ruling lines --
    the grid signal find_tables misses."""
    horizontal = 0
    vertical = 0
    try:
        drawings = page.get_drawings()
    except Exception:
        return 0, 0
    for drawing in drawings:
        if drawing.get("fill") is None:
            continue
        rect = fitz.Rect(drawing["rect"])
        width, height = rect.width, rect.height
        if height <= _RULE_THICKNESS_PT and width >= _RULE_MIN_LENGTH_PT:
            horizontal += 1
        elif width <= _RULE_THICKNESS_PT and height >= _RULE_MIN_LENGTH_PT:
            vertical += 1
    return horizontal, vertical


def _soft_score(signals: dict) -> float:
    """A weighted blend of the sub-threshold structural signals, in ~[0,1]. Rough
    by design -- it exists to tip genuinely borderline pages toward Textract, and
    the weights are meant to be recalibrated against a labelled corpus."""
    def clamp(value: float) -> float:
        return max(0.0, min(value, 1.0))

    return (
        0.5 * clamp(signals["short_span_ratio"] / 0.4)
        + 0.4 * clamp((signals["aligned_columns"] - 1) / 3.0)
        + 0.3 * clamp(signals["image_area_fraction"] / 0.4)
        + 0.3 * clamp((signals["h_rules"] + signals["v_rules"]) / 6.0)
    )
