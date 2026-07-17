# Golden Fixture Corpus (V2 plan, Section 11)

Regenerate with `python tests/fixtures/make_corpus.py` — deterministic (no
dates, no randomness), pure PyMuPDF + PIL, costs nothing, never touches AWS.

Each fixture targets one specific V2 behaviour, verified against the probe /
router / language gate at generation time:

| fixture | targets | expected behaviour |
|---|---|---|
| `transcript_tables.pdf` | probe + merged-cell mapping | grid drawn as thin FILLED RECTS (the signal `find_tables` alone misses) + merged header row → routes to Textract |
| `certificate_seal.pdf` | `originals_preserved` | vector seal (28 drawings) + raster signature → both must survive the render pixel-identical |
| `sop_native_prose.pdf` | cost regression | 2 pages plain prose → must SKIP Textract on every page |
| `hybrid_native_scanned.pdf` | the hybrid-PDF bug (§6.1) | page 0 raster-only (scan), page 1 native → router must split: page 0 → Textract, page 1 → PyMuPDF |
| `non_latin.pdf` | ingest gate (§8.1) | predominantly non-Latin → clean 422 rejection, never garbage. Generator embeds Devanagari when a system font carries it, else Cyrillic (both gated). `test_docs/hindi_sop.pdf` is the real-world Devanagari regression. |
| `watermark_text.pdf` | watermark preservation (§5.4) | diagonal rotated "COPIA" behind body text → `apply_redactions` would silently delete it; the renderer's capture/re-insert pass must keep it |

Pre-existing unit-test fixtures (not part of the golden corpus):
`native_with_background.pdf`, `ocr_scan.pdf`, `pure_scan.pdf`.

Still to add, per the plan's full wish-list: a real-world DOCX, a
password-protected/corrupt PDF negative test, and a document long enough to
force multi-unit chunking in Phase 4/5.
