# legacy/ — archived V1 code (not part of the running project)

This folder holds code from DocFlow's **V1** pipeline that the **V2** app no
longer uses. It is kept for reference and easy revert. **Nothing here is
imported by the running app, and pytest does not collect it** (see
`pytest.ini` → `norecursedirs = legacy`).

## What's here and why it was retired

### `pipeline/normalize/` — the V1 Tesseract/img2table OCR stack
| File | Was | Replaced in V2 by |
|------|-----|-------------------|
| `ocr.py` | Tesseract OCR engine (OpenCV preprocessing, `pytesseract`) | `app/services/ocr/` (Textract/Azure) + `app/pipeline/normalize/ocr_mapper.py` |
| `table_detector.py` | `img2table` table detection | Textract/Azure `TABLES` (real merged cells) |
| `pdf_scanned.py` | scanned-PDF → UDM via Tesseract | `app/pipeline/normalize/pdf_router.py` + `pdf_textract.py` |
| `image.py` | standalone image → UDM via Tesseract | image uploads are wrapped to a one-page PDF by `source_pdf.py`, then Textract'd |

> The one still-useful piece of `image.py`, its page-geometry helper, was
> extracted to the LIVE `app/pipeline/normalize/image_geometry.py`
> (`page_geometry`) before archiving — `source_pdf.wrap_image_as_pdf` uses it.
> `image.py` here keeps its own copy so this archive stays self-contained.

### `pipeline/translation_backend.py`
A thin re-export shim of `app.services.llm`, kept only for backward-compatible
imports. Live code and tests now import from `app.services.llm` directly.

### `services/llm/groq_backend.py` — the retired Groq LLM provider
The Groq translation backend, removed from the pipeline (the running app uses
**OpenAI** by default, or **Gemini**). It was a peer of
`app/services/llm/{openai,gemini}_backend.py`; nothing about the swappable
provider seam changed, so re-adding Groq later is the same ~40-line pattern.

### `tests/`
The unit tests for the modules above (`test_ocr.py`, `test_normalize_image.py`,
`test_normalize_pdf_scanned.py`, and `test_translation_backend.py` — the Groq
failure-classification test). They import the old `app.*` paths and will not run
as-is; they are archived alongside the code they test.

### `requirements-legacy.txt`
Python deps dropped from the main `requirements.txt`: the V1-only
`pytesseract` / `img2table` / `opencv-contrib-python`, and `groq` (retired LLM
provider).

## Reverting a module to live use
1. Move the module(s) back to `app/pipeline/normalize/` (move the whole
   Tesseract set together — they import each other).
2. `pip install -r legacy/requirements-legacy.txt` (plus the Tesseract host
   binary for `pytesseract`).
3. Re-wire it in `app/pipeline/orchestrator.py` (`_normalizer_for` /
   `_run_normalize_phase`), and move its test back under `tests/`.

## What was NOT retired (still LIVE in V2)
The V1 **ReportLab renderer** (`app/pipeline/render.py`, `layout.py`,
`validate.py`, `services/font_manager.py`, `services/text_metrics.py`, and the
`reportlab` dependency) stays in the main tree: it is the live fallback that
renders **DOCX uploads when LibreOffice is not installed**.
