# DocTranslator (DocFlow)

Translate a **PDF, DOCX, or image** into another language while **preserving the
original layout**. Instead of redrawing the document onto a blank page,
DocTranslator reads the document's structure, translates the text, and edits the
translation **back onto the original pages in place** — so seals, logos, tables,
signatures, stamps and background artwork are kept exactly as they were, not
approximated.

A finished translation can be fine-tuned in a browser-based **result editor**,
and the whole app sits behind a **login gate**.

---

## Features

- **Layout-preserving translation** — edits the source PDF in place with PyMuPDF
  (redact the source text, draw the translation, leave everything else untouched).
- **Any common input** — native PDFs, scanned PDFs, DOCX, and images (PNG/JPG/TIFF).
- **Swappable OCR** — Amazon **Textract** or Azure **Document Intelligence** for
  scanned/complex pages (`OCR_PROVIDER`).
- **Swappable LLM** — **OpenAI** or **Gemini** for translation (`LLM_PROVIDER`).
- **7 target languages** — English (default), French, Portuguese, Spanish,
  Turkish, German, Italian (chosen per-upload in the UI).
- **Batch mode** — drop several files at once; download all results as a ZIP.
- **Result editor** — move/retype text, change font/size/style/color, add text
  boxes or images, then regenerate — with zero re-OCR / re-translation cost.
- **Authentication** — DB-backed session login; a demo account is seeded at startup.

## How it works (the pipeline)

Upload → an 8-phase pipeline (`app/pipeline/orchestrator.py`):

1. **Identify** the real source type (native PDF / scanned PDF / DOCX / image).
2. **Normalize** to a Unified Document Model (UDM): native PDFs are read
   directly; scanned/complex pages and images go through the configured OCR
   provider; **DOCX is converted to PDF via LibreOffice** (see below).
3. **Understand** — detect language, fix reading order, find sections.
4. **Plan** — group text into translation units and extract entities that must
   survive verbatim (dates, numbers, emails, URLs).
5. **Translate** — via the configured LLM, with structured output validated
   against the document model.
6. **Layout** — fit the (often longer) translated text back into place.
7. **Render in place** — edit the original PDF (`app/pipeline/render_inplace/`).
8. **Validate** — verify the rendered PDF faithfully represents the UDM.

Only Latin-script source languages are accepted (the OCR providers' coverage);
non-Latin documents are rejected early with a clear error rather than garbled.

---

## Prerequisites

- **Python 3.11** (developed against 3.11.9).
- **Provider credentials** for the OCR and LLM providers you enable (AWS /
  Azure / OpenAI / Gemini keys — see [Configuration](#configuration)).
- **LibreOffice** — *optional but recommended* for DOCX; see
  [LibreOffice (for DOCX)](#libreoffice-for-docx). (Already bundled in the
  Docker image — only needed for a local, non-Docker run.)

## Setup & run

**Windows (PowerShell):**

```powershell
python -m venv venv
venv\Scripts\pip install -r requirements.txt
Copy-Item .env.example .env      # then edit .env (see Configuration)
venv\Scripts\uvicorn app.main:app --reload
```

**macOS / Linux:**

```bash
python3 -m venv venv
venv/bin/pip install -r requirements.txt
cp .env.example .env             # then edit .env (see Configuration)
venv/bin/uvicorn app.main:app --reload
```

Then open <http://localhost:8000> and sign in with the seeded demo credentials
(**`demo` / `demo1234`** by default; override with `DEMO_USERNAME`/`DEMO_PASSWORD`).

### Using it

1. Sign in.
2. Drag a document onto the dropzone (or pick several for a **batch**).
3. Choose the **target language** from the dropdown.
4. Click **Translate** and watch the phase tracker.
5. Optionally click **Edit result** to tweak the output, then **Save & regenerate**.
6. **Download** the translated PDF (or the batch ZIP).

### Run with Docker

The repo ships a `Dockerfile` (Python 3.11-slim with **LibreOffice baked in**,
runs as a non-root user, healthcheck on `/api/v1/health`). Build and run:

```bash
docker build -t doctranslator .

docker run -p 8000:8000 --env-file .env \
  -e DB_PATH=/app/data/docflow.db \
  -v doctranslator_db:/app/data \
  -v doctranslator_storage:/app/storage \
  doctranslator
```

- `--env-file .env` supplies the provider keys and settings (the image ships no
  secrets — see [Configuration](#configuration)).
- The two volumes persist the SQLite DB and rendered results across restarts;
  `DB_PATH` moves the DB onto the mounted `data` volume. The image pre-creates
  and owns these dirs so the non-root user can write to them.
- DOCX conversion works out of the box — no host LibreOffice install needed.

Then open <http://localhost:8000> and sign in with the demo credentials.

---

## Configuration

All configuration is via environment variables in `.env` (loaded by
`app/core/config.py`; copy `.env.example` and fill in). Highlights:

| Variable | What it does | Default |
|---|---|---|
| `LLM_PROVIDER` | `openai` or `gemini` | `openai` |
| `OPENAI_API_KEY` / `OPENAI_MODEL` / `OPENAI_FALLBACK_MODEL` | OpenAI provider config | — / `gpt-4o-mini` / `gpt-4o` |
| `GEMINI_API_KEY` / `GEMINI_MODEL` / `GEMINI_FALLBACK_MODEL` | Gemini provider config | — |
| `OCR_PROVIDER` | `textract` or `azure` | `textract` |
| `AWS_REGION` / `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` | Textract credentials | `ap-south-1` / — / — |
| `AZURE_DI_ENDPOINT` / `AZURE_DI_KEY` | Azure Document Intelligence | — |
| `SOFFICE_CMD` | Path to LibreOffice `soffice` (else auto-detected) | — |
| `SESSION_TTL_HOURS` / `SESSION_COOKIE_SECURE` | Login session lifetime / HTTPS-only cookie | `24` / `false` |
| `DEMO_USERNAME` / `DEMO_PASSWORD` | Seeded demo login | `demo` / `demo1234` |
| `MAX_UPLOAD_MB` / `MAX_OCR_PAGES` | Upload size / page-count caps | `25` / `100` |

Only the providers you actually select need credentials — the others' SDKs are
imported lazily and can be ignored. Set `SESSION_COOKIE_SECURE=true` behind HTTPS.

### LibreOffice (for DOCX)

**Why it's needed.** A DOCX has no fixed pages — the layout is only realized
when something *renders* it. DocTranslator's renderer edits a **PDF** in place,
so a DOCX must first become a PDF whose pages are exactly what gets edited. It
uses LibreOffice (headless `soffice --convert-to pdf`) for this, because
LibreOffice paginates a DOCX the way a word processor actually would — matching
the pages the translation is then drawn onto. (PDF and image uploads do **not**
need LibreOffice.)

**If LibreOffice is absent**, DOCX still works via a built-in fallback (the
legacy ReportLab renderer that redraws onto a blank canvas), but at **lower
fidelity** — complex formatting is approximated. Installing LibreOffice is
strongly recommended for good DOCX results.

**Install:**

- **Windows** — download and run the installer from
  <https://www.libreoffice.org/download/>. Auto-detected at
  `C:\Program Files\LibreOffice\program\soffice.exe`.
- **macOS** — `brew install --cask libreoffice` (or the download page).
  Auto-detected at `/Applications/LibreOffice.app/Contents/MacOS/soffice`.
- **Debian / Ubuntu** — `sudo apt-get install libreoffice`
  (a smaller install: `sudo apt-get install libreoffice-writer`).
  Auto-detected at `/usr/bin/soffice`.

DocTranslator auto-detects `soffice`/`libreoffice` on `PATH` and the standard
install locations above. If yours is elsewhere, set `SOFFICE_CMD` in `.env` to
the full path of the `soffice` executable.

---

## Tests

```bash
venv/bin/pytest tests/           # Windows: venv\Scripts\pytest tests/
```

The suite is offline by design — a fake LLM backend stands in for the real
providers, so unit/most integration tests never call a paid API. (A few
scanned-document integration tests exercise the real OCR path and need provider
credentials; skip them if you have none.) Archived legacy code under `legacy/`
is not collected.

---

## Project layout

```
app/
  api/        FastAPI routers (documents, batches, editor, auth, web) + deps/schemas
  core/       config, db, security, exceptions, languages, logging
  models/     UDM + SQLModel tables (Job, Batch, User, AuthSession)
  pipeline/   the 8 phases; normalize/ (PDF/DOCX/image → UDM); render_inplace/
  services/   ocr/ (Textract, Azure) · llm/ (OpenAI, Gemini) · storage, editor, jobs, auth
  web/        single-page client (templates/ + static/)
assets/fonts/ bundled Noto fonts the renderer embeds
test_docs/    sample corpus
tests/        unit + integration
legacy/       archived code (V1 Tesseract OCR stack, retired Groq provider, old docs)
```

> **`legacy/`** holds retired code kept for reference/revert — the V1
> Tesseract/img2table OCR stack and the removed Groq LLM provider. It is not
> imported by the app and not collected by pytest. Note the **V1 ReportLab
> renderer stays live** in `app/` as the DOCX-without-LibreOffice fallback
> described above. See `legacy/README.md`.
