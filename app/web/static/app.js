/* DocFlow web client.
 *
 * Talks to the public API and nothing else:
 *
 *   POST   /api/v1/documents            upload + start the pipeline   -> {job_id, status}
 *   GET    /api/v1/documents/{id}       poll status/phase/error       -> JobStatusResponse
 *   GET    /api/v1/documents/{id}/download   the rendered PDF (409 until COMPLETED)
 *   DELETE /api/v1/documents/{id}       drop the job and its files
 *
 * The file is previewed locally the moment it is chosen, but nothing is sent
 * anywhere until "Translate" is pressed -- the button starts the work, so it
 * has to be the thing that causes the upload. The server's own contract is
 * that POST /documents *begins processing immediately*, so deferring the POST
 * is what makes the button honest.
 */

// Auth gate: if any API call comes back 401 the session has expired or been
// revoked, so send the user back to the login page. Wrapping fetch once here
// covers every existing call site (uploads, status polling, editor, batches)
// with no per-site change -- same-origin requests already carry the session
// cookie automatically. `<img>`/`<iframe>` loads are unaffected (they don't go
// through fetch), but their routes are gated the same way server-side.
const _origFetch = window.fetch.bind(window);
window.fetch = async (...args) => {
  const response = await _origFetch(...args);
  if (response.status === 401) location.href = "/login";
  return response;
};

const PHASES = [
  ["IDENTIFYING", "Identifying"],
  ["NORMALIZING", "Normalizing"],
  ["UNDERSTANDING", "Understanding"],
  ["PLANNING", "Planning"],
  ["TRANSLATING", "Translating"],
  ["LAYOUT", "Layout"],
  ["RENDERING", "Rendering"],
  ["VALIDATING", "Validating"],
  ["COMPLETED", "Completed"],
];

const POLL_MS = 600;

const LANGUAGES = {
  en: "English", es: "Spanish", fr: "French", de: "German", it: "Italian",
  pt: "Portuguese", nl: "Dutch", ru: "Russian", uk: "Ukrainian", pl: "Polish",
  tr: "Turkish", ar: "Arabic", hi: "Hindi", zh: "Chinese", ja: "Japanese",
  ko: "Korean", el: "Greek", sv: "Swedish", da: "Danish", fi: "Finnish",
  no: "Norwegian", cs: "Czech", ro: "Romanian", hu: "Hungarian", he: "Hebrew",
  vi: "Vietnamese", th: "Thai", id: "Indonesian", ca: "Catalan",
};

const $ = (id) => document.getElementById(id);

const state = {
  file: null,
  jobId: null,
  polling: null,
  objectUrls: [],
  batchId: null,
  batchPolling: null,
  // The target-language code captured at upload time, so download filenames
  // stay honest even if the dropdown changes afterwards.
  targetLang: null,
  // Result editor (human-in-the-loop). `doc` is the editor state the server
  // returned; local edits mutate its blocks AND are recorded in updates/
  // deletes/inserts until "Save & regenerate" round-trips them.
  editor: {
    jobId: null,
    doc: null,
    selected: null,
    updates: new Map(),   // block_id -> edited block (server blocks only)
    deletes: new Set(),   // block ids tombstoned/removed on save
    inserts: [],          // local new blocks (ids "new-N", live in doc.pages too)
    insertSeq: 0,
    dirty: false,
    busy: false,
    placing: null,        // "text" | "image" while click-to-place is armed
    placingAsset: null,   // {assetId, width, height, blobUrl} for an image placement
    returnTo: "single",
  },
};

// A batch is "settled" once every job is terminal; the API summarizes that as
// one of these overall statuses.
const BATCH_TERMINAL = new Set(["COMPLETED", "PARTIAL", "FAILED", "EMPTY"]);

// --- helpers ---------------------------------------------------------

function show(el) { el.classList.remove("hidden"); }
function hide(el) { el.classList.add("hidden"); }

function humanSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

function trackUrl(url) {
  state.objectUrls.push(url);
  return url;
}

function releaseUrls() {
  state.objectUrls.forEach(URL.revokeObjectURL);
  state.objectUrls = [];
}

function languageName(code) {
  if (!code) return null;
  return LANGUAGES[code] || code.toUpperCase();
}

/** The user's target-language choice (the #target-lang dropdown). Read at
 * upload time -- the POST carries it, so it must be settled before then. */
function targetLang() {
  const select = $("target-lang");
  return (select && select.value) || "en";
}

// --- top bar ---------------------------------------------------------

function setStatusChip(text, { busy = false, error = false } = {}) {
  const chip = $("status-chip");
  const dot = $("status-dot");
  chip.classList.remove("hidden");
  chip.classList.add("flex");
  $("status-text").textContent = text;

  chip.classList.toggle("bg-error-container", error);
  chip.classList.toggle("border-error-container", error);
  chip.classList.toggle("bg-primary-container", !error);
  chip.classList.toggle("border-primary-container", !error);

  dot.classList.toggle("bg-error", error);
  dot.classList.toggle("bg-primary", !error);
  dot.classList.toggle("pulse", busy);
}

// --- phase tracker ---------------------------------------------------

function buildPhaseList() {
  const list = $("phase-list");
  list.innerHTML = "";
  for (const [key, label] of PHASES) {
    const li = document.createElement("li");
    li.className = "phase";
    li.dataset.phase = key;
    li.innerHTML = `<span class="phase-dot"></span><span>${label}</span>`;
    list.appendChild(li);
  }
}

/** Paint the tracker from the job's real status. */
function renderPhases(status, errorPhase) {
  const index = PHASES.findIndex(([key]) => key === status);
  const failedAt = errorPhase ? PHASES.findIndex(([key]) => key === errorPhase) : -1;

  PHASES.forEach(([key], i) => {
    const li = $("phase-list").querySelector(`[data-phase="${key}"]`);
    if (!li) return;
    li.classList.remove("active", "done", "failed");

    if (failedAt >= 0 && i === failedAt) li.classList.add("failed");
    else if (failedAt >= 0 && i < failedAt) li.classList.add("done");
    else if (index >= 0 && i < index) li.classList.add("done");
    else if (index >= 0 && i === index) li.classList.add(status === "COMPLETED" ? "done" : "active");
  });

  const done = status === "COMPLETED" ? PHASES.length : Math.max(index, 0);
  $("phase-bar").style.width = `${(done / PHASES.length) * 100}%`;
  $("phase-count").textContent = `${done} / ${PHASES.length}`;

  const label = PHASES.find(([key]) => key === status);
  $("phase-title").textContent = label ? `${label[1]}…` : "Queued…";
}

// --- left pane: the chosen file --------------------------------------

function previewFile(file) {
  state.file = file;

  $("file-chip").textContent = file.name;
  $("original-name").textContent = file.name;
  $("original-meta").textContent = `${humanSize(file.size)} · ${file.type || "unknown type"}`;

  hide($("original-empty"));
  show($("original-viewer"));

  const frame = $("original-frame");
  const imageWrap = $("original-image-wrap");
  const fallback = $("original-fallback");
  [frame, imageWrap, fallback].forEach(hide);

  const url = trackUrl(URL.createObjectURL(file));
  const name = file.name.toLowerCase();

  if (name.endsWith(".pdf")) {
    frame.src = url;
    show(frame);
  } else if (/\.(png|jpe?g)$/.test(name)) {
    $("original-image").src = url;
    show(imageWrap);
  } else {
    // A browser cannot render a DOCX. Say so plainly instead of showing an
    // empty frame and letting the user wonder what broke.
    $("fallback-name").textContent = file.name;
    show(fallback);
  }

  $("translate-btn").disabled = false;
  show($("reset-btn"));
  $("reset-btn").classList.add("flex");
  setStatusChip("Ready to translate");
}

// --- right pane ------------------------------------------------------

function showProgress() {
  hide($("result-empty"));
  hide($("result-viewer"));
  hide($("result-error"));
  show($("result-progress"));
  buildPhaseList();
  renderPhases("QUEUED", null);
}

async function showResult() {
  const response = await fetch(`/api/v1/documents/${state.jobId}/download`);
  if (!response.ok) throw new Error(`download failed (${response.status})`);
  const blob = await response.blob();

  const url = trackUrl(URL.createObjectURL(blob));
  $("result-frame").src = url;

  hide($("result-progress"));
  show($("result-viewer"));

  // The result exists on the server now, so it can be edited in place.
  // Whether it *qualifies* (in-place render path) is the server's call --
  // enterEditor surfaces a 409 as a status-chip message.
  $("edit-btn").disabled = false;
  $("edit-btn").onclick = () => enterEditor(state.jobId, "single", state.file?.name);

  const download = $("download-btn");
  download.disabled = false;
  download.onclick = () => {
    const a = document.createElement("a");
    a.href = url;
    a.download = `${(state.file?.name || "document").replace(/\.[^.]+$/, "")}-${state.targetLang || "en"}.pdf`;
    a.click();
    download.classList.remove("flash");
    void download.offsetWidth;  // restart the animation
    download.classList.add("flash");
  };
}

function showError(job) {
  hide($("result-progress"));
  hide($("result-viewer"));
  show($("result-error"));
  $("error-phase").textContent = job.error_phase ? `Failed during ${job.error_phase}` : "";
  $("error-message").textContent = job.error_message || "The document could not be translated.";
}

// --- the pipeline ----------------------------------------------------

function setTranslating(on) {
  const btn = $("translate-btn");
  btn.disabled = on;
  btn.classList.toggle("working", on);
  $("translate-icon").textContent = on ? "progress_activity" : "bolt";
  $("translate-label").textContent = on ? "Translating…" : "Translate";
  // The language was already sent with the upload; changing the dropdown
  // mid-flight would do nothing, so lock it rather than lie.
  $("target-lang").disabled = on;
}

async function translate() {
  if (!state.file) return;

  setTranslating(true);
  showProgress();
  setStatusChip("Uploading…", { busy: true });

  const body = new FormData();
  body.append("file", state.file);
  state.targetLang = targetLang();
  body.append("target_language", state.targetLang);

  let job;
  try {
    const response = await fetch("/api/v1/documents", { method: "POST", body });
    job = await response.json();
    if (!response.ok) throw new Error(job.detail || `upload rejected (${response.status})`);
  } catch (err) {
    setTranslating(false);
    setStatusChip("Upload failed", { error: true });
    showError({ error_phase: "UPLOAD", error_message: String(err.message || err) });
    return;
  }

  state.jobId = job.job_id;
  poll();
}

function poll() {
  clearInterval(state.polling);
  state.polling = setInterval(async () => {
    let job;
    try {
      const response = await fetch(`/api/v1/documents/${state.jobId}`);
      job = await response.json();
      if (!response.ok) throw new Error(job.detail || "status check failed");
    } catch (err) {
      clearInterval(state.polling);
      setTranslating(false);
      setStatusChip("Lost the job", { error: true });
      showError({ error_phase: null, error_message: String(err.message || err) });
      return;
    }

    renderPhases(job.status, job.error_phase);

    const language = languageName(job.source_language);
    if (language) $("source-lang-text").textContent = language;

    if (job.status === "COMPLETED") {
      clearInterval(state.polling);
      setTranslating(false);
      setStatusChip("Translated", { busy: false });
      try {
        await showResult();
      } catch (err) {
        setStatusChip("Download failed", { error: true });
        showError({ error_phase: "DOWNLOAD", error_message: String(err.message || err) });
      }
      return;
    }

    if (job.status === "FAILED") {
      clearInterval(state.polling);
      setTranslating(false);
      setStatusChip("Failed", { error: true });
      showError(job);
      return;
    }

    const label = PHASES.find(([key]) => key === job.status);
    setStatusChip(label ? label[1] : "Queued", { busy: true });
  }, POLL_MS);
}

// --- batch mode ------------------------------------------------------

function enterBatchMode(count) {
  hide($("single-view"));
  $("batch-view").classList.remove("hidden");
  $("file-chip").textContent = `${count} documents`;
  $("file-chip-icon").textContent = "collections_bookmark";
  show($("reset-btn"));
  $("reset-btn").classList.add("flex");
}

async function startBatch(files) {
  enterBatchMode(files.length);
  // The dropdown lives in the (now hidden) single-view header, so restate the
  // choice here -- the batch header is all the user can see from now on.
  state.targetLang = targetLang();
  $("target-lang").disabled = true;
  $("batch-summary").textContent =
    `${files.length} documents → ${languageName(state.targetLang) || "English"}`;
  setStatusChip("Uploading…", { busy: true });
  setBatchStatus("Uploading…", { busy: true });

  // Optimistic placeholder cards in submission order, so the grid is populated
  // the instant the user drops the files -- before the first status poll.
  renderGrid(files.map((f) => ({ filename: f.name, status: "QUEUED" })));

  const body = new FormData();
  files.forEach((f) => body.append("files", f));
  body.append("target_language", state.targetLang);

  let data;
  try {
    const response = await fetch("/api/v1/batches", { method: "POST", body });
    data = await response.json();
    if (!response.ok) throw new Error(data.detail || `batch upload rejected (${response.status})`);
  } catch (err) {
    setStatusChip("Upload failed", { error: true });
    setBatchStatus(String(err.message || err), { error: true });
    return;
  }

  state.batchId = data.batch_id;
  pollBatch();
}

function pollBatch() {
  clearInterval(state.batchPolling);
  const tick = async () => {
    let data;
    try {
      const response = await fetch(`/api/v1/batches/${state.batchId}`);
      data = await response.json();
      if (!response.ok) throw new Error(data.detail || "batch status failed");
    } catch (err) {
      clearInterval(state.batchPolling);
      setBatchStatus("Lost the batch", { error: true });
      return;
    }

    renderGrid(data.jobs);
    $("batch-summary").textContent =
      `${data.total} documents · ${data.completed} done` + (data.failed ? ` · ${data.failed} failed` : "");
    $("batch-download-btn").disabled = data.completed === 0;

    if (BATCH_TERMINAL.has(data.status)) {
      clearInterval(state.batchPolling);
      const error = data.status === "FAILED";
      const label =
        data.status === "COMPLETED" ? "All translated"
          : data.status === "PARTIAL" ? "Done, with failures"
            : "All failed";
      setStatusChip(label, { error });
      setBatchStatus(label, { error });
    } else {
      setStatusChip(`Processing ${data.completed}/${data.total}`, { busy: true });
      setBatchStatus(`Processing ${data.completed}/${data.total}`, { busy: true });
    }
  };
  tick();
  state.batchPolling = setInterval(tick, POLL_MS);
}

function setBatchStatus(text, { busy = false, error = false } = {}) {
  $("batch-status-text").textContent = text;
  const chip = $("batch-status-chip");
  const dot = $("batch-status-dot");
  chip.classList.toggle("bg-error-container", error);
  chip.classList.toggle("border-error-container", error);
  chip.classList.toggle("bg-primary-container", !error);
  chip.classList.toggle("border-primary-container", !error);
  dot.classList.toggle("bg-error", error);
  dot.classList.toggle("bg-primary", !error);
  dot.classList.toggle("pulse", busy);
}

function renderGrid(jobs) {
  const grid = $("batch-grid");
  const isInitial = grid.children.length === 0;
  grid.innerHTML = jobs.map((j) => cardHtml(j, isInitial)).join("");
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])
  );
}

function phaseLabelFor(status) {
  const found = PHASES.find(([key]) => key === status);
  return found ? found[1] : "Queued";
}

/** One document's card in the batch grid, rebuilt from its polled status. */
function cardHtml(job, isInitial = false) {
  const name = escapeHtml(job.filename || job.job_id || "document");
  const done = job.status === "COMPLETED";
  const failed = job.status === "FAILED";
  const index = PHASES.findIndex(([key]) => key === job.status);
  const pct = done ? 100 : Math.max(4, (Math.max(index, 0) / PHASES.length) * 100);
  const meta = [job.document_type, job.source_type].filter(Boolean).map(escapeHtml).join(" · ") || "queued";

  const badgeClass = done
    ? "bg-primary-container text-on-primary-container"
    : failed
      ? "bg-error-container text-on-error-container"
      : "bg-surface-variant text-on-surface-variant";
  const badgeText = done ? "Done" : failed ? "Failed" : "Working";
  const borderClass = done ? "border-primary" : failed ? "border-error/40" : "border-outline-variant";

  let footer;
  if (done) {
    footer = `<div class="mt-1 flex gap-2">
      <button data-download-job="${job.job_id}" data-name="${name}"
        class="flex-1 flex items-center justify-center gap-1.5 px-3 py-1.5 bg-surface-container-lowest text-primary rounded-md border border-outline-variant text-xs font-medium hover:bg-surface-variant transition-colors">
        <span class="material-symbols-outlined text-[16px]">download</span>Download</button>
      <button data-edit-job="${job.job_id}" data-name="${name}"
        class="flex-1 flex items-center justify-center gap-1.5 px-3 py-1.5 bg-surface-container-lowest text-primary rounded-md border border-outline-variant text-xs font-medium hover:bg-surface-variant transition-colors">
        <span class="material-symbols-outlined text-[16px]">edit</span>Edit</button>
    </div>`;
  } else if (failed) {
    footer = `<div class="mt-1 text-xs text-on-error-container bg-error-container rounded-md px-2.5 py-1.5 break-words">${escapeHtml(job.error_message || "Translation failed")}</div>`;
  } else {
    footer = `<div class="mt-1">
      <div class="h-1 w-full bg-surface-variant rounded-full overflow-hidden">
        <div class="h-full bg-primary rounded-full transition-all duration-500" style="width:${pct}%"></div>
      </div>
      <p class="text-xs text-on-surface-variant mt-1.5">${escapeHtml(phaseLabelFor(job.status))}…</p>
    </div>`;
  }

  const fadeClass = isInitial ? "fade-in " : "";
  return `<div class="${fadeClass}bg-surface-container-lowest border ${borderClass} rounded-lg p-4 flex flex-col gap-2 shadow-sm">
    <div class="flex items-start gap-2">
      <span class="material-symbols-outlined text-[20px] ${failed ? "text-error" : "text-primary"} shrink-0">description</span>
      <div class="min-w-0 flex-1">
        <p class="text-sm font-medium text-on-surface truncate" title="${name}">${name}</p>
        <p class="text-xs text-on-surface-variant truncate">${meta}</p>
      </div>
      <span class="text-[10px] font-semibold uppercase tracking-wider px-2 py-0.5 rounded-full ${badgeClass} shrink-0">${badgeText}</span>
    </div>
    ${footer}
  </div>`;
}

async function downloadJob(jobId, name) {
  const response = await fetch(`/api/v1/documents/${jobId}/download`);
  if (!response.ok) return;
  const blob = await response.blob();
  const url = trackUrl(URL.createObjectURL(blob));
  const a = document.createElement("a");
  a.href = url;
  a.download = `${(name || jobId).replace(/\.[^.]+$/, "")}-${state.targetLang || "en"}.pdf`;
  a.click();
}

async function downloadBatchZip() {
  const response = await fetch(`/api/v1/batches/${state.batchId}/download`);
  if (!response.ok) return;
  const blob = await response.blob();
  const url = trackUrl(URL.createObjectURL(blob));
  const a = document.createElement("a");
  a.href = url;
  a.download = `batch-${state.batchId}.zip`;
  a.click();
}

// --- reset -----------------------------------------------------------

async function reset() {
  clearInterval(state.polling);
  clearInterval(state.batchPolling);

  // Don't leave the job's uploaded file, UDM, plan and PDF on the server.
  if (state.jobId) {
    try {
      await fetch(`/api/v1/documents/${state.jobId}`, { method: "DELETE" });
    } catch (_) { /* best effort: a stale job is the TTL sweep's problem */ }
  }
  // Same for a batch: delete each of its jobs (best effort).
  if (state.batchId) {
    try {
      const response = await fetch(`/api/v1/batches/${state.batchId}`);
      if (response.ok) {
        const data = await response.json();
        await Promise.allSettled(
          data.jobs.map((j) => fetch(`/api/v1/documents/${j.job_id}`, { method: "DELETE" }))
        );
      }
    } catch (_) { /* best effort */ }
  }

  releaseUrls();
  state.file = null;
  state.jobId = null;
  state.batchId = null;
  state.targetLang = null;  // the dropdown keeps its selection -- only the capture resets
  clearEditorState();
  hide($("editor-view"));

  // Restore the single-document view.
  $("batch-view").classList.add("hidden");
  show($("single-view"));
  $("batch-grid").innerHTML = "";
  $("batch-download-btn").disabled = true;
  $("file-chip-icon").textContent = "description";

  $("file-input").value = "";
  $("file-chip").textContent = "No document loaded";
  $("source-lang-text").textContent = "Auto-detect";

  hide($("original-viewer"));
  show($("original-empty"));
  hide($("result-progress"));
  hide($("result-viewer"));
  hide($("result-error"));
  show($("result-empty"));

  $("result-frame").src = "about:blank";
  $("original-frame").src = "about:blank";

  $("download-btn").disabled = true;
  $("edit-btn").disabled = true;
  $("translate-btn").disabled = true;
  setTranslating(false);

  const chip = $("status-chip");
  hide(chip);
  chip.classList.remove("flex");
  const resetBtn = $("reset-btn");
  hide(resetBtn);
  resetBtn.classList.remove("flex");
}

// --- result editor ----------------------------------------------------
//
// Overlay editing of a COMPLETED job's result.pdf (Result Editor plan §5.3).
// Pages are server-rendered PNG previews; blocks are %-positioned overlay
// boxes, so the layout survives any resize with zero scale bookkeeping. Every
// local edit mutates the client copy of the editor state AND is recorded in
// updates/deletes/inserts; "Save & regenerate" POSTs the patch and the server
// re-renders from the pristine source -- the refreshed previews are the truth
// (the in-browser look is only an approximation).

const EDITOR_NEW_TEXT_W = 220;   // pt, default size of an added text box
const EDITOR_NEW_TEXT_H = 40;
const EDITOR_NEW_IMAGE_W = 180;  // pt, default width of an added image

function editorApi(path) {
  return `/api/v1/documents/${state.editor.jobId}/editor${path}`;
}

// --- live preview machinery ---------------------------------------------
//
// Between "the user edits" and "Save & regenerate", the raster preview still
// shows the OLD render -- so every pending edit gets an instant client-side
// approximation: a cover patch (in the SAMPLED paper colour) hides raster ink
// the next render will erase, and a .live-text div shows the new text in the
// same Noto faces the server draws with. The regenerated preview replaces all
// of it on save; this is a visual cue, not the truth.

/** Remember where each block sat in the CURRENT raster, so a later move knows
 * which spot still shows baked-in ink that needs covering. */
function stampRenderedGeometry(doc) {
  for (const page of doc.pages) {
    for (const block of page.blocks) {
      block.__renderedBbox = { ...block.bbox };
    }
  }
}

function blockMoved(block) {
  const r = block.__renderedBbox;
  if (!r) return false; // a local insert: nothing baked into the raster
  const b = block.bbox;
  return (
    Math.abs(b.x0 - r.x0) > 0.01 || Math.abs(b.y0 - r.y0) > 0.01 ||
    Math.abs(b.x1 - r.x1) > 0.01 || Math.abs(b.y1 - r.y1) > 0.01
  );
}

function hasPendingEdit(block) {
  return (
    String(block.id).startsWith("new-") ||
    state.editor.updates.has(block.id) ||
    blockMoved(block)
  );
}

/** Lazily draw the page preview into an offscreen canvas so cover patches can
 * sample the REAL paper colour around a block (cream stays cream). */
function pageCanvas(pageEl) {
  if (pageEl.__pc) return pageEl.__pc;
  const img = pageEl.querySelector("img");
  if (!img || !img.complete || !img.naturalWidth) return null;
  try {
    const canvas = document.createElement("canvas");
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(img, 0, 0);
    pageEl.__pc = { ctx, w: canvas.width, h: canvas.height };
    return pageEl.__pc;
  } catch (_) {
    return null; // canvas unavailable -- covers fall back to white
  }
}

/** Median colour of a probe ring just OUTSIDE the given pt-rect -- the same
 * idea the server's scanned-page cover uses, client-side. */
function sampleBackground(pageEl, page, bbox) {
  const pc = pageCanvas(pageEl);
  if (!pc) return "#ffffff";
  try {
    const sx = pc.w / page.width;
    const sy = pc.h / page.height;
    const pad = 3 * sx;
    const x0 = bbox.x0 * sx, y0 = bbox.y0 * sy, x1 = bbox.x1 * sx, y1 = bbox.y1 * sy;
    const points = [];
    for (let i = 0; i <= 4; i++) {
      const fx = x0 + ((x1 - x0) * i) / 4;
      points.push([fx, y0 - pad], [fx, y1 + pad]);
    }
    points.push([x0 - pad, (y0 + y1) / 2], [x1 + pad, (y0 + y1) / 2]);
    const rs = [], gs = [], bs = [];
    for (const [px, py] of points) {
      const cx = Math.min(Math.max(Math.round(px), 0), pc.w - 1);
      const cy = Math.min(Math.max(Math.round(py), 0), pc.h - 1);
      const d = pc.ctx.getImageData(cx, cy, 1, 1).data;
      rs.push(d[0]); gs.push(d[1]); bs.push(d[2]);
    }
    const median = (a) => a.sort((m, n) => m - n)[Math.floor(a.length / 2)];
    return `rgb(${median(rs)},${median(gs)},${median(bs)})`;
  } catch (_) {
    return "#ffffff";
  }
}

function liveFontFamily(t) {
  return t.family === "serif"
    ? '"DF Noto Serif", Georgia, "Times New Roman", serif'
    : '"DF Noto Sans", Arial, Helvetica, sans-serif';
}

function clearEditorState() {
  const ed = state.editor;
  ed.jobId = null;
  ed.doc = null;
  ed.selected = null;
  ed.updates.clear();
  ed.deletes.clear();
  ed.inserts = [];
  ed.dirty = false;
  ed.busy = false;
  ed.placing = null;
  ed.placingAsset = null;
}

function editorStatus(message, { error = false } = {}) {
  const el = $("editor-status");
  el.textContent = message || "";
  el.classList.toggle("text-error", error);
  el.classList.toggle("text-on-surface-variant", !error);
}

function findEditorBlock(blockId) {
  for (const page of state.editor.doc.pages) {
    const block = page.blocks.find((b) => b.id === blockId);
    if (block) return { block, page };
  }
  return null;
}

function isMovable(block) {
  // Tables are placed per CELL by the renderer, so moving the table BLOCK
  // would change nothing -- the server rejects it; don't offer it.
  return !block.locked && block.type !== "table";
}

async function enterEditor(jobId, returnTo, filename) {
  let doc;
  try {
    const response = await fetch(`/api/v1/documents/${jobId}/editor`);
    doc = await response.json();
    if (!response.ok) throw new Error(doc.detail || `not editable (${response.status})`);
  } catch (err) {
    setStatusChip(String(err.message || err), { error: true });
    return;
  }

  clearEditorState();
  Object.assign(state.editor, { jobId, doc, returnTo });
  stampRenderedGeometry(doc);
  $("editor-file").textContent = filename || jobId;

  hide($("single-view"));
  $("batch-view").classList.add("hidden");
  show($("editor-view"));
  show($("reset-btn"));
  $("reset-btn").classList.add("flex");
  setStatusChip("Editing result");
  editorStatus("");
  renderEditor();
}

function exitEditor() {
  const ed = state.editor;
  if (ed.dirty && !confirm("Discard unsaved changes?")) return;
  const returnTo = ed.returnTo;
  const editedJob = ed.jobId;
  clearEditorState();
  hide($("editor-view"));
  $("editor-pages").innerHTML = "";
  if (returnTo === "batch") {
    $("batch-view").classList.remove("hidden");
  } else {
    show($("single-view"));
    // The result pane still shows the pre-edit blob; refresh it so the
    // iframe and the download button serve what is now on the server.
    if (state.jobId && state.jobId === editedJob) {
      showResult().catch(() => { /* pane keeps the old preview; download still works */ });
    }
  }
}

// --- editor rendering --------------------------------------------------

function renderEditor() {
  const container = $("editor-pages");
  container.innerHTML = "";
  const doc = state.editor.doc;

  for (const page of doc.pages) {
    const pageEl = document.createElement("div");
    pageEl.className = "editor-page";
    pageEl.dataset.pageIndex = page.index;
    pageEl.style.aspectRatio = `${page.width} / ${page.height}`;

    const img = document.createElement("img");
    img.src = editorApi(`/pages/${page.index}/preview?rev=${doc.rev}`);
    img.draggable = false;
    img.alt = `Page ${page.index + 1}`;
    pageEl.appendChild(img);

    const overlay = document.createElement("div");
    overlay.className = "overlay";
    pageEl.appendChild(overlay);
    container.appendChild(pageEl);

    renderOverlays(page, overlay);
    // Once the raster is decoded, re-render the overlays: cover patches can
    // now sample the real paper colour instead of the white fallback.
    img.addEventListener("load", () => renderOverlays(page, overlay), { once: true });
    overlay.addEventListener("pointerdown", (e) => onOverlayPointerDown(e, page, overlay));
    overlay.addEventListener("dblclick", (e) => onOverlayDblClick(e, page, overlay));
  }

  // Trailing result pages beyond the UDM are continuation pages the renderer
  // appended: view-only, regenerated from scratch on every save.
  for (let i = doc.pages.length; i < doc.pdf_page_count; i++) {
    const pageEl = document.createElement("div");
    pageEl.className = "editor-page";
    const img = document.createElement("img");
    img.src = editorApi(`/pages/${i}/preview?rev=${doc.rev}`);
    img.draggable = false;
    img.alt = `Continuation page ${i + 1}`;
    pageEl.appendChild(img);
    const badge = document.createElement("span");
    badge.className = "cont-badge";
    badge.textContent = "Continuation page — regenerated on save";
    pageEl.appendChild(badge);
    container.appendChild(pageEl);
  }

  updateEditorToolbar();
  updateEditorButtons();
}

function positionRect(el, rect, page) {
  el.style.left = `${(rect.x0 / page.width) * 100}%`;
  el.style.top = `${(rect.y0 / page.height) * 100}%`;
  el.style.width = `${((rect.x1 - rect.x0) / page.width) * 100}%`;
  el.style.height = `${((rect.y1 - rect.y0) / page.height) * 100}%`;
}

function positionBox(box, block, page) {
  positionRect(box, block.bbox, page);
}

function renderOverlays(page, overlay) {
  overlay.innerHTML = "";
  const pageEl = overlay.closest(".editor-page");

  const addCover = (rect) => {
    const cover = document.createElement("div");
    cover.className = "block-cover";
    positionRect(cover, rect, page);
    cover.style.background = sampleBackground(pageEl, page, rect);
    overlay.appendChild(cover);
  };

  // Cover patches FIRST (they sit under the interactive boxes): a deleted
  // block's raster ink, and the OLD position of every moved block.
  for (const block of page.blocks) {
    if (state.editor.deletes.has(block.id)) {
      addCover(block.__renderedBbox || block.bbox);
    } else if (blockMoved(block)) {
      addCover(block.__renderedBbox);
    }
  }

  for (const block of page.blocks) {
    if (state.editor.deletes.has(block.id)) continue;
    const box = document.createElement("div");
    box.className = "block-box";
    box.dataset.blockId = block.id;
    if (block.locked) {
      box.classList.add("locked");
      box.title = "Protected artwork (seal/signature/figure) — locked";
    }
    if (block.id === state.editor.selected) box.classList.add("selected");
    positionBox(box, block, page);

    if (block.type === "image" && block.inserted && block.image_asset_id) {
      const img = document.createElement("img");
      img.src = block.__blobUrl || editorApi(`/assets/${block.image_asset_id}`);
      img.draggable = false;
      box.appendChild(img);
    } else if (hasPendingEdit(block) && block.type !== "image" && block.type !== "table") {
      // Instant approximation of the pending edit. An unmoved edited block
      // covers its own raster text (sampled paper colour); a moved or brand
      // new block draws transparently -- the destination's raster is content
      // the user chose to place text over, exactly as the renderer will.
      const t = block.typography || { family: "sans", size: 11, bold: false, italic: false, color_hex: "#000000" };
      const live = document.createElement("div");
      live.className = "live-text";
      if (!String(block.id).startsWith("new-") && !blockMoved(block)) {
        live.style.background = sampleBackground(pageEl, page, block.bbox);
      }
      live.style.fontFamily = liveFontFamily(t);
      live.style.fontSize = `${(t.size / page.width) * 100}cqw`;
      live.style.fontWeight = t.bold ? "700" : "400";
      live.style.fontStyle = t.italic ? "italic" : "normal";
      live.style.color = t.color_hex || "#000000";
      live.textContent = block.translated_text ?? block.text ?? "";
      box.appendChild(live);
    }
    overlay.appendChild(box);
  }
}

function refreshPageOverlay(page) {
  const pageEl = $("editor-pages").querySelector(`[data-page-index="${page.index}"]`);
  if (pageEl) renderOverlays(page, pageEl.querySelector(".overlay"));
}

// --- selection + toolbar ------------------------------------------------

function selectBlock(blockId) {
  state.editor.selected = blockId;
  document.querySelectorAll("#editor-pages .block-box").forEach((el) =>
    el.classList.toggle("selected", el.dataset.blockId === blockId)
  );
  updateEditorToolbar();
}

function updateEditorToolbar() {
  const found = state.editor.selected ? findEditorBlock(state.editor.selected) : null;
  const block = found?.block || null;
  const isText = !!block && !block.locked && block.type !== "image" && block.type !== "table";

  $("font-family-select").disabled = !isText;
  $("font-size-input").disabled = !isText;
  $("bold-toggle").disabled = !isText;
  $("italic-toggle").disabled = !isText;
  $("color-input").disabled = !isText;
  $("delete-block-btn").disabled = !block || block.locked;

  const t = block?.typography;
  if (isText && t) {
    $("font-family-select").value = t.family;
    $("font-size-input").value = t.size;
    $("color-input").value = t.color_hex;
  }
  $("bold-toggle").classList.toggle("bg-primary-container", !!(isText && t && t.bold));
  $("italic-toggle").classList.toggle("bg-primary-container", !!(isText && t && t.italic));
}

function updateEditorButtons() {
  const ed = state.editor;
  $("editor-save-btn").disabled = !ed.dirty || ed.busy;
  $("editor-reset-btn").disabled = ed.busy || !(ed.doc && ed.doc.edited);
  $("tool-add-text").disabled = ed.busy;
  $("tool-add-image").disabled = ed.busy;
}

function markDirty() {
  state.editor.dirty = true;
  updateEditorButtons();
}

function recordBlockEdit(block) {
  // Local inserts carry their state in the block itself; server blocks are
  // recorded so the save patch knows what changed.
  if (!String(block.id).startsWith("new-")) state.editor.updates.set(block.id, block);
  markDirty();
}

function applyTypographyChange(partial) {
  const found = state.editor.selected ? findEditorBlock(state.editor.selected) : null;
  if (!found || found.block.locked || found.block.type === "image" || found.block.type === "table") return;
  const block = found.block;
  block.typography = Object.assign(
    { family: "sans", size: 11, bold: false, italic: false, color_hex: "#000000" },
    block.typography,
    partial
  );
  recordBlockEdit(block);
  refreshPageOverlay(found.page); // instant live preview of the new styling
  updateEditorToolbar();
}

function deleteSelectedBlock() {
  const found = state.editor.selected ? findEditorBlock(state.editor.selected) : null;
  if (!found || found.block.locked) return;
  const { block, page } = found;
  if (String(block.id).startsWith("new-")) {
    // A not-yet-saved insert just goes away.
    page.blocks = page.blocks.filter((b) => b.id !== block.id);
    state.editor.inserts = state.editor.inserts.filter((b) => b.id !== block.id);
  } else {
    state.editor.deletes.add(block.id);
    state.editor.updates.delete(block.id);
  }
  selectBlock(null);
  refreshPageOverlay(page);
  markDirty();
}

// --- pointer interactions ------------------------------------------------

function onOverlayPointerDown(e, page, overlay) {
  if (state.editor.busy) return;

  if (state.editor.placing) {
    placeAt(e, page, overlay);
    return;
  }

  const boxEl = e.target.closest(".block-box");
  if (!boxEl) {
    selectBlock(null);
    return;
  }
  const found = findEditorBlock(boxEl.dataset.blockId);
  if (!found) return;
  const { block } = found;
  if (block.locked) {
    selectBlock(null);
    return;
  }
  selectBlock(block.id);
  if (!isMovable(block)) return;

  // Drag: pointer capture on the box; % positions update live; the block's
  // pt bbox is committed on pointer-up (clamped to the page).
  e.preventDefault();
  const pageEl = overlay.closest(".editor-page");
  const scale = pageEl.getBoundingClientRect().width / page.width; // px per pt
  const startX = e.clientX;
  const startY = e.clientY;
  const ox0 = block.bbox.x0;
  const oy0 = block.bbox.y0;
  const w = block.bbox.x1 - block.bbox.x0;
  const h = block.bbox.y1 - block.bbox.y0;
  let moved = false;

  const onMove = (ev) => {
    const dx = (ev.clientX - startX) / scale;
    const dy = (ev.clientY - startY) / scale;
    if (!moved && Math.abs(dx) < 0.5 && Math.abs(dy) < 0.5) return;
    moved = true;
    const nx0 = Math.min(Math.max(ox0 + dx, 0), page.width - w);
    const ny0 = Math.min(Math.max(oy0 + dy, 0), page.height - h);
    block.bbox = { x0: nx0, y0: ny0, x1: nx0 + w, y1: ny0 + h };
    positionBox(boxEl, block, page);
  };
  const onUp = () => {
    boxEl.removeEventListener("pointermove", onMove);
    if (moved) {
      recordBlockEdit(block);
      // Re-render: a cover patch appears at the OLD position (the raster
      // still shows the text there) and the live text follows the box.
      refreshPageOverlay(page);
    }
  };
  boxEl.setPointerCapture(e.pointerId);
  boxEl.addEventListener("pointermove", onMove);
  boxEl.addEventListener("pointerup", onUp, { once: true });
  boxEl.addEventListener("pointercancel", onUp, { once: true });
}

function onOverlayDblClick(e, page, overlay) {
  if (state.editor.busy || state.editor.placing) return;
  const boxEl = e.target.closest(".block-box");
  if (!boxEl) return;
  const found = findEditorBlock(boxEl.dataset.blockId);
  if (!found || found.block.locked) return;
  const { block } = found;
  if (block.type === "image") return;
  if (block.type === "table") {
    editorStatus("Tables support only delete in this version — select and press the bin.");
    return;
  }
  beginTextEdit(page, block, boxEl, overlay);
}

function beginTextEdit(page, block, boxEl, overlay) {
  const existing = overlay.querySelector(".block-textarea");
  if (existing) existing.remove();

  const pageEl = overlay.closest(".editor-page");
  const scale = pageEl.getBoundingClientRect().width / page.width;
  const t = block.typography || { family: "sans", size: 11, bold: false, italic: false, color_hex: "#000000" };

  const ta = document.createElement("textarea");
  ta.className = "block-textarea";
  ta.style.left = boxEl.style.left;
  ta.style.top = boxEl.style.top;
  ta.style.width = boxEl.style.width;
  ta.style.minHeight = boxEl.style.height;
  // Approximate look; the regenerated preview is the truth (Noto isn't a web
  // font here, so a metric-similar stack stands in).
  ta.style.fontFamily = t.family === "serif" ? "Georgia, 'Times New Roman', serif" : "Arial, Helvetica, sans-serif";
  ta.style.fontSize = `${Math.max(8, t.size * scale)}px`;
  ta.style.fontWeight = t.bold ? "700" : "400";
  ta.style.fontStyle = t.italic ? "italic" : "normal";
  ta.style.color = t.color_hex;
  ta.value = block.translated_text ?? block.text ?? "";

  // The textarea IS the live view while it is open; hide the preview beneath.
  const liveUnder = boxEl.querySelector(".live-text");
  if (liveUnder) liveUnder.style.visibility = "hidden";

  let committed = false;
  const commit = () => {
    if (committed) return;
    committed = true;
    if (ta.value !== (block.translated_text ?? block.text ?? "")) {
      block.translated_text = ta.value; // "" is the erase gesture
      recordBlockEdit(block);
    }
    ta.remove();
    refreshPageOverlay(page); // live preview shows the committed text instantly
  };
  ta.addEventListener("blur", commit);
  ta.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      committed = true;
      ta.remove();
      refreshPageOverlay(page); // restore the (unchanged) live preview
    } else if (ev.key === "Enter" && (ev.ctrlKey || ev.metaKey)) {
      commit();
    }
    ev.stopPropagation();
  });
  ta.addEventListener("pointerdown", (ev) => ev.stopPropagation());

  overlay.appendChild(ta);
  ta.focus();
  ta.select();
}

// --- add text / add image -------------------------------------------------

function armPlacement(kind) {
  state.editor.placing = kind;
  document.querySelectorAll("#editor-pages .editor-page").forEach((el) => el.classList.add("placing"));
  editorStatus(kind === "text" ? "Click on a page to place the text box." : "Click on a page to place the image.");
}

function disarmPlacement() {
  state.editor.placing = null;
  state.editor.placingAsset = null;
  document.querySelectorAll("#editor-pages .editor-page").forEach((el) => el.classList.remove("placing"));
}

function placeAt(e, page, overlay) {
  const rect = overlay.getBoundingClientRect();
  const xPt = ((e.clientX - rect.left) / rect.width) * page.width;
  const yPt = ((e.clientY - rect.top) / rect.height) * page.height;
  const kind = state.editor.placing;
  const asset = state.editor.placingAsset;
  disarmPlacement();

  let w;
  let h;
  let block;
  if (kind === "image" && asset) {
    w = Math.min(EDITOR_NEW_IMAGE_W, page.width - 4);
    h = w * (asset.height / asset.width);
    block = {
      id: `new-${++state.editor.insertSeq}`,
      type: "image",
      page_index: page.index,
      text: null,
      translated_text: null,
      typography: null,
      protected: false,
      inserted: true,
      locked: false,
      image_asset_id: asset.assetId,
      degraded: null,
      __blobUrl: asset.blobUrl,
    };
  } else {
    w = Math.min(EDITOR_NEW_TEXT_W, page.width - 4);
    h = EDITOR_NEW_TEXT_H;
    block = {
      id: `new-${++state.editor.insertSeq}`,
      type: "paragraph",
      page_index: page.index,
      text: "New text",
      translated_text: "New text",
      typography: { family: "sans", size: 11, bold: false, italic: false, color_hex: "#000000" },
      protected: false,
      inserted: true,
      locked: false,
      image_asset_id: null,
      degraded: null,
    };
  }

  const x0 = Math.min(Math.max(xPt - w / 2, 0), page.width - w);
  const y0 = Math.min(Math.max(yPt - h / 2, 0), page.height - h);
  block.bbox = { x0, y0, x1: x0 + w, y1: y0 + h };

  page.blocks.push(block);
  state.editor.inserts.push(block);
  refreshPageOverlay(page);
  selectBlock(block.id);
  markDirty();
  editorStatus("");

  if (kind === "text") {
    const boxEl = $("editor-pages").querySelector(`[data-block-id="${block.id}"]`);
    if (boxEl) beginTextEdit(page, block, boxEl, boxEl.parentElement);
  }
}

async function addImageAsset(file) {
  if (!file) return;
  editorStatus("Uploading image…");
  const body = new FormData();
  body.append("file", file);
  let data;
  try {
    const response = await fetch(editorApi("/assets"), { method: "POST", body });
    data = await response.json();
    if (!response.ok) throw new Error(data.detail || `upload rejected (${response.status})`);
  } catch (err) {
    editorStatus(String(err.message || err), { error: true });
    return;
  }
  // Natural dimensions decide the placed aspect ratio.
  const blobUrl = trackUrl(URL.createObjectURL(file));
  const probe = new Image();
  probe.onload = () => {
    state.editor.placingAsset = {
      assetId: data.asset_id,
      width: probe.naturalWidth || 1,
      height: probe.naturalHeight || 1,
      blobUrl,
    };
    armPlacement("image");
  };
  probe.onerror = () => editorStatus("Could not read that image.", { error: true });
  probe.src = blobUrl;
}

// --- save / reset ----------------------------------------------------------

function setEditorBusy(on, label) {
  state.editor.busy = on;
  const btn = $("editor-save-btn");
  btn.classList.toggle("working", on);
  $("editor-save-label").textContent = on ? (label || "Regenerating…") : "Save & regenerate";
  $("editor-back-btn").disabled = on;
  updateEditorButtons();
}

function buildPatch() {
  const ed = state.editor;
  const updates = [...ed.updates.values()].map((block) => {
    const update = {
      block_id: block.id,
      bbox: { x0: block.bbox.x0, y0: block.bbox.y0, x1: block.bbox.x1, y1: block.bbox.y1 },
    };
    if (block.translated_text !== null && block.translated_text !== undefined) {
      update.translated_text = block.translated_text;
    }
    if (block.typography && block.type !== "image") update.typography = block.typography;
    return update;
  });
  const inserts = ed.inserts.map((block) => ({
    kind: block.type === "image" ? "image" : "text",
    page_index: block.page_index,
    bbox: { x0: block.bbox.x0, y0: block.bbox.y0, x1: block.bbox.x1, y1: block.bbox.y1 },
    text: block.type === "image" ? undefined : (block.translated_text ?? ""),
    typography: block.type === "image" ? undefined : block.typography,
    asset_id: block.type === "image" ? block.image_asset_id : undefined,
  }));
  return { updates, deletes: [...ed.deletes], inserts };
}

async function saveAndRegenerate() {
  const ed = state.editor;
  if (ed.busy || !ed.dirty) return;
  setEditorBusy(true);
  editorStatus("Applying edits and regenerating the PDF…");

  let doc;
  try {
    const response = await fetch(editorApi("/apply"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(buildPatch()),
    });
    doc = await response.json();
    if (!response.ok) throw new Error(doc.detail || `save failed (${response.status})`);
  } catch (err) {
    setEditorBusy(false);
    editorStatus(String(err.message || err), { error: true });
    return;
  }

  ed.doc = doc;
  stampRenderedGeometry(doc); // the fresh raster is the new "rendered" truth
  ed.updates.clear();
  ed.deletes.clear();
  ed.inserts = [];
  ed.selected = null;
  ed.dirty = false;
  setEditorBusy(false);
  editorStatus("Saved — previews show the regenerated PDF.");
  renderEditor();
}

async function resetEdits() {
  const ed = state.editor;
  if (ed.busy) return;
  if (!confirm("Discard ALL edits and restore the pipeline's original output?")) return;
  setEditorBusy(true, "Restoring…");
  editorStatus("Restoring the original result…");

  let doc;
  try {
    const response = await fetch(editorApi("/reset"), { method: "POST" });
    doc = await response.json();
    if (!response.ok) throw new Error(doc.detail || `reset failed (${response.status})`);
  } catch (err) {
    setEditorBusy(false);
    editorStatus(String(err.message || err), { error: true });
    return;
  }

  ed.doc = doc;
  stampRenderedGeometry(doc); // the fresh raster is the new "rendered" truth
  ed.updates.clear();
  ed.deletes.clear();
  ed.inserts = [];
  ed.selected = null;
  ed.dirty = false;
  setEditorBusy(false);
  editorStatus("Restored the pipeline's original output.");
  renderEditor();
}

// --- wiring ----------------------------------------------------------

function handleFiles(fileList) {
  const files = Array.from(fileList || []);
  if (files.length === 0) return;
  // One file -> the existing single-document flow; several -> a batch.
  if (files.length > 1) startBatch(files);
  else previewFile(files[0]);
}

$("file-input").addEventListener("change", (e) => handleFiles(e.target.files));
$("batch-download-btn").addEventListener("click", downloadBatchZip);
$("batch-grid").addEventListener("click", (e) => {
  const editButton = e.target.closest("[data-edit-job]");
  if (editButton) {
    enterEditor(editButton.getAttribute("data-edit-job"), "batch", editButton.getAttribute("data-name"));
    return;
  }
  const button = e.target.closest("[data-download-job]");
  if (button) downloadJob(button.getAttribute("data-download-job"), button.getAttribute("data-name"));
});

const dropzone = $("dropzone");
["dragenter", "dragover"].forEach((type) =>
  dropzone.addEventListener(type, (e) => {
    e.preventDefault();
    dropzone.classList.add("dragging");
  })
);
["dragleave", "drop"].forEach((type) =>
  dropzone.addEventListener(type, (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragging");
  })
);
dropzone.addEventListener("drop", (e) => handleFiles(e.dataTransfer.files));

$("translate-btn").addEventListener("click", translate);
$("reset-btn").addEventListener("click", reset);

// Auth: show who is signed in, and wire the sign-out button.
$("logout-btn").addEventListener("click", async () => {
  try { await _origFetch("/api/v1/auth/logout", { method: "POST" }); } catch (_) { /* clear locally anyway */ }
  location.href = "/login";
});
_origFetch("/api/v1/auth/me")
  .then((r) => (r.ok ? r.json() : null))
  .then((data) => { if (data && data.username) $("account-name").textContent = data.username; })
  .catch(() => { /* best-effort: the header name just stays blank */ });

// Result editor wiring.
$("editor-back-btn").addEventListener("click", exitEditor);
$("editor-save-btn").addEventListener("click", saveAndRegenerate);
$("editor-reset-btn").addEventListener("click", resetEdits);
$("tool-add-text").addEventListener("click", () => armPlacement("text"));
$("tool-add-image").addEventListener("click", () => $("editor-image-input").click());
$("editor-image-input").addEventListener("change", (e) => {
  addImageAsset(e.target.files?.[0]);
  e.target.value = "";
});
$("delete-block-btn").addEventListener("click", deleteSelectedBlock);
$("font-family-select").addEventListener("change", (e) => applyTypographyChange({ family: e.target.value }));
$("font-size-input").addEventListener("change", (e) => {
  const size = parseFloat(e.target.value);
  if (Number.isFinite(size)) applyTypographyChange({ size: Math.min(200, Math.max(1, size)) });
});
$("bold-toggle").addEventListener("click", () => {
  const found = state.editor.selected ? findEditorBlock(state.editor.selected) : null;
  if (found?.block?.typography) applyTypographyChange({ bold: !found.block.typography.bold });
});
$("italic-toggle").addEventListener("click", () => {
  const found = state.editor.selected ? findEditorBlock(state.editor.selected) : null;
  if (found?.block?.typography) applyTypographyChange({ italic: !found.block.typography.italic });
});
$("color-input").addEventListener("input", (e) => applyTypographyChange({ color_hex: e.target.value }));
document.addEventListener("keydown", (e) => {
  // Delete key removes the selection -- but never while typing in a field.
  if (e.key !== "Delete" || state.editor.busy) return;
  const tag = document.activeElement?.tagName;
  if (tag === "TEXTAREA" || tag === "INPUT" || tag === "SELECT") return;
  if (!$("editor-view").classList.contains("hidden") && state.editor.selected) deleteSelectedBlock();
});

buildPhaseList();

// Deep link: /#edit=<job_id> opens the editor for an existing COMPLETED job
// directly -- the manual-testing entry point, and handy after a reload.
{
  const match = location.hash.match(/^#edit=([\w-]+)/);
  if (match) {
    state.jobId = match[1];
    enterEditor(match[1], "single", null);
  }
}
