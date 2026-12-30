// DocProof page. All document and model text is shown with textContent, never as
// HTML, so text such as "<script>" in a document is displayed, not run.

const form = document.getElementById("ask-form");
const button = document.getElementById("ask-button");
const errorBox = document.getElementById("error");
const resultBox = document.getElementById("result");

const STATUS_LABELS = {
  verified: "VERIFIED: every quote was found in its passage",
  unverified: "UNVERIFIED: a quote is missing or was not found",
  not_found: "NOT FOUND: the passages do not contain the answer",
  search_only: "SEARCH ONLY: no API key, so no AI answer",
};

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function showError(message) {
  resultBox.hidden = true;
  errorBox.textContent = message;
  errorBox.hidden = false;
}

function showPassages(passages) {
  const list = document.getElementById("passages");
  list.replaceChildren();
  for (const p of passages) {
    const item = el("li");
    item.append(el("div", "source", `[${p.id}] ${p.source}`), el("div", "text", p.text));
    list.append(item);
  }
}

function showResult(data) {
  const kind = data.kind === "search_only" ? "search_only" : data.status;
  const status = document.getElementById("status");
  status.textContent = STATUS_LABELS[kind];
  status.className = `status ${kind}`;

  const answer = document.getElementById("answer");
  const problem = document.getElementById("problem");
  const citations = document.getElementById("citations");
  citations.replaceChildren();

  if (data.kind === "search_only") {
    answer.textContent = "Showing the best matching passages (keyword search).";
    problem.textContent = "";
    document.getElementById("citations-title").hidden = true;
    document.getElementById("passages-box").open = true;
    document.getElementById("meta").textContent = "";
  } else {
    answer.textContent = data.answer ?? "(not found in the passages)";
    problem.textContent = data.problem ? `Why: ${data.problem}` : "";
    document.getElementById("citations-title").hidden = data.citations.length === 0;
    for (const c of data.citations) {
      const item = el("li", c.ok ? "ok" : "fail");
      item.append(
        el("span", "mark", c.ok ? "OK" : "FAIL"),
        el("span", "source", ` [${c.id}] ${c.source ?? "unknown passage"} `),
        el("q", null, c.quote),
        el("span", "reason", ` (${c.reason})`),
      );
      citations.append(item);
    }
    document.getElementById("passages-box").open = false;
    document.getElementById("meta").textContent =
      `${data.search_mode} search, prompt ${data.prompt}, ${data.chat_model}`;
  }
  showPassages(data.passages);
  errorBox.hidden = true;
  resultBox.hidden = false;
}

async function ask(question) {
  button.disabled = true;
  button.textContent = "Asking...";
  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        prompt: document.getElementById("prompt").value,
        mode: document.getElementById("mode").value || null,
      }),
    });
    const data = await response.json();
    if (!response.ok) {
      const detail = typeof data.detail === "string" ? data.detail : "The question must be 1 to 500 characters.";
      showError(detail);
      return;
    }
    showResult(data);
  } catch {
    showError("Could not reach the DocProof server. Is `docproof serve` still running?");
  } finally {
    button.disabled = false;
    button.textContent = "Ask";
  }
}

// --- documents: what is being searched, uploads and the sample documents ---------

const uploadForm = document.getElementById("upload-form");
const uploadButton = document.getElementById("upload-button");
const samplesButton = document.getElementById("samples-button");
const uploadStatus = document.getElementById("upload-status");

async function loadSources() {
  const box = document.getElementById("sources");
  try {
    const data = await (await fetch("/api/documents")).json();
    if (data.sources.length === 0) {
      box.textContent = "No documents indexed yet. Upload a file or use the sample documents.";
      return;
    }
    const names = data.sources.map((s) => `${s.source} (${s.chunks} chunks)`);
    box.textContent = `Searching: ${names.join(", ")}`;
  } catch {
    box.textContent = "Could not load the document list.";
  }
}

function showUploadStatus(message, isError) {
  uploadStatus.textContent = message;
  uploadStatus.className = isError ? "upload-status error" : "upload-status";
  uploadStatus.hidden = false;
}

async function rebuild(url, options, busyText) {
  uploadButton.disabled = true;
  samplesButton.disabled = true;
  showUploadStatus(busyText, false);
  try {
    const response = await fetch(url, { method: "POST", ...options });
    const data = await response.json();
    if (!response.ok) {
      showUploadStatus(typeof data.detail === "string" ? data.detail : "Upload failed.", true);
      return;
    }
    let message = `Indexed ${data.chunks} chunks from ${data.files} file(s).`;
    if (!data.embeddings) message += " No API key: keyword search only.";
    if (data.warnings.length) message += ` Warnings: ${data.warnings.join("; ")}`;
    showUploadStatus(message, false);
    resultBox.hidden = true;
  } catch {
    showUploadStatus("Could not reach the DocProof server.", true);
  } finally {
    uploadButton.disabled = false;
    samplesButton.disabled = false;
    loadSources();
  }
}

uploadForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const body = new FormData();
  for (const file of document.getElementById("files").files) body.append("files", file);
  rebuild("/api/upload", { body }, "Reading and indexing... (a long PDF can take a minute)");
});

samplesButton.addEventListener("click", () => {
  rebuild("/api/use-samples", {}, "Indexing the sample documents...");
});

loadSources();

// --- questions ---------------------------------------------------------------

form.addEventListener("submit", (event) => {
  event.preventDefault();
  ask(document.getElementById("question").value);
});

// A link such as /?q=your+question fills in the question and asks it.
const preset = new URLSearchParams(window.location.search).get("q");
if (preset) {
  document.getElementById("question").value = preset;
  ask(preset);
}
