// DocProof page. All document and model text is shown with textContent or text nodes,
// never as HTML, so text such as "<script>" in a document is displayed, not run.

const $ = (id) => document.getElementById(id);

const MAX_QUESTION_CHARS = 500;
const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
const SAMPLE_FILES = ["leave_policy.txt", "expense_policy.md", "it_security_policy.pdf"];
const SAMPLE_QUESTIONS = [
  "How many days of annual leave do full-time employees get?",
  "Someone stole my work laptop. How fast must I report it?",
  "Can I bring my dog to the office?",
  "Which cities have the 300 euro hotel limit per night?",
];

const STATUS_TEXT = {
  verified: ["Verified", "Every quote was found, word for word, in the passage it cites."],
  unverified: ["Unverified", "At least one quote could not be matched to its passage."],
  not_found: ["Not in the documents", "The documents do not contain the answer to this question."],
  search_only: ["Search only", "No API key is set, so here are the best matching passages, with no AI answer."],
};

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

function plural(count, word) {
  return `${count} ${count === 1 ? word : word + "s"}`;
}

function formatSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

function fileKind(name) {
  const dot = name.lastIndexOf(".");
  return dot === -1 ? "" : name.slice(dot + 1).toLowerCase();
}

// --- documents ------------------------------------------------------------------

async function loadDocuments() {
  try {
    const data = await (await fetch("/api/documents")).json();
    showMode(data.answers);
    showSources(data.sources);
  } catch {
    $("sources-empty").textContent = "Could not load the document list.";
    $("sources-empty").hidden = false;
  }
}

function showMode(answers) {
  const pill = $("mode-pill");
  pill.textContent = answers ? "AI answers on" : "Search only";
  pill.className = answers ? "pill on" : "pill off";
  pill.title = answers
    ? "A Gemini API key is set: questions get AI answers with checked quotes."
    : "No API key: keyword search shows matching passages, with no AI answer.";
  pill.hidden = false;
}

function showSources(sources) {
  const list = $("source-list");
  list.replaceChildren();
  for (const s of sources) {
    const kind = fileKind(s.source);
    const text = el("span", "source-text");
    text.append(el("span", "source-name", s.source), el("span", "source-meta", plural(s.chunks, "chunk")));
    const item = el("li", "source-item");
    item.append(el("span", `file-badge ${kind}`, kind.toUpperCase() || "FILE"), text);
    item.title = s.source;
    list.append(item);
  }
  const chunks = sources.reduce((sum, s) => sum + s.chunks, 0);
  $("sources-summary").textContent = sources.length
    ? `${plural(sources.length, "file")} · ${plural(chunks, "chunk")}`
    : "Nothing indexed";
  $("sources-empty").hidden = sources.length > 0;

  const names = sources.map((s) => s.source);
  const isSamples = SAMPLE_FILES.every((name) => names.includes(name));
  showExamples(isSamples ? SAMPLE_QUESTIONS : []);
}

function showExamples(questions) {
  const list = $("example-list");
  list.replaceChildren();
  for (const question of questions) {
    const button = el("button", "example", question);
    button.type = "button";
    button.addEventListener("click", () => {
      $("question").value = question;
      updateCharCount();
      ask(question);
    });
    list.append(button);
  }
  $("examples").hidden = questions.length === 0;
}

// --- uploads --------------------------------------------------------------------

const fileInput = $("files");
const uploadButton = $("upload-button");
const samplesButton = $("samples-button");
const dropzone = $("dropzone");

function showUploadStatus(message, kind) {
  const box = $("upload-status");
  box.textContent = message;
  box.className = `notice ${kind || ""}`;
  box.hidden = false;
}

function showSelectedFiles() {
  const list = $("selected-files");
  list.replaceChildren();
  const files = [...fileInput.files];
  for (const file of files) {
    const item = el("li");
    item.append(el("span", null, file.name), el("span", "size", formatSize(file.size)));
    list.append(item);
  }
  const total = files.reduce((sum, f) => sum + f.size, 0);
  const tooBig = total > MAX_UPLOAD_BYTES;
  uploadButton.hidden = files.length === 0;
  uploadButton.disabled = tooBig;
  uploadButton.textContent = `Upload and index ${plural(files.length, "file")}`;
  if (tooBig) showUploadStatus("These files are larger than 10 MB together.", "error");
  else $("upload-status").hidden = true;
}

async function rebuild(url, options, busyText) {
  uploadButton.disabled = true;
  samplesButton.disabled = true;
  showUploadStatus(busyText);
  try {
    const response = await fetch(url, { method: "POST", ...options });
    const data = await response.json();
    if (!response.ok) {
      showUploadStatus(typeof data.detail === "string" ? data.detail : "Upload failed.", "error");
      return;
    }
    fileInput.value = "";
    showSelectedFiles();
    let message = `Ready: ${plural(data.chunks, "chunk")} from ${plural(data.files, "file")}.`;
    if (!data.embeddings) message += " No API key, so keyword search only.";
    if (data.warnings.length) message += ` Warnings: ${data.warnings.join("; ")}`;
    showUploadStatus(message, "ok");
    $("result").hidden = true;
    $("error").hidden = true;
    $("empty-state").hidden = false;
  } catch {
    showUploadStatus("Could not reach the DocProof server.", "error");
  } finally {
    samplesButton.disabled = false;
    uploadButton.disabled = false;
    loadDocuments();
  }
}

fileInput.addEventListener("change", showSelectedFiles);

dropzone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropzone.classList.add("dragging");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragging"));
dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropzone.classList.remove("dragging");
  fileInput.files = event.dataTransfer.files;
  showSelectedFiles();
});

$("upload-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const body = new FormData();
  for (const file of fileInput.files) body.append("files", file);
  rebuild("/api/upload", { body }, "Reading and indexing... a long PDF can take a minute.");
});

samplesButton.addEventListener("click", () => {
  rebuild("/api/use-samples", {}, "Indexing the sample documents...");
});

// --- composer -------------------------------------------------------------------

const question = $("question");
const askButton = $("ask-button");
const optionsToggle = $("options-toggle");

function updateCharCount() {
  const length = question.value.length;
  const counter = $("char-count");
  counter.textContent = `${length} / ${MAX_QUESTION_CHARS}`;
  counter.classList.toggle("near", length > MAX_QUESTION_CHARS * 0.9);
}

question.addEventListener("input", updateCharCount);

// Enter asks; Shift+Enter adds a new line (the usual behaviour of chat and search boxes).
question.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    ask(question.value);
  }
});

optionsToggle.addEventListener("click", () => {
  const open = optionsToggle.getAttribute("aria-expanded") !== "true";
  optionsToggle.setAttribute("aria-expanded", String(open));
  $("options").hidden = !open;
});

$("ask-form").addEventListener("submit", (event) => {
  event.preventDefault();
  ask(question.value);
});

// --- asking ---------------------------------------------------------------------

function setBusy(busy) {
  askButton.disabled = busy;
  $("ask-label").textContent = busy ? "Asking..." : "Ask";
  $("loading").hidden = !busy;
  if (busy) {
    $("result").hidden = true;
    $("error").hidden = true;
    $("empty-state").hidden = true;
  }
}

function showError(message) {
  $("error").textContent = message;
  $("error").hidden = false;
}

// Split text into plain-text pieces and <mark> pieces for each quote found in it.
function highlighted(text, quotes) {
  const lower = text.toLowerCase();
  const ranges = [];
  for (const quote of quotes) {
    const needle = quote.replace(/\s+/g, " ").trim().toLowerCase();
    const start = needle ? lower.indexOf(needle) : -1;
    if (start !== -1) ranges.push([start, start + needle.length]);
  }
  ranges.sort((a, b) => a[0] - b[0]);
  const nodes = [];
  let position = 0;
  for (const [start, end] of ranges) {
    if (start < position) continue; // overlapping quote: already marked
    nodes.push(document.createTextNode(text.slice(position, start)));
    nodes.push(el("mark", null, text.slice(start, end)));
    position = end;
  }
  nodes.push(document.createTextNode(text.slice(position)));
  return nodes;
}

function showPassages(passages, citations) {
  const list = $("passages");
  list.replaceChildren();
  for (const p of passages) {
    const quotes = citations.filter((c) => c.ok && c.id === p.id).map((c) => c.quote);
    const item = el("li", quotes.length ? "passage cited" : "passage");
    const head = el("div", "passage-head");
    head.append(el("span", "source", `${p.id}. ${p.source}`), el("span", null, `score ${p.score.toFixed(3)}`));
    const body = el("div", "passage-text");
    body.append(...highlighted(p.text, quotes));
    item.append(head, body);
    list.append(item);
  }
  $("passage-count").textContent = String(passages.length);
}

function showCitations(citations) {
  const list = $("citations");
  list.replaceChildren();
  for (const c of citations) {
    const item = el("li", c.ok ? "citation" : "citation fail");
    const head = el("div", "citation-head");
    head.append(
      el("span", c.ok ? "badge ok" : "badge fail", c.ok ? "Quote verified" : "Check failed"),
      el("span", "citation-source", c.source ?? "Unknown passage"),
      el("span", "citation-number", `passage ${c.id}`),
    );
    item.append(el("blockquote", null, c.quote), head);
    if (!c.ok) item.append(el("p", "citation-reason", c.reason));
    list.append(item);
  }
  $("citations-block").hidden = citations.length === 0;
}

function showResult(asked, data) {
  const kind = data.kind === "search_only" ? "search_only" : data.status;
  const [title, detail] = STATUS_TEXT[kind];
  $("result-question").textContent = asked;
  $("status").className = `status ${kind}`;
  $("status-title").textContent = title;
  $("status-detail").textContent =
    kind === "unverified" && data.problem ? `${detail} Reason: ${data.problem}.` : detail;

  const citations = data.citations ?? [];
  const hasAnswer = data.kind === "answer" && data.answer;
  $("answer-block").hidden = !hasAnswer;
  $("answer").textContent = hasAnswer ? data.answer : "";
  showCitations(citations);
  showPassages(data.passages, citations);
  $("passages-box").open = data.kind === "search_only";

  $("meta").textContent =
    data.kind === "answer"
      ? `${data.search_mode} search · prompt ${data.prompt} · ${data.chat_model}`
      : `${data.search_mode} search · no AI answer`;
  $("result").hidden = false;
  $("result").scrollIntoView({ behavior: "smooth", block: "start" });
}

async function ask(text) {
  const asked = text.trim();
  if (!asked || askButton.disabled) return;
  setBusy(true);
  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: asked,
        prompt: $("prompt").value,
        mode: $("mode").value || null,
      }),
    });
    const data = await response.json();
    if (!response.ok) {
      showError(typeof data.detail === "string" ? data.detail : "The question must be 1 to 500 characters.");
      return;
    }
    showResult(asked, data);
  } catch {
    showError("Could not reach the DocProof server. Is `docproof serve` still running?");
  } finally {
    setBusy(false);
  }
}

loadDocuments();
updateCharCount();

// A link such as /?q=your+question fills in the question and asks it.
const preset = new URLSearchParams(window.location.search).get("q");
if (preset) {
  question.value = preset;
  updateCharCount();
  ask(preset);
}
