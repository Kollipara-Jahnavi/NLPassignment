"use strict";

// The server reports offsets in Unicode code points, while JS strings index UTF-16
// units, so all slicing below goes through Array.from() to keep emoji/Devanagari safe.
const EXAMPLE =
  "I recieve many emails every morning. Their is a small park near my house. " +
  "Priya sent the adress of the NLP lab in Mumbai.";

const els = {
  input: document.getElementById("input"),
  check: document.getElementById("check"),
  example: document.getElementById("example"),
  count: document.getElementById("count"),
  status: document.getElementById("status"),
  review: document.getElementById("review"),
  highlighted: document.getElementById("highlighted"),
  detail: document.getElementById("detail"),
  detailTitle: document.getElementById("detail-title"),
  detailExplanation: document.getElementById("detail-explanation"),
  options: document.getElementById("options"),
  acceptAll: document.getElementById("accept-all"),
  rejectAll: document.getElementById("reject-all"),
  apply: document.getElementById("apply"),
  original: document.getElementById("original"),
  corrected: document.getElementById("corrected"),
};

const state = { text: "", chars: [], issues: [], decisions: new Map(), selected: null };

function setStatus(message, isError = false) {
  els.status.textContent = message;
  els.status.classList.toggle("error", isError);
}

function matchCase(original, word) {
  if (original.length > 1 && original === original.toUpperCase()) return word.toUpperCase();
  if (original[0] && original[0] === original[0].toUpperCase() && original[0] !== original[0].toLowerCase()) {
    return word[0].toUpperCase() + word.slice(1);
  }
  return word;
}

async function postJson(url, body) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  let data = null;
  try {
    data = await response.json();
  } catch (_) {
    // fall through: a non-JSON body is reported below with the HTTP status
  }
  if (!response.ok) {
    throw new Error((data && data.error) || `Request failed (HTTP ${response.status})`);
  }
  return data;
}

function defaultDecision(issue) {
  return issue.status === "corrected" && issue.suggestion ? issue.suggestion : issue.original;
}

function correctedText() {
  const out = [];
  let cursor = 0;
  for (const issue of state.issues) {
    out.push(state.chars.slice(cursor, issue.start).join(""));
    out.push(state.decisions.get(issue.start));
    cursor = issue.end;
  }
  out.push(state.chars.slice(cursor).join(""));
  return out.join("");
}

function renderText() {
  els.highlighted.replaceChildren();
  let cursor = 0;
  for (const issue of state.issues) {
    els.highlighted.append(state.chars.slice(cursor, issue.start).join(""));
    const chosen = state.decisions.get(issue.start);
    const button = document.createElement("button");
    button.type = "button";
    button.className = `word ${issue.status}` + (state.selected === issue.start ? " selected" : "");
    button.setAttribute("aria-label", `${issue.original}: ${issue.status}. Chosen: ${chosen}. Press to review.`);
    if (chosen !== issue.original) {
      const was = document.createElement("span");
      was.className = "was";
      was.textContent = issue.original;
      button.append(was, chosen);
    } else {
      button.textContent = issue.original;
    }
    button.addEventListener("click", () => selectIssue(issue.start));
    els.highlighted.append(button);
    cursor = issue.end;
  }
  els.highlighted.append(state.chars.slice(cursor).join(""));
  els.corrected.textContent = correctedText();
}

function optionRow(issue, value, label, meta) {
  const row = document.createElement("label");
  row.className = "option";
  const radio = document.createElement("input");
  radio.type = "radio";
  radio.name = "choice";
  radio.value = value;
  radio.checked = state.decisions.get(issue.start) === value;
  radio.addEventListener("change", () => {
    state.decisions.set(issue.start, value);
    renderText();
  });
  const text = document.createElement("span");
  text.textContent = label;
  const info = document.createElement("span");
  info.className = "meta";
  info.textContent = meta;
  row.append(radio, text, info);
  return row;
}

function selectIssue(start) {
  state.selected = start;
  const issue = state.issues.find((i) => i.start === start);
  els.detail.hidden = false;
  els.detailTitle.textContent = `“${issue.original}” — ${issue.kind || "check"} (${issue.status})`;
  els.detailExplanation.textContent = issue.explanation;
  els.options.replaceChildren(optionRow(issue, issue.original, `Keep original: ${issue.original}`, "reject correction"));
  for (const candidate of issue.candidates) {
    const word = matchCase(issue.original, candidate.word);
    const meta = `score ${candidate.score.toFixed(2)} · ${candidate.distance} edit(s) · ${candidate.operation}`;
    const suggested = issue.suggestion === word ? "Accept: " : "Use: ";
    els.options.append(optionRow(issue, word, `${suggested}${word}`, meta));
  }
  renderText();
}

async function runCheck() {
  const text = els.input.value;
  if (!text.trim()) {
    setStatus("Please enter some text first.", true);
    return;
  }
  setStatus("Checking…");
  els.check.disabled = true;
  try {
    const data = await postJson("/api/check", { text });
    state.text = text;
    state.chars = Array.from(text);
    state.issues = data.issues.slice().sort((a, b) => a.start - b.start);
    state.decisions = new Map(state.issues.map((i) => [i.start, defaultDecision(i)]));
    state.selected = null;
    els.detail.hidden = true;
    els.original.textContent = text;
    els.review.hidden = false;
    renderText();
    const n = state.issues.length;
    setStatus(n ? `${n} word(s) need attention.` : "No spelling problems found.");
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    els.check.disabled = false;
  }
}

function setAll(accept) {
  for (const issue of state.issues) {
    state.decisions.set(issue.start, accept ? defaultDecision(issue) : issue.original);
  }
  if (state.selected !== null) selectIssue(state.selected);
  else renderText();
}

async function applyDecisions() {
  const decisions = state.issues
    .filter((i) => state.decisions.get(i.start) !== i.original)
    .map((i) => ({ start: i.start, end: i.end, replacement: state.decisions.get(i.start) }));
  try {
    const data = await postJson("/api/apply", { text: state.text, decisions });
    els.corrected.textContent = data.corrected;
    setStatus("Applied. Original and corrected text were printed to the server terminal.");
  } catch (error) {
    setStatus(error.message, true);
  }
}

els.check.addEventListener("click", runCheck);
els.example.addEventListener("click", () => {
  els.input.value = EXAMPLE;
  els.input.dispatchEvent(new Event("input"));
});
els.input.addEventListener("input", () => {
  els.count.textContent = `${Array.from(els.input.value).length} characters`;
});
els.acceptAll.addEventListener("click", () => setAll(true));
els.rejectAll.addEventListener("click", () => setAll(false));
els.apply.addEventListener("click", applyDecisions);
