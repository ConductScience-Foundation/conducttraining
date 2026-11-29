"""Zero-backend static flashcard web app builder (`ctrain export-webapp`).

Produces a single self-contained `index.html` deployable as a static page.
Users drop any `.csv`, `.tsv`, `.jsonl`, `.json`, `.txt`, or image files directly
in their browser (zero server upload), pick which column to display, type their
own question and comma-separated button labels (`1..9`), tap flashcards with
keyboard shortcuts, compute blind dual-rater Cohen's kappa + 95% confidence
intervals, and download their labeled `.jsonl` dataset + generic Google Colab
trainer `.ipynb`.
"""

from __future__ import annotations

import json
from pathlib import Path

from conducttraining.colab import ColabExportConfig, build_colab_notebook


def build_static_webapp_html() -> str:
    """Render the self-contained generic ConductTraining static web app HTML."""
    colab_nb_json = json.dumps(build_colab_notebook(ColabExportConfig()))

    html = """<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>ConductTraining · Insert Any Data, Label Fast, Export Trainer</title>
  <style>
    :root {
      --ct-primary: #F8D458;
      --ct-primary-hover: #EFC232;
      --ct-on-primary: #10141A;
      --ct-primary-pale: #FAEDBE;
      --ct-bg: #FBFAF6;
      --ct-surface: #FFFFFF;
      --ct-surface-alt: #F4F2EC;
      --ct-ink: #10141A;
      --ct-muted: #525866;
      --ct-line: #E2E0D8;
      --ct-control-border: #575C66;
      --ct-focus: #10141A;
      --ct-success: #15803D;
      --ct-shadow: 0 12px 32px rgba(16, 20, 26, 0.06), 0 2px 6px rgba(16, 20, 26, 0.04);
      --font-display: "Outfit", "Plus Jakarta Sans", "Segoe UI", system-ui, sans-serif;
      --font-body: "Plus Jakarta Sans", "Segoe UI", system-ui, -apple-system, sans-serif;
      --font-mono: "JetBrains Mono", "Cascadia Mono", ui-monospace, monospace;
    }
    [data-theme="dark"] {
      --ct-primary: #F8D458;
      --ct-primary-hover: #FBE07A;
      --ct-on-primary: #10141A;
      --ct-primary-pale: #473B12;
      --ct-bg: #10141A;
      --ct-surface: #181D26;
      --ct-surface-alt: #222834;
      --ct-ink: #F5F6F8;
      --ct-muted: #A4ABB8;
      --ct-line: #2C3342;
      --ct-control-border: #7D8697;
      --ct-focus: #F8D458;
      --ct-success: #4ADE80;
      --ct-shadow: 0 16px 40px rgba(0, 0, 0, 0.42);
    }
    *, *::before, *::after { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--ct-bg);
      color: var(--ct-ink);
      font-family: var(--font-body);
      min-height: 100dvh;
    }
    :focus-visible { outline: 2px solid var(--ct-focus); outline-offset: 2px; }
    .wrap { max-width: 1120px; margin: 0 auto; padding: 16px 20px 36px; }
    .topbar {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      padding-bottom: 12px;
      border-bottom: 1px solid var(--ct-line);
    }
    .brand {
      font-family: var(--font-display);
      font-weight: 700;
      font-size: 1.12rem;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .badge {
      background: var(--ct-primary);
      color: var(--ct-on-primary);
      font-weight: 700;
      font-size: 0.78rem;
      padding: 3px 8px;
      border-radius: 6px;
    }
    .privacy-pill {
      font-size: 0.8rem;
      color: var(--ct-muted);
      background: var(--ct-surface-alt);
      padding: 4px 10px;
      border-radius: 999px;
    }
    .setup-panel {
      background: var(--ct-surface);
      border: 1px solid var(--ct-line);
      border-radius: 16px;
      padding: 16px 18px;
      margin-top: 14px;
      box-shadow: var(--ct-shadow);
    }
    .dropzone {
      border: 2px dashed var(--ct-control-border);
      border-radius: 12px;
      padding: 18px;
      text-align: center;
      background: var(--ct-surface-alt);
      cursor: pointer;
      transition: border-color 120ms ease, background 120ms ease;
    }
    .dropzone.dragover {
      border-color: var(--ct-primary);
      background: var(--ct-primary-pale);
    }
    .config-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 12px;
      margin-top: 14px;
      align-items: end;
    }
    .field {
      display: flex;
      flex-direction: column;
      gap: 5px;
      font-size: 0.82rem;
      font-weight: 600;
      color: var(--ct-muted);
    }
    input[type="text"], select {
      font-family: inherit;
      font-size: 0.88rem;
      border-radius: 8px;
      border: 1px solid var(--ct-control-border);
      background: var(--ct-surface);
      color: var(--ct-ink);
      padding: 8px 10px;
      width: 100%;
    }
    .toolbar {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
      justify-content: space-between;
      margin-top: 14px;
      background: var(--ct-surface);
      border: 1px solid var(--ct-line);
      padding: 10px 14px;
      border-radius: 12px;
    }
    .btn-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    button, .file-lbl {
      font-family: inherit;
      font-size: 0.85rem;
      font-weight: 600;
      border-radius: 8px;
      border: 1px solid var(--ct-control-border);
      background: var(--ct-surface-alt);
      color: var(--ct-ink);
      padding: 7px 12px;
      cursor: pointer;
      min-height: 38px;
    }
    button.primary {
      background: var(--ct-primary);
      color: var(--ct-on-primary);
      border-color: var(--ct-on-primary);
    }
    button:hover, .file-lbl:hover { filter: brightness(0.97); }
    .card-box {
      background: var(--ct-surface);
      border: 1px solid var(--ct-line);
      border-radius: 16px;
      padding: 24px;
      box-shadow: var(--ct-shadow);
      margin-top: 14px;
    }
    .meta-row {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 8px;
      font-size: 0.8rem;
      color: var(--ct-muted);
      font-family: var(--font-mono);
      margin-bottom: 10px;
    }
    .prompt { font-family: var(--font-display); font-size: 1.25rem; font-weight: 700; margin: 0 0 14px; }
    .passage {
      font-size: 1.05rem;
      line-height: 1.62;
      background: var(--ct-surface-alt);
      padding: 14px 16px;
      border-radius: 10px;
      margin-bottom: 16px;
      white-space: pre-wrap;
    }
    .dpo-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 16px; }
    @media (max-width: 720px) { .dpo-grid { grid-template-columns: 1fr; } }
    .dpo-col {
      background: var(--ct-surface-alt);
      border: 1px solid var(--ct-line);
      border-radius: 10px;
      padding: 12px 14px;
      white-space: pre-wrap;
    }
    .dpo-col h4 { margin: 0 0 6px; font-size: 0.82rem; color: var(--ct-muted); text-transform: uppercase; }
    .preview-img {
      display: block;
      max-width: 100%;
      max-height: 340px;
      margin: 0 auto 14px;
      border-radius: 10px;
      border: 1px solid var(--ct-line);
    }
    .choices { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 12px; }
    .choice-btn {
      flex: 1 1 180px;
      min-height: 48px;
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 11px 14px;
      font-weight: 600;
      font-size: 0.95rem;
      border-radius: 10px;
      border: 1.5px solid var(--ct-control-border);
      background: var(--ct-surface);
    }
    .choice-btn.active { border-color: var(--ct-on-primary); background: var(--ct-primary); color: var(--ct-on-primary); }
    .kbd {
      font-family: var(--font-mono);
      font-size: 0.82rem;
      font-weight: 700;
      background: var(--ct-surface-alt);
      color: var(--ct-ink);
      border: 1px solid var(--ct-line);
      padding: 2px 7px;
      border-radius: 5px;
    }
    .stats-bar {
      display: flex;
      flex-wrap: wrap;
      gap: 16px;
      justify-content: space-between;
      align-items: center;
      margin-top: 14px;
      padding: 12px 16px;
      background: var(--ct-surface);
      border: 1px solid var(--ct-line);
      border-radius: 12px;
      font-size: 0.86rem;
    }
    .footer-links { margin-top: 20px; font-size: 0.82rem; color: var(--ct-muted); line-height: 1.6; }
    .footer-links a { color: inherit; }
  </style>
</head>
<body>
<div class="wrap">
  <header class="topbar">
    <div class="brand">
      <span>ConductTraining</span>
      <span class="badge">Data-to-Model Flashcards</span>
    </div>
    <div class="privacy-pill">Local Browser Mode: Files Stay on Your Device</div>
  </header>

  <section class="setup-panel" aria-label="Dataset upload and card setup">
    <div class="dropzone" id="dropzone" tabindex="0" role="button" aria-label="Drop CSV, TSV, JSONL, JSON, TXT, or image files">
      <strong>Drop any .csv, .tsv, .jsonl, .json, .txt, or image files here</strong>
      <div style="font-size: 0.84rem; color: var(--ct-muted); margin-top: 4px;">
        Or click to browse files on your computer. No schema or server required.
      </div>
      <input id="fileInput" type="file" multiple accept=".csv,.tsv,.jsonl,.json,.txt,image/*" style="display:none" />
    </div>

    <div class="config-grid">
      <label class="field">Display Column
        <select id="columnSelect" aria-label="Select column to display">
          <option value="__auto__">(Auto-detect primary text)</option>
        </select>
      </label>
      <label class="field">Comparison Column B (optional A/B)
        <select id="pairColSelect" aria-label="Optional second column for side-by-side comparison">
          <option value="">(None: single item card)</option>
        </select>
      </label>
      <label class="field">Group ID Column (zero-leakage split)
        <select id="groupColSelect" aria-label="Optional group ID column">
          <option value="__auto__">(Auto-detect or item ID)</option>
        </select>
      </label>
      <label class="field">Question Prompt
        <input id="promptInput" type="text" value="Classify this item." placeholder="Type your question..." />
      </label>
      <label class="field">Button Labels (1..9, comma-separated)
        <input id="labelsInput" type="text" value="Option A, Option B, Unsure" placeholder="e.g. Positive, Negative, Unsure" />
      </label>
      <div>
        <button id="applySetupBtn" type="button" class="primary" style="width:100%;">Apply Card Setup</button>
      </div>
    </div>
  </section>

  <div class="toolbar" role="region" aria-label="Rater and export controls">
    <div class="btn-row">
      <label style="font-size:0.85rem; font-weight:600;">Active Rater:
        <select id="raterSelect" aria-label="Active blind rater" style="width:auto; display:inline-block; margin-left:6px;">
          <option value="rater_a">Rater A (Blind)</option>
          <option value="rater_b">Rater B (Blind)</option>
        </select>
      </label>
      <button id="prevBtn" type="button">&larr; Prev</button>
      <button id="nextBtn" type="button">Next &rarr;</button>
      <button id="undoBtn" type="button">Undo (Z)</button>
      <button id="skipBtn" type="button">Skip (Space)</button>
      <button id="themeBtn" type="button" title="Toggle Light or Dark Mode (T)">Dark Mode (T)</button>
    </div>
    <div class="btn-row">
      <button id="exportJsonlBtn" type="button" class="primary">Download Labeled .jsonl</button>
      <button id="exportReportBtn" type="button">Download Kappa Receipt (.md)</button>
      <button id="exportColabBtn" type="button">Download Colab Trainer (.ipynb)</button>
    </div>
  </div>

  <main class="card-box" id="cardContainer" aria-live="polite"></main>

  <div class="stats-bar" id="statsBar"></div>

  <footer class="footer-links">
    Shortcuts: <strong>1-9</strong> label and advance · <strong>Space</strong> skip · <strong>Z</strong> undo · <strong>F</strong> flag · <strong>T</strong> light/dark toggle · <strong>&larr;/&rarr;</strong> navigate.<br />
    Open-source MIT toolkit by ConductScience Foundation (<a href="https://conductscience.org">https://conductscience.org</a>) ·
    Python CLI (<code>pip install conducttraining</code>):
    <a href="https://github.com/ConductScience-Foundation/conducttraining">https://github.com/ConductScience-Foundation/conducttraining</a>
  </footer>
</div>

<script>
const COLAB_NB = __COLAB_NB_JSON__;
const TEXT_CANDIDATES = ["text", "content", "body", "passage", "sentence", "description", "summary", "input", "question", "notes"];
const ID_CANDIDATES = ["card_id", "id", "item_id", "row_id", "record_id", "uid", "uuid", "doc_id"];
const GROUP_CANDIDATES = ["group_id", "doc_id", "document_id", "article_id", "source_id", "thread_id", "conversation_id", "session_id", "batch_id"];

let state = {
  deckName: "custom_dataset",
  rawRows: [],
  columns: [],
  isImageDeck: false,
  cards: [],
  idx: 0,
  rater: "rater_a",
  judgments: { rater_a: {}, rater_b: {} },
  history: { rater_a: [], rater_b: [] },
  cardShownAt: performance.now(),
  paces: []
};

function esc(s) {
  return String(s == null ? "" : s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function slugify(label) {
  return String(label || "").trim().toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "") || "option";
}

function parseLabelsInput(raw) {
  const parts = String(raw || "").split(",").map(s => s.trim()).filter(Boolean).slice(0, 9);
  if (!parts.length) {
    return [
      { key: "1", value: "option_a", label: "Option A" },
      { key: "2", value: "option_b", label: "Option B" },
      { key: "3", value: "unsure", label: "Unsure" }
    ];
  }
  const seen = new Set();
  return parts.map((lbl, idx) => {
    let val = slugify(lbl);
    if (seen.has(val)) val = val + "_" + (idx + 1);
    seen.add(val);
    return { key: String(idx + 1), value: val, label: lbl };
  });
}

function parseDelimitedText(text, delimiter) {
  const rows = [];
  let row = [];
  let field = "";
  let inQuotes = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') { field += '"'; i++; }
        else { inQuotes = false; }
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === delimiter) {
      row.push(field);
      field = "";
    } else if (ch === "\\n") {
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
    } else if (ch !== "\\r") {
      field += ch;
    }
  }
  if (field.length > 0 || row.length > 0) {
    row.push(field);
    rows.push(row);
  }
  if (rows.length < 2) return [];
  const headers = rows[0].map((h, idx) => h.trim() || ("col_" + (idx + 1)));
  const objects = [];
  for (let r = 1; r < rows.length; r++) {
    if (rows[r].every(cell => !String(cell || "").trim())) continue;
    const obj = {};
    headers.forEach((h, cIdx) => { obj[h] = (rows[r][cIdx] || "").trim(); });
    objects.push(obj);
  }
  return objects;
}

function pickCandidateKey(keys, candidates) {
  const lowerMap = {};
  keys.forEach(k => { lowerMap[k.toLowerCase()] = k; });
  for (const cand of candidates) {
    if (lowerMap[cand]) return lowerMap[cand];
  }
  return null;
}

function populateColumnSelectors(columns) {
  const colSel = document.getElementById("columnSelect");
  const pairSel = document.getElementById("pairColSelect");
  const grpSel = document.getElementById("groupColSelect");

  colSel.innerHTML = '<option value="__auto__">(Auto-detect primary text)</option>';
  pairSel.innerHTML = '<option value="">(None: single item card)</option>';
  grpSel.innerHTML = '<option value="__auto__">(Auto-detect or item ID)</option>';

  columns.forEach(col => {
    [colSel, pairSel, grpSel].forEach(sel => {
      const opt = document.createElement("option");
      opt.value = col;
      opt.textContent = col;
      sel.appendChild(opt);
    });
  });

  const autoTxt = pickCandidateKey(columns, TEXT_CANDIDATES);
  if (autoTxt) colSel.value = autoTxt;
  const autoGrp = pickCandidateKey(columns, GROUP_CANDIDATES);
  if (autoGrp) grpSel.value = autoGrp;
}

function rebuildCardsFromState() {
  const promptVal = document.getElementById("promptInput").value.trim() || "Classify this item.";
  const customChoices = parseLabelsInput(document.getElementById("labelsInput").value);
  const chosenCol = document.getElementById("columnSelect").value;
  const pairCol = document.getElementById("pairColSelect").value;
  const grpCol = document.getElementById("groupColSelect").value;

  if (state.isImageDeck) {
    state.cards = state.rawRows.map((item, idx) => ({
      card_id: item.card_id || ("img_" + (idx + 1)),
      group_id: item.group_id || ("img_" + (idx + 1)),
      task_type: "vision_card",
      prompt: promptVal,
      text: item.filename || "",
      image_url: item.image_url,
      choices: customChoices
    }));
    render();
    return;
  }

  state.cards = state.rawRows.map((row, idx) => {
    const keys = Object.keys(row);
    const idKey = pickCandidateKey(keys, ID_CANDIDATES);
    const cardId = (idKey && row[idKey]) ? String(row[idKey]) : ("item_" + String(idx + 1).padStart(4, "0"));

    let groupId = cardId;
    if (grpCol && grpCol !== "__auto__" && row[grpCol]) {
      groupId = String(row[grpCol]);
    } else {
      const gKey = pickCandidateKey(keys, GROUP_CANDIDATES);
      if (gKey && row[gKey]) groupId = String(row[gKey]);
    }

    const rowChoices = Array.isArray(row.choices) && row.choices.length && document.getElementById("labelsInput").dataset.touched !== "1"
      ? row.choices
      : customChoices;
    const rowPrompt = row.prompt && document.getElementById("promptInput").dataset.touched !== "1"
      ? String(row.prompt)
      : promptVal;

    let txtCol = chosenCol !== "__auto__" ? chosenCol : pickCandidateKey(keys, TEXT_CANDIDATES);
    const primaryText = (txtCol && row[txtCol] != null && String(row[txtCol]) !== "")
      ? String(row[txtCol])
      : keys.filter(k => k !== idKey).map(k => k + ": " + row[k]).join("\\n");

    if (pairCol && row[pairCol] != null && String(row[pairCol]) !== "") {
      return {
        card_id: cardId,
        group_id: groupId,
        task_type: "pairwise_dpo",
        prompt: rowPrompt,
        option_a: primaryText,
        option_b: String(row[pairCol]),
        choices: rowChoices
      };
    }

    if (row.task_type === "pairwise_dpo" && row.option_a && row.option_b && chosenCol === "__auto__") {
      return {
        card_id: cardId,
        group_id: groupId,
        task_type: "pairwise_dpo",
        prompt: rowPrompt,
        text: row.text || "",
        option_a: String(row.option_a),
        option_b: String(row.option_b),
        choices: rowChoices
      };
    }

    return {
      card_id: cardId,
      group_id: groupId,
      task_type: row.claim ? "quote_verification" : "text_classification",
      prompt: rowPrompt,
      claim: row.claim ? String(row.claim) : null,
      text: primaryText,
      image_url: row.image_url || null,
      choices: rowChoices
    };
  });

  if (state.idx >= state.cards.length) state.idx = 0;
  render();
}

function computeCohensKappa(cards, mapA, mapB) {
  const shared = cards.filter(c => {
    const a = mapA[c.card_id], b = mapB[c.card_id];
    return a && b && a.action === "label" && b.action === "label";
  });
  const n = shared.length;
  if (n === 0) return null;
  const labels = Array.from(new Set(shared.flatMap(c => [mapA[c.card_id].label, mapB[c.card_id].label])));
  let agree = 0;
  const countA = {}, countB = {};
  labels.forEach(l => { countA[l] = 0; countB[l] = 0; });
  shared.forEach(c => {
    const a = mapA[c.card_id].label, b = mapB[c.card_id].label;
    if (a === b) agree++;
    countA[a]++; countB[b]++;
  });
  const po = agree / n;
  let pe = 0;
  labels.forEach(l => { pe += (countA[l] / n) * (countB[l] / n); });
  const kappa = Math.abs(1 - pe) < 1e-12 ? (Math.abs(1 - po) < 1e-12 ? 1.0 : 0.0) : (po - pe) / (1 - pe);
  const se = Math.sqrt(Math.max((po * (1 - po)) / (n * Math.pow(Math.max(1 - pe, 1e-6), 2)), 0));
  return {
    n, po, kappa,
    ciLow: Math.max(-1, kappa - 1.95996 * se),
    ciHigh: Math.min(1, kappa + 1.95996 * se)
  };
}

function render() {
  const box = document.getElementById("cardContainer");
  if (!state.cards.length) {
    box.innerHTML = `
      <p style="margin:0; font-size:1.02rem; color:var(--ct-muted); text-align:center; padding:18px 0;">
        Drop a <strong>.csv</strong>, <strong>.tsv</strong>, <strong>.jsonl</strong>, <strong>.json</strong>, <strong>.txt</strong>, or image batch above to start 3-second flashcard labeling.
      </p>
    `;
    document.getElementById("statsBar").innerHTML = `
      <span>0 cards loaded</span>
      <span>Hotkeys 1-9, Space, Z, F, and blind dual-rater Cohen's kappa activate automatically once data is loaded.</span>
    `;
    return;
  }

  const c = state.cards[state.idx];
  const curEntry = state.judgments[state.rater][c.card_id] || null;
  let bodyHtml = "";
  if (c.image_url) {
    bodyHtml += `<img class="preview-img" src="${esc(c.image_url)}" alt="Card image ${esc(c.card_id)}" />`;
  }
  if (c.claim) {
    bodyHtml += `<div class="passage"><strong>Claim:</strong> ${esc(c.claim)}</div>`;
  }
  if (c.task_type === "pairwise_dpo") {
    if (c.text) bodyHtml += `<div class="passage">${esc(c.text)}</div>`;
    bodyHtml += `<div class="dpo-grid">
      <div class="dpo-col"><h4>Option A</h4><div>${esc(c.option_a)}</div></div>
      <div class="dpo-col"><h4>Option B</h4><div>${esc(c.option_b)}</div></div>
    </div>`;
  } else if (c.text) {
    bodyHtml += `<div class="passage">${esc(c.text)}</div>`;
  }

  const choicesHtml = (c.choices || []).map(ch => `
    <button type="button" class="choice-btn ${curEntry && curEntry.label === ch.value ? 'active' : ''}" data-key="${esc(ch.key)}">
      <span class="kbd">${esc(ch.key)}</span>
      <span>${esc(ch.label)}</span>
    </button>
  `).join("");

  const statusTxt = curEntry
    ? (curEntry.action === "label" ? ("Saved: " + curEntry.label) : curEntry.action.toUpperCase())
    : "Unanswered";

  box.innerHTML = `
    <div class="meta-row">
      <span>Card ${state.idx + 1} / ${state.cards.length} · ID: ${esc(c.card_id)} · Group: ${esc(c.group_id || c.card_id)}</span>
      <span>Rater: ${esc(state.rater)} · ${esc(statusTxt)}</span>
    </div>
    <h2 class="prompt">${esc(c.prompt)}</h2>
    ${bodyHtml}
    <div class="choices">${choicesHtml}</div>
  `;
  box.querySelectorAll(".choice-btn").forEach(btn => {
    btn.addEventListener("click", () => recordAction("label", btn.getAttribute("data-key")));
  });

  const entries = Object.values(state.judgments[state.rater]);
  const labeledCount = entries.filter(e => e.action === "label").length;
  const medPace = state.paces.length
    ? (state.paces.slice().sort((a, b) => a - b)[Math.floor(state.paces.length / 2)]).toFixed(1) + " s/card"
    : "ready";
  const kap = computeCohensKappa(state.cards, state.judgments.rater_a, state.judgments.rater_b);
  const kapTxt = kap
    ? `Blind Dual-Rater Cohen's kappa = <strong>${kap.kappa.toFixed(3)}</strong> (95% CI ${kap.ciLow.toFixed(3)} to ${kap.ciHigh.toFixed(3)}, n=${kap.n}, ${(kap.po * 100).toFixed(1)}% agreement)`
    : `Switch Active Rater to <strong>Rater B</strong> to compute blind inter-rater Cohen's kappa`;

  document.getElementById("statsBar").innerHTML = `
    <span>Labeled (${esc(state.rater)}): <strong>${labeledCount} / ${state.cards.length}</strong> · Median pace: <strong>${medPace}</strong></span>
    <span>${kapTxt}</span>
  `;
}

function recordAction(action, key) {
  const c = state.cards[state.idx];
  if (!c) return;
  let labelVal = null;
  if (action === "label") {
    const match = (c.choices || []).find(ch => String(ch.key) === String(key));
    if (!match) return;
    labelVal = match.value;
  }
  const dt = (performance.now() - state.cardShownAt) / 1000.0;
  if (action === "label" && dt > 0.1 && dt < 120) state.paces.push(dt);
  state.judgments[state.rater][c.card_id] = {
    action,
    label: labelVal,
    response_ms: Math.round(dt * 1000),
    timestamp_utc: new Date().toISOString()
  };
  state.history[state.rater].push(c.card_id);
  if (state.idx < state.cards.length - 1) state.idx++;
  state.cardShownAt = performance.now();
  render();
}

function undoLast() {
  const hist = state.history[state.rater];
  if (!hist.length) return;
  const lastCardId = hist.pop();
  delete state.judgments[state.rater][lastCardId];
  const foundIdx = state.cards.findIndex(c => c.card_id === lastCardId);
  if (foundIdx >= 0) state.idx = foundIdx;
  state.cardShownAt = performance.now();
  render();
}

async function handleFiles(fileList) {
  const files = Array.from(fileList || []);
  if (!files.length) return;

  state.judgments = { rater_a: {}, rater_b: {} };
  state.history = { rater_a: [], rater_b: [] };
  state.idx = 0;

  const imgFiles = files.filter(f => f.type.startsWith("image/") || /\\.(png|jpe?g|webp|gif|bmp|svg)$/i.test(f.name));
  if (imgFiles.length > 0) {
    state.isImageDeck = true;
    state.deckName = imgFiles.length === 1 ? imgFiles[0].name : "image_batch";
    state.rawRows = await Promise.all(imgFiles.map((f, i) => new Promise(res => {
      const fr = new FileReader();
      fr.onload = () => res({
        card_id: "img_" + String(i + 1).padStart(4, "0") + "_" + f.name.replace(/[^A-Za-z0-9_.-]/g, "_"),
        group_id: f.name.split("_")[0] || ("img_" + (i + 1)),
        filename: f.name,
        image_url: fr.result
      });
      fr.readAsDataURL(f);
    })));
    populateColumnSelectors([]);
    rebuildCardsFromState();
    return;
  }

  state.isImageDeck = false;
  const f = files[0];
  state.deckName = f.name.replace(/\\.[^.]+$/, "");
  const txt = await f.text();
  const lower = f.name.toLowerCase();
  let rows = [];

  if (lower.endsWith(".csv") || lower.endsWith(".tsv")) {
    const delim = lower.endsWith(".tsv") ? "\\t" : ",";
    rows = parseDelimitedText(txt, delim);
  } else if (lower.endsWith(".txt")) {
    rows = txt.split(/\\r?\\n/).map(s => s.trim()).filter(Boolean).map((line, i) => ({
      id: "line_" + String(i + 1).padStart(4, "0"),
      text: line
    }));
  } else {
    const trimmed = txt.trim();
    try {
      const parsed = JSON.parse(trimmed);
      if (Array.isArray(parsed)) rows = parsed.map(x => typeof x === "string" ? { text: x } : x);
      else if (parsed && Array.isArray(parsed.cards)) rows = parsed.cards;
      else if (parsed && Array.isArray(parsed.items)) rows = parsed.items;
      else if (parsed && Array.isArray(parsed.data)) rows = parsed.data;
      else rows = [parsed];
    } catch (_) {
      rows = trimmed.split(/\\r?\\n/).filter(Boolean).map(line => {
        const item = JSON.parse(line);
        return typeof item === "string" ? { text: item } : item;
      });
    }
  }

  state.rawRows = rows;
  const colSet = new Set();
  rows.slice(0, 50).forEach(r => Object.keys(r || {}).forEach(k => colSet.add(k)));
  state.columns = Array.from(colSet);
  populateColumnSelectors(state.columns);
  rebuildCardsFromState();
}

function downloadBlob(filename, content, mime) {
  const blob = new Blob([content], { type: mime });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
}

// Wire DOM events
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("dragover", e => { e.preventDefault(); dropzone.classList.add("dragover"); });
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", e => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  handleFiles(e.dataTransfer.files);
});
fileInput.addEventListener("change", e => handleFiles(e.target.files));

document.getElementById("promptInput").addEventListener("input", e => { e.target.dataset.touched = "1"; });
document.getElementById("labelsInput").addEventListener("input", e => { e.target.dataset.touched = "1"; });
document.getElementById("applySetupBtn").addEventListener("click", rebuildCardsFromState);
document.getElementById("columnSelect").addEventListener("change", rebuildCardsFromState);
document.getElementById("pairColSelect").addEventListener("change", rebuildCardsFromState);
document.getElementById("groupColSelect").addEventListener("change", rebuildCardsFromState);

document.getElementById("raterSelect").addEventListener("change", e => {
  state.rater = e.target.value;
  state.idx = 0;
  state.cardShownAt = performance.now();
  render();
});

document.getElementById("prevBtn").addEventListener("click", () => { if (state.idx > 0) { state.idx--; render(); } });
document.getElementById("nextBtn").addEventListener("click", () => { if (state.idx < state.cards.length - 1) { state.idx++; render(); } });
document.getElementById("undoBtn").addEventListener("click", undoLast);
document.getElementById("skipBtn").addEventListener("click", () => recordAction("skip", null));
document.getElementById("themeBtn").addEventListener("click", () => {
  const cur = document.documentElement.getAttribute("data-theme");
  document.documentElement.setAttribute("data-theme", cur === "dark" ? "light" : "dark");
});

document.addEventListener("keydown", e => {
  if (["INPUT", "SELECT", "TEXTAREA"].includes((e.target && e.target.tagName) || "")) return;
  if (e.key >= "1" && e.key <= "9") { e.preventDefault(); recordAction("label", e.key); }
  else if (e.key === " ") { e.preventDefault(); recordAction("skip", null); }
  else if (e.key.toLowerCase() === "z") { e.preventDefault(); undoLast(); }
  else if (e.key.toLowerCase() === "f") { e.preventDefault(); recordAction("flag", null); }
  else if (e.key.toLowerCase() === "t") {
    e.preventDefault();
    const cur = document.documentElement.getAttribute("data-theme");
    document.documentElement.setAttribute("data-theme", cur === "dark" ? "light" : "dark");
  } else if (e.key === "ArrowLeft" && state.idx > 0) { e.preventDefault(); state.idx--; render(); }
  else if (e.key === "ArrowRight" && state.idx < state.cards.length - 1) { e.preventDefault(); state.idx++; render(); }
});

document.getElementById("exportJsonlBtn").addEventListener("click", () => {
  const rows = state.cards.map(c => {
    const a = state.judgments.rater_a[c.card_id] || null;
    const b = state.judgments.rater_b[c.card_id] || null;
    const primary = (a && a.action === "label") ? a.label : ((b && b.action === "label") ? b.label : null);
    return JSON.stringify({
      card_id: c.card_id,
      group_id: c.group_id,
      task_type: c.task_type,
      prompt: c.prompt,
      text: c.text || null,
      option_a: c.option_a || null,
      option_b: c.option_b || null,
      label: primary,
      rater_a: a,
      rater_b: b
    });
  });
  downloadBlob(`${state.deckName}_labeled.jsonl`, rows.join("\\n") + "\\n", "application/jsonl");
});

document.getElementById("exportReportBtn").addEventListener("click", () => {
  const kap = computeCohensKappa(state.cards, state.judgments.rater_a, state.judgments.rater_b);
  const aCount = Object.values(state.judgments.rater_a).filter(v => v.action === "label").length;
  const bCount = Object.values(state.judgments.rater_b).filter(v => v.action === "label").length;
  const md = [
    `# ConductTraining Inter-Rater Reliability Receipt (${state.deckName})`,
    ``,
    `- **Generated (UTC):** ${new Date().toISOString()}`,
    `- **Total Deck Cards:** ${state.cards.length}`,
    `- **Rater A Labeled:** ${aCount}`,
    `- **Rater B Labeled:** ${bCount}`,
    kap
      ? `- **Blind Dual-Rater Cohen's kappa:** ${kap.kappa.toFixed(4)} (95% CI ${kap.ciLow.toFixed(4)} to ${kap.ciHigh.toFixed(4)}, n = ${kap.n}, observed agreement = ${(kap.po * 100).toFixed(1)}%)`
      : `- **Blind Dual-Rater Cohen's kappa:** Pending second independent rater`,
    ``,
    `## Summary Citation`,
    ``,
    kap
      ? `> Blind dual-rater labeling was conducted with ConductTraining (https://github.com/ConductScience-Foundation/conducttraining), achieving ${(kap.po * 100).toFixed(1)}% observed agreement (Cohen's kappa = ${kap.kappa.toFixed(2)}, 95% CI ${kap.ciLow.toFixed(2)} to ${kap.ciHigh.toFixed(2)}, n = ${kap.n}).`
      : `> Structured flashcard labeling was conducted with ConductTraining (https://github.com/ConductScience-Foundation/conducttraining).`,
    ``
  ].join("\\n");
  downloadBlob(`BENCHMARK_REPORT_${state.deckName}.md`, md, "text/markdown");
});

document.getElementById("exportColabBtn").addEventListener("click", () => {
  downloadBlob("conducttraining_colab_trainer.ipynb", JSON.stringify(COLAB_NB, null, 2), "application/x-ipynb+json");
});

render();
</script>
</body>
</html>
"""
    return html.replace("__COLAB_NB_JSON__", colab_nb_json)


def export_static_webapp(out_dir: str | Path) -> Path:
    """Write self-contained static `index.html` flashcard web app."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    index_path = target / "index.html"
    index_path.write_text(build_static_webapp_html(), encoding="utf-8")
    return index_path
