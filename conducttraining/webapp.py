"""Zero-backend static web service builder (`ctrain export-webapp`).

Produces a single self-contained `index.html` deployable for $0/month on
https://conductscience.org or GitHub Pages. All files (.jsonl, .json, .csv, or
local lab images) stay 100% inside the scientist's browser (HIPAA/IRB-friendly),
with built-in cross-science starter decks, 3-second hotkeys (1-9, Space, Z, F, T),
client-side dual-rater Cohen's kappa + 95% CI calculation, Methods-ready Markdown
report export, and 1-click Google Colab notebook download.
"""

from __future__ import annotations

import json
from pathlib import Path

from conducttraining.colab import ColabExportConfig, build_colab_notebook
from conducttraining.recipes import build_recipe_bundle, list_recipes


def build_static_webapp_html() -> str:
    """Render the self-contained ConductTraining Open Science Web Service HTML."""
    preset_decks: dict[str, dict] = {}
    for rec in list_recipes():
        cards, _ = build_recipe_bundle(rec.slug)
        preset_decks[rec.slug] = {
            "slug": rec.slug,
            "title": rec.title,
            "domain": rec.domain,
            "summary": rec.summary,
            "default_dark_mode": rec.default_dark_mode,
            "cards": [c.model_dump(mode="json", exclude={"jury_summary"}) for c in cards],
        }

    colab_nb_json = json.dumps(build_colab_notebook(ColabExportConfig()))
    presets_json = json.dumps(preset_decks, ensure_ascii=False)

    html = """<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>ConductTraining — Free Scientific Flashcard Labeling &amp; Kappa Service</title>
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
      --ct-focus: #F8D458;
      --ct-success: #4ADE80;
      --ct-shadow: 0 16px 40px rgba(0, 0, 0, 0.42);
    }
    *, *::before, *::after { box-sizing: border-box; }
    body {
      margin: 0; background: var(--ct-bg); color: var(--ct-ink);
      font-family: var(--font-body); min-height: 100dvh;
    }
    .wrap { max-width: 1100px; margin: 0 auto; padding: 16px 20px 36px; }
    .topbar {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 12px; padding-bottom: 12px; border-bottom: 1px solid var(--ct-line);
    }
    .brand { font-family: var(--font-display); font-weight: 700; font-size: 1.1rem; display: flex; align-items: center; gap: 8px; }
    .badge {
      background: var(--ct-primary); color: var(--ct-on-primary); font-weight: 700;
      font-size: 0.78rem; padding: 3px 8px; border-radius: 6px;
    }
    .privacy-pill { font-size: 0.8rem; color: var(--ct-muted); background: var(--ct-surface-alt); padding: 4px 10px; border-radius: 999px; }
    .toolbar {
      display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 14px 0;
      background: var(--ct-surface); border: 1px solid var(--ct-line); padding: 10px 12px; border-radius: 12px;
    }
    select, button, .file-lbl {
      font-family: inherit; font-size: 0.86rem; border-radius: 8px; border: 1px solid var(--ct-line);
      background: var(--ct-surface-alt); color: var(--ct-ink); padding: 6px 11px; cursor: pointer;
    }
    button.primary { background: var(--ct-primary); color: var(--ct-on-primary); border-color: #d4b038; font-weight: 600; }
    button:hover, .file-lbl:hover { filter: brightness(0.97); }
    .card-box {
      background: var(--ct-surface); border: 1px solid var(--ct-line); border-radius: 16px;
      padding: 24px; box-shadow: var(--ct-shadow); margin-top: 12px;
    }
    .meta-row { display: flex; justify-content: space-between; font-size: 0.82rem; color: var(--ct-muted); font-family: var(--font-mono); margin-bottom: 10px; }
    .prompt { font-family: var(--font-display); font-size: 1.25rem; font-weight: 700; margin: 0 0 14px; }
    .passage { font-size: 1.03rem; line-height: 1.6; background: var(--ct-surface-alt); padding: 14px 16px; border-radius: 10px; margin-bottom: 16px; }
    mark { background: var(--ct-primary-pale); color: var(--ct-ink); padding: 1px 4px; border-radius: 4px; font-weight: 600; }
    .dpo-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 16px; }
    @media (max-width: 720px) { .dpo-grid { grid-template-columns: 1fr; } }
    .dpo-col { background: var(--ct-surface-alt); border: 1px solid var(--ct-line); border-radius: 10px; padding: 12px 14px; }
    .dpo-col h4 { margin: 0 0 6px; font-size: 0.85rem; color: var(--ct-muted); text-transform: uppercase; }
    .specimen { display: block; max-width: 100%; max-height: 320px; margin: 0 auto 14px; border-radius: 10px; border: 1px solid var(--ct-line); }
    .choices { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 12px; }
    .choice-btn {
      flex: 1 1 180px; display: flex; align-items: center; gap: 10px; padding: 12px 14px;
      font-weight: 600; font-size: 0.95rem; border-radius: 10px; border: 1.5px solid var(--ct-line);
      background: var(--ct-surface);
    }
    .choice-btn.active { border-color: var(--ct-primary); background: var(--ct-primary-pale); }
    .kbd {
      font-family: var(--font-mono); font-size: 0.82rem; font-weight: 700;
      background: var(--ct-primary); color: var(--ct-on-primary); padding: 2px 7px; border-radius: 5px;
    }
    .stats-bar {
      display: flex; flex-wrap: wrap; gap: 16px; justify-content: space-between; align-items: center;
      margin-top: 16px; padding: 12px 16px; background: var(--ct-surface); border: 1px solid var(--ct-line);
      border-radius: 12px; font-size: 0.86rem;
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
      <span class="badge">Free Open-Science Service</span>
    </div>
    <div class="privacy-pill">100% Local Browser Mode — Zero Data Uploaded to Any Server</div>
  </header>

  <div class="toolbar" role="region" aria-label="Dataset and rater controls">
    <label>Scientific Starter:
      <select id="presetSelect" aria-label="Select scientific starter recipe"></select>
    </label>
    <label class="file-lbl">Import .jsonl / .csv / Images
      <input id="fileInput" type="file" multiple accept=".jsonl,.json,.csv,image/*" style="display:none" />
    </label>
    <label>Active Rater:
      <select id="raterSelect" aria-label="Active blind rater">
        <option value="rater_a">Rater A (Blind)</option>
        <option value="rater_b">Rater B (Blind)</option>
      </select>
    </label>
    <button id="themeBtn" type="button" title="Toggle Darkroom Mode (T)">Darkroom (T)</button>
    <button id="exportJsonlBtn" type="button">Download Judgments (.jsonl)</button>
    <button id="exportReportBtn" type="button" class="primary">Download Kappa Methods Report (.md)</button>
    <button id="exportColabBtn" type="button">Download Colab GPU Trainer (.ipynb)</button>
  </div>

  <main class="card-box" id="cardContainer" aria-live="polite"></main>

  <div class="stats-bar" id="statsBar"></div>

  <footer class="footer-links">
    Shortcuts: <strong>1–9</strong> classify · <strong>Space</strong> skip · <strong>Z</strong> undo · <strong>T</strong> darkroom toggle · <strong>&larr;/&rarr;</strong> navigate.<br />
    Open-source MIT toolkit by ConductScience Foundation (<a href="https://conductscience.org">https://conductscience.org</a>) ·
    Source &amp; Python CLI (<code>pip install conducttraining</code>):
    <a href="https://github.com/ConductScience-Foundation/conducttraining">https://github.com/ConductScience-Foundation/conducttraining</a>
  </footer>
</div>

<script>
const PRESETS = __PRESETS_JSON__;
const COLAB_NB = __COLAB_NB_JSON__;

let state = {
  deckName: "animal_behavior",
  cards: [],
  idx: 0,
  rater: "rater_a",
  judgments: { rater_a: {}, rater_b: {} },
  cardShownAt: performance.now(),
  paces: []
};

function esc(s) {
  return String(s || "").replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function highlightText(raw, spans) {
  let out = esc(raw || "");
  (spans || []).forEach(sp => {
    if (!sp) return;
    const escSp = esc(sp).replace(/[.*+?^${}()|[\\]\\\\]/g, "\\\\$&");
    out = out.replace(new RegExp(escSp, "gi"), m => `<mark>${m}</mark>`);
  });
  return out;
}

function loadPreset(slug) {
  const p = PRESETS[slug];
  if (!p) return;
  state.deckName = slug;
  state.cards = p.cards;
  state.idx = 0;
  state.cardShownAt = performance.now();
  document.documentElement.setAttribute("data-theme", p.default_dark_mode ? "dark" : "light");
  render();
}

function computeCohensKappa(cards, mapA, mapB) {
  const shared = cards.filter(c => mapA[c.card_id] && mapB[c.card_id] && mapA[c.card_id] !== "__skip__" && mapB[c.card_id] !== "__skip__");
  const n = shared.length;
  if (n === 0) return null;
  const labels = Array.from(new Set(shared.flatMap(c => [mapA[c.card_id], mapB[c.card_id]])));
  let agree = 0;
  const countA = {}, countB = {};
  labels.forEach(l => { countA[l] = 0; countB[l] = 0; });
  shared.forEach(c => {
    const a = mapA[c.card_id], b = mapB[c.card_id];
    if (a === b) agree++;
    countA[a]++; countB[b]++;
  });
  const po = agree / n;
  let pe = 0;
  labels.forEach(l => { pe += (countA[l] / n) * (countB[l] / n); });
  const kappa = Math.abs(1 - pe) < 1e-12 ? 1.0 : (po - pe) / (1 - pe);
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
    box.innerHTML = "<p>No cards loaded.</p>";
    return;
  }
  const c = state.cards[state.idx];
  const curAns = state.judgments[state.rater][c.card_id] || null;
  let bodyHtml = "";
  if (c.image_url) {
    bodyHtml += `<img class="specimen" src="${esc(c.image_url)}" alt="Scientific specimen ${esc(c.card_id)}" />`;
  }
  if (c.claim) {
    bodyHtml += `<div class="passage"><strong>Claim:</strong> ${esc(c.claim)}</div>`;
  }
  if (c.text) {
    const spans = (c.highlights || []).concat(c.quote_span ? [c.quote_span] : []);
    bodyHtml += `<div class="passage">${highlightText(c.text, spans)}</div>`;
  }
  if (c.task_type === "pairwise_dpo") {
    bodyHtml += `<div class="dpo-grid">
      <div class="dpo-col"><h4>Response A</h4><div>${esc(c.option_a)}</div></div>
      <div class="dpo-col"><h4>Response B</h4><div>${esc(c.option_b)}</div></div>
    </div>`;
  }
  const choicesHtml = (c.choices || []).map(ch => `
    <button type="button" class="choice-btn ${curAns === ch.value ? 'active' : ''}" data-key="${esc(ch.key)}">
      <span class="kbd">${esc(ch.key)}</span>
      <span>${esc(ch.label)}</span>
    </button>
  `).join("");

  box.innerHTML = `
    <div class="meta-row">
      <span>Card ${state.idx + 1} / ${state.cards.length} · ID: ${esc(c.card_id)} · Group: ${esc(c.group_id || "ungrouped")}</span>
      <span>Active: ${esc(state.rater)}</span>
    </div>
    <h2 class="prompt">${esc(c.prompt)}</h2>
    ${bodyHtml}
    <div class="choices">${choicesHtml}</div>
  `;
  box.querySelectorAll(".choice-btn").forEach(btn => {
    btn.addEventListener("click", () => chooseByKey(btn.getAttribute("data-key")));
  });

  const doneCount = Object.values(state.judgments[state.rater]).filter(v => v && v !== "__skip__").length;
  const medPace = state.paces.length ? (state.paces.slice().sort((a,b)=>a-b)[Math.floor(state.paces.length/2)]).toFixed(1) : "—";
  const kap = computeCohensKappa(state.cards, state.judgments.rater_a, state.judgments.rater_b);
  const kapTxt = kap
    ? `Blind Dual-Rater Cohen's κ = <strong>${kap.kappa.toFixed(3)}</strong> (95% CI ${kap.ciLow.toFixed(3)} to ${kap.ciHigh.toFixed(3)}, n=${kap.n}, ${(kap.po*100).toFixed(1)}% agreement)`
    : `Switch Active Rater to <strong>Rater B</strong> to compute blind inter-rater Cohen's κ`;
  document.getElementById("statsBar").innerHTML = `
    <span>Answered (${esc(state.rater)}): <strong>${doneCount} / ${state.cards.length}</strong> · Median pace: <strong>${medPace} s/card</strong></span>
    <span>${kapTxt}</span>
  `;
}

function chooseByKey(key) {
  const c = state.cards[state.idx];
  if (!c) return;
  const match = (c.choices || []).find(ch => String(ch.key) === String(key));
  if (!match) return;
  const dt = (performance.now() - state.cardShownAt) / 1000.0;
  if (dt > 0.15 && dt < 120) state.paces.push(dt);
  state.judgments[state.rater][c.card_id] = match.value;
  if (state.idx < state.cards.length - 1) state.idx++;
  state.cardShownAt = performance.now();
  render();
}

function downloadBlob(filename, content, mime) {
  const blob = new Blob([content], { type: mime });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
}

document.addEventListener("keydown", e => {
  if (["INPUT", "SELECT", "TEXTAREA"].includes((e.target && e.target.tagName) || "")) return;
  if (e.key >= "1" && e.key <= "9") { e.preventDefault(); chooseByKey(e.key); }
  else if (e.key === " ") {
    e.preventDefault();
    const c = state.cards[state.idx];
    if (c) state.judgments[state.rater][c.card_id] = "__skip__";
    if (state.idx < state.cards.length - 1) state.idx++;
    state.cardShownAt = performance.now();
    render();
  } else if (e.key.toLowerCase() === "z") {
    e.preventDefault();
    if (state.idx > 0) state.idx--;
    const c = state.cards[state.idx];
    if (c) delete state.judgments[state.rater][c.card_id];
    render();
  } else if (e.key.toLowerCase() === "t") {
    e.preventDefault();
    const cur = document.documentElement.getAttribute("data-theme");
    document.documentElement.setAttribute("data-theme", cur === "dark" ? "light" : "dark");
  } else if (e.key === "ArrowLeft" && state.idx > 0) { state.idx--; render(); }
  else if (e.key === "ArrowRight" && state.idx < state.cards.length - 1) { state.idx++; render(); }
});

document.getElementById("themeBtn").addEventListener("click", () => {
  const cur = document.documentElement.getAttribute("data-theme");
  document.documentElement.setAttribute("data-theme", cur === "dark" ? "light" : "dark");
});

document.getElementById("raterSelect").addEventListener("change", e => {
  state.rater = e.target.value;
  state.idx = 0;
  state.cardShownAt = performance.now();
  render();
});

document.getElementById("fileInput").addEventListener("change", async e => {
  const files = Array.from(e.target.files || []);
  if (!files.length) return;
  const imgFiles = files.filter(f => f.type.startsWith("image/"));
  if (imgFiles.length > 0) {
    const cards = await Promise.all(imgFiles.map((f, i) => new Promise(res => {
      const fr = new FileReader();
      fr.onload = () => res({
        card_id: `img_${i+1}_${f.name.replace(/[^A-Za-z0-9_.-]/g, "_")}`,
        group_id: f.name.split("_")[0] || "batch_local",
        task_type: "vision_card",
        prompt: `Classify specimen: ${f.name}`,
        image_url: fr.result,
        choices: [
          { key: "1", value: "pass", label: "Pass / Positive" },
          { key: "2", value: "fail", label: "Fail / Artifact" },
          { key: "3", value: "unclear", label: "Unclear / Repeat" }
        ]
      });
      fr.readAsDataURL(f);
    })));
    state.deckName = "local_images";
    state.cards = cards;
    state.idx = 0;
    state.judgments = { rater_a: {}, rater_b: {} };
    render();
    return;
  }
  const f = files[0];
  const txt = await f.text();
  let parsed = [];
  if (f.name.endsWith(".csv")) {
    const lines = txt.split(/\\r?\\n/).filter(Boolean);
    const hdr = lines[0].split(",").map(s => s.trim().replace(/^"|"$/g, ""));
    for (let i = 1; i < lines.length; i++) {
      const cols = lines[i].split(",").map(s => s.trim().replace(/^"|"$/g, ""));
      const row = {}; hdr.forEach((h, k) => row[h] = cols[k] || "");
      parsed.push({
        card_id: row.card_id || row.id || `row_${i}`,
        group_id: row.group_id || row.pmid || row.subject_id || `grp_${i}`,
        task_type: "text_classification",
        prompt: row.prompt || "Classify this scientific record.",
        text: row.text || row.abstract || JSON.stringify(row),
        choices: [
          { key: "1", value: "include", label: "Include / Positive" },
          { key: "2", value: "exclude", label: "Exclude / Negative" },
          { key: "3", value: "uncertain", label: "Uncertain" }
        ]
      });
    }
  } else if (txt.trim().startsWith("[") || txt.trim().startsWith("{") && txt.includes('"cards"')) {
    const obj = JSON.parse(txt);
    parsed = Array.isArray(obj) ? obj : (obj.cards || []);
  } else {
    parsed = txt.split(/\\r?\\n/).filter(Boolean).map(l => JSON.parse(l));
  }
  if (parsed.length) {
    state.deckName = f.name;
    state.cards = parsed;
    state.idx = 0;
    state.judgments = { rater_a: {}, rater_b: {} };
    render();
  }
});

document.getElementById("exportJsonlBtn").addEventListener("click", () => {
  const rows = [];
  const nowIso = new Date().toISOString();
  ["rater_a", "rater_b"].forEach(rId => {
    Object.entries(state.judgments[rId]).forEach(([cid, val]) => {
      rows.push(JSON.stringify({
        card_id: cid,
        reviewer_id: rId,
        action: val === "__skip__" ? "skip" : "answer",
        choice: val === "__skip__" ? null : val,
        created_at: nowIso
      }));
    });
  });
  downloadBlob(`conducttraining_${state.deckName}_judgments.jsonl`, rows.join("\\n") + "\\n", "application/jsonl");
});

document.getElementById("exportReportBtn").addEventListener("click", () => {
  const kap = computeCohensKappa(state.cards, state.judgments.rater_a, state.judgments.rater_b);
  const aCount = Object.values(state.judgments.rater_a).filter(v => v && v !== "__skip__").length;
  const bCount = Object.values(state.judgments.rater_b).filter(v => v && v !== "__skip__").length;
  const md = [
    `# ConductTraining Inter-Rater Reliability Receipt (${state.deckName})`,
    ``,
    `- **Generated:** ${new Date().toISOString()}`,
    `- **Total Deck Cards:** ${state.cards.length}`,
    `- **Rater A Completed:** ${aCount}`,
    `- **Rater B Completed:** ${bCount}`,
    kap
      ? `- **Blind Dual-Rater Cohen's kappa:** ${kap.kappa.toFixed(4)} (95% CI ${kap.ciLow.toFixed(4)} to ${kap.ciHigh.toFixed(4)}, n = ${kap.n}, raw agreement = ${(kap.po * 100).toFixed(1)}%)`
      : `- **Blind Dual-Rater Cohen's kappa:** Pending second independent rater`,
    ``,
    `## Suggested Manuscript Methods Text`,
    ``,
    kap
      ? `> Blind dual-rater adjudication was conducted using ConductTraining (ConductScience Foundation, https://conductscience.org; source code https://github.com/ConductScience-Foundation/conducttraining), yielding inter-rater agreement of ${(kap.po * 100).toFixed(1)}% (Cohen's kappa = ${kap.kappa.toFixed(2)}, 95% CI ${kap.ciLow.toFixed(2)}-${kap.ciHigh.toFixed(2)}, n = ${kap.n}).`
      : `> Rapid structured flashcard adjudication was conducted using ConductTraining (ConductScience Foundation, https://conductscience.org; source code https://github.com/ConductScience-Foundation/conducttraining).`,
    ``
  ].join("\\n");
  downloadBlob(`BENCHMARK_REPORT_${state.deckName}.md`, md, "text/markdown");
});

document.getElementById("exportColabBtn").addEventListener("click", () => {
  downloadBlob("conducttraining_colab_gpu.ipynb", JSON.stringify(COLAB_NB, null, 2), "application/x-ipynb+json");
});

const sel = document.getElementById("presetSelect");
Object.values(PRESETS).forEach(p => {
  const opt = document.createElement("option");
  opt.value = p.slug;
  opt.textContent = `${p.title} (${p.domain})`;
  sel.appendChild(opt);
});
sel.addEventListener("change", e => loadPreset(e.target.value));
loadPreset("animal_behavior");
</script>
</body>
</html>
"""
    return html.replace("__PRESETS_JSON__", presets_json).replace("__COLAB_NB_JSON__", colab_nb_json)


def export_static_webapp(out_dir: str | Path) -> Path:
    """Write self-contained static `index.html` for https://conductscience.org or GitHub Pages."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    index_path = target / "index.html"
    index_path.write_text(build_static_webapp_html(), encoding="utf-8")
    return index_path
