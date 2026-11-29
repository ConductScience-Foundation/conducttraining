# Competitive Landscape (2025-2026): Fast Annotation, LLM Juries, and Active-Learning Fine-Tuning

**Document version:** 0.2.0  
**Repository:** https://github.com/ConductScience-Foundation/conducttraining  
**Public Service Home:** https://conductscience.org

## Executive Summary: The Open-Source Whitespace

Modern machine learning teams face a severe tooling split between **data labeling**, **LLM synthetic judging**, **inter-rater psychometrics**, and **GPU model training**. In 2025-2026, turning 50,000 raw unlabeled clinical passages, behavioral frames, customer tickets, or preference pairs into a fine-tuned classifier or LoRA adapter typically requires stitching together four separate tools, running Docker Compose + PostgreSQL + Elasticsearch/Redis, or buying per-seat proprietary licenses.

**`conducttraining` (`ctrain`) owns a clean, unoccupied open-source niche:**
> **Zero-Docker `pip install conducttraining` (`ctrain`) that turns 50,000 raw items into a trained model + cryptographic human-kappa benchmark receipt in ~20 minutes of `1`/`2`/`3` flashcard tapping.**

It unifies a **3-tier active distillation funnel** + **scientific reliability psychometrics** + **1-click Colab A100 training** in a single lightweight Python package with one runtime dependency (`pydantic>=2.0`) and zero frontend build steps:

1. **Tier 1 (`ctrain auto`):** Snorkel-style deterministic regex, keyword, and numeric math labeling functions resolve obvious items at ~100,000 items/sec on CPU ($0 cost).
2. **Tier 2 (`ctrain jury`):** Pluggable blind multi-model LLM Jury (OpenAI-compatible APIs, local vLLM, Ollama, Anthropic, Gemini) grades remaining items independently, verifies verbatim substring quotes against source passages to block hallucinated rationales, writes unanimous high-confidence agreements to `silver.jsonl`, and routes disagreements + high-Shannon-entropy edge cases into `review_deck.json`.
3. **Tier 3 (`ctrain cards`):** Instant local browser flashcard deck (`1`-`9` hotkeys, `Space` skip, `Z` undo, `F` flag, mobile thumb bar, `<mark>` keyword highlighting, blind `?reviewer=alice` vs `?reviewer=bob` dual-annotator support) where domain experts adjudicate 300-500 edge cases at ~2.5-3.0 seconds per card (~20 minutes total).
4. **Scientific Receipt (`ctrain score`) & Training (`ctrain export-colab`):** Automatically computes Cohen's kappa, Fleiss' kappa (3+ raters/models), Wilson 95% binomial confidence intervals, jury-vs-human calibration matrices, zero-leakage group/article splits, a citable `BENCHMARK_RECEIPT.json` + Markdown table for papers/NIH grants, and a disconnect-proof Google Colab A100 notebook (vLLM batch jury + Unsloth QLoRA SFT/DPO + DeBERTa/BiomedBERT cross-encoder).

---

## 2025-2026 Ecosystem Comparison Matrix

| Tool / Stack | License & Cost | Install Footprint | Blind Multi-LLM Jury + Quote Check | 3-Sec Hotkey & Mobile Flashcards | Native Psychometrics (Kappa + Wilson CI + Receipt) | Zero-Leakage Group Split + 1-Click Trainer Export |
| --- | --- | --- | --- | --- | --- | --- |
| **`conducttraining` (`ctrain`)** | **MIT (Open Source, $0)** | **`pip install conducttraining` (stdlib HTTP + Pydantic)** | **Yes (OpenAI/vLLM/Ollama/Anthropic/Gemini + verbatim quote check)** | **Yes (`1`-`9`, `Space`, `Z`, `F`, text/quote/DPO/vision, dual blind)** | **Yes (Cohen's $\kappa$, Fleiss' $\kappa$, Wilson 95% CI, SHA-256 receipt)** | **Yes (group-hash split + disconnect-proof Colab Unsloth/DeBERTa `.ipynb`)** |
| **Prodigy** (Explosion) | Proprietary ($390 personal / $490/seat x 5 company pack) | `pip install` wheel (closed source) | No native multi-LLM blind jury or quote substring check | Yes (fast keyboard binary/choice recipes) | Partial (basic inter-annotator scripts, no cryptographic grant receipt) | spaCy training focus; no native Unsloth DPO/Colab exporter |
| **Argilla + Distilabel** (Hugging Face) | Apache-2.0 | Heavy server stack (Docker / HF Spaces, FastAPI + DB + search engine) across multiple repos | Distilabel runs LLM judges via pipeline code; separate from UI | Multi-field web workspace; heavier than single-keystroke flashcards | Metrics require custom Python notebooks (`argilla` metrics module) | Requires separate `trl` / `unsloth` scripts |
| **Label Studio** (HumanSignal) | Apache-2.0 core + paid Enterprise | Heavy Django monolith / Docker (`label-studio` >100 transitive packages) | Requires external `label-studio-ml-backend` server container | Mouse-heavy enterprise bounding-box/NER studio | Enterprise-gated analytics for advanced inter-annotator agreement | No built-in LLM LoRA / cross-encoder Colab generator |
| **Refuel Autolabel** | Apache-2.0 | `pip install refuel-autolabel` (CLI/SDK) | LLM labeling + confidence calibration, single-judge oriented | **No UI** (CLI/Python library only) | Basic accuracy/F1 against seed labels; no blind dual-human Fleiss/Cohen receipt | No UI adjudication loop or Colab notebook exporter |
| **Cleanlab** | AGPL-3.0 (open source) + Cleanlab Studio SaaS | `pip install cleanlab` (library) | No native LLM prompt jury runner | **No OSS UI** (UI is commercial SaaS Cleanlab Studio) | Out-of-sample predicted probability error scoring, not human kappa receipts | Library outputs indices; user writes own UI and training scripts |
| **Lilac** (Databricks) | Apache-2.0 (archived/absorbed into Databricks platform post-2024 acquisition) | Heavy Node + Python + DuckDB dataset explorer | Concept scoring & PII clustering; not a blind multi-LLM adjudication jury | Dataset explorer table UI, not rapid 3-sec hotkey labeling | No human inter-rater reliability scorer | Exploration/filtering only |
| **Doccano** | MIT | Docker Compose / Django + Celery + PostgreSQL/SQLite | No LLM jury or active entropy routing | Classic multi-user web form annotation | Basic agreement stats | Export JSONL only; maintenance slowed significantly |
| **Unsloth / Axolotl / TRL** | Apache-2.0 | GPU training libraries (`torch`, `triton`, `bitsandbytes`) | **None** (expects already-clean SFT/DPO datasets) | **None** | **None** | **Training engine only** (`conducttraining` exports directly to Unsloth + TRL!) |

---

## Tool-by-Tool Deep Dive

### 1. Prodigy (Explosion)
* **Website & Reference:** https://prodi.gy and https://github.com/explosion/prodigy-recipes
* **Strengths:** Pioneered developer-friendly local scriptable recipes and keyboard-driven rapid annotation (`A` accept, `X` reject, `Space` ignore). Tightly integrated with `spaCy` active learning loops.
* **Gaps `conducttraining` Solves:**
  1. **Closed-source & license wall:** Costs $390 USD for a personal license and $2,450 USD minimum ($490 x 5-seat pack) for company teams, preventing open-source repositories and academic labs from bundling reproducible labeling workflows inside `pip` requirements.
  2. **Pre-LLM architecture:** Built around `spaCy` token/span loops rather than blind multi-LLM consensus juries, verbatim quote hallucination checks, side-by-side DPO preference cards, and 1-click Colab A100 LoRA/DeBERTa export.

### 2. Argilla + Distilabel (Acquired by Hugging Face, June 2024)
* **Repositories:** https://github.com/argilla-io/argilla and https://github.com/argilla-io/distilabel
* **Strengths:** Powerful open-source ecosystem for synthetic data generation (`distilabel`) and collaborative LLM dataset curation (`argilla`) with deep Hugging Face Hub integration.
* **Gaps `conducttraining` Solves:**
  1. **Operational & cognitive weight:** Running Argilla requires deploying a persistent backend server, database, and user management layer (Docker or Hugging Face Spaces), then writing separate `distilabel` DAG scripts to push/pull records, and a third `trl` script to train.
  2. **Speed on phones and laptops:** Domain experts (clinicians, veterinarians, behavioral neuroscientists, QA leads) do not want to configure Docker or click multi-widget forms. `ctrain cards deck.json` opens instantly from a single JSON/JSONL file with zero database setup and hits sub-3-second card velocity.

### 3. Label Studio (HumanSignal)
* **Repository:** https://github.com/HumanSignal/label-studio
* **Strengths:** The Swiss-army-knife enterprise annotation platform supporting video timelines, polygons, LiDAR, audio, and HTML templates.
* **Gaps `conducttraining` Solves:**
  1. **Monolith bloat & mouse fatigue:** Installing Label Studio pulls in a massive Django stack, and connecting an active-learning LLM requires spinning up a separate `label-studio-ml-backend` microservice.
  2. **Enterprise paywall on QA:** Fine-grained inter-annotator agreement matrices and reviewer calibration workflows are gated behind Label Studio Enterprise, whereas `ctrain score` computes exact Cohen's $\kappa$, Fleiss' $\kappa$, and Wilson 95% confidence intervals out of the box under the MIT license.

### 4. Refuel Autolabel & Cleanlab
* **Repositories:** https://github.com/refuel-ai/autolabel and https://github.com/cleanlab/cleanlab
* **Strengths:** `autolabel` streamlines single-LLM prompt labeling and confidence estimation from YAML configs; `cleanlab` uses confident learning over out-of-fold probabilities to flag mislabeled training rows.
* **Gaps `conducttraining` Solves:**
  1. **Missing the human last mile:** Neither provides an open-source 3-second flashcard UI. When `autolabel` or `cleanlab` flags 400 uncertain rows, engineers resort to editing CSVs in Excel or Google Sheets—destroying blind dual-annotator independence, response-time telemetry, and quote highlighting.
  2. **License friction:** `cleanlab` uses AGPL-3.0 (viral copyleft for network services), whereas `conducttraining` is permissive **MIT**.

### 5. Lilac (Acquired by Databricks, March 2024) & Doccano
* **Repositories:** https://github.com/databricks/lilac and https://github.com/doccano/doccano
* **Context:** Lilac excelled at semantic exploration and PII detection over large corpora before joining Databricks; Doccano served early NLP teams needing basic web sequence tagging via Docker. Neither connects programmatic rules, blind multi-LLM juries, psychometric kappa receipts, and fine-tuning notebooks into a cohesive workflow.

### 6. Unsloth, Axolotl, and Hugging Face TRL
* **Repositories:** https://github.com/unslothai/unsloth, https://github.com/axolotl-ai-cloud/axolotl, and https://github.com/huggingface/trl
* **Context:** These are **downstream GPU trainers**, not annotation or dataset verification tools. `conducttraining` complements them directly: `ctrain export-colab` packages your merged `silver.jsonl` + human-adjudicated `gold.jsonl`, enforces **article/group-level zero-leakage splits**, and emits a disconnect-proof Google Colab A100 `.ipynb` that runs `unsloth` + `trl` (`SFTTrainer` / `DPOTrainer`) or `transformers` (`DeBERTa-v3` / `BiomedBERT`) and zips the trained weights alongside `BENCHMARK_RECEIPT.json`.

---

## Why the 3-Tier Funnel + Cryptographic Receipt Matters for Science & Production

1. **Cost & Latency Compression (100x):**
   * Out of 50,000 raw items, Tier-1 deterministic rules (`conducttraining.auto`) typically resolve 20-40% for $0 on CPU.
   * Tier-2 blind 3-model LLM Jury (`conducttraining.jury`) resolves 85-92% of the remainder into unanimous, quote-verified `silver.jsonl` for pennies on batch vLLM or flash-tier APIs.
   * Only the **300-600 highest-entropy disagreements** plus a stratified **calibration audit slice** enter Tier-3 human flashcards (`conducttraining.server`). At **2.7 seconds/card**, a domain expert finishes the entire deck in **~20 minutes**.
2. **Eliminating Shortcut Learning & Split Leakage:**
   * Academic and industrial benchmarks routinely overestimate F1 by 8-15 points because random row splits place two sentences from the same PubMed abstract, or two frames from the same behavioral video, into both `train` and `test`. `conducttraining.schema.split_cards_zero_leakage` hashes `group_id` deterministically and proves `zero_group_leakage: true` inside `DatasetReceipt`.
3. **Grant- & Paper-Ready Reliability Receipts:**
   * Reviewers on NIH SBIR/R01 panels, FDA AI/ML pre-submissions, and NeurIPS Datasets & Benchmarks tracks ask three questions: *Who labeled the gold set? Were they blind to each other and to the LLM? What is $\kappa$ with 95% confidence intervals?* `ctrain score` emits a SHA-256 content-addressed `BENCHMARK_RECEIPT.json` and a copy-pasteable Markdown table answering all three automatically.
