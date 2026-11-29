# Changelog

All notable changes to `conducttraining` are documented in this file.
This project adheres to Semantic Versioning (https://semver.org/spec/v2.0.0.html).

## [0.3.0] - 2026-11-29

### Added
- **Universal Zero-Schema Data Ingestion (`conducttraining/ingest.py`, `ctrain ingest`, `ctrain start`):**
  - `ingest_any_data` and `parse_labels_spec` convert raw `.csv`, `.tsv`, `.jsonl`, `.json`, `.txt` files, and folders of images directly into `TaskCard` decks without requiring pre-formatted JSON schemas.
  - Added 1-command `ctrain start <source> --prompt "..." --labels "Option A,Option B,Unsure"` to go straight from raw files or image folders into the local 3-second flashcard web app.
- **Generic Drag-and-Drop Static Web App (`conducttraining/webapp.py`, `ctrain export-webapp`):**
  - Rebuilt the standalone browser-only `index.html` around universal drag-and-drop file upload (`.csv`, `.tsv`, `.jsonl`, `.json`, `.txt`, and images), dynamic display/pair/group column selectors, custom prompt and comma-separated `1..9` label configuration, blind `Rater A` / `Rater B` Cohen's kappa calculation, labeled `.jsonl` export, and Colab trainer `.ipynb` download.
- **Domain-Neutral Quickstart Examples (`examples/text_and_quotes/`, `examples/shape_images/`):**
  - Added generic CSV document/quote/DPO distillation and CPU-generated geometric SVG shape labeling pipelines.

### Removed
- Removed built-in vertical starter recipes (`conducttraining/recipes.py`, `ctrain recipes`, `ctrain init`) to keep the toolkit 100% domain-neutral and focused on universal "insert any data -> label -> train" workflows.

## [0.2.0] - 2026-11-29

### Added
- **Static Browser Flashcard Exporter (`conducttraining/webapp.py`, `ctrain export-webapp`):**
  - Self-contained single-file `index.html` running 100% locally in the browser with blind dual-rater Cohen's kappa + 95% confidence intervals and 1-click Google Colab `.ipynb` export.
- **Citation Metadata (`CITATION.cff`):**
  - Added `CITATION.cff` for ConductScience Foundation (https://conductscience.org) and https://github.com/ConductScience-Foundation/conducttraining.

## [0.1.0] - 2026-11-29

### Added
- **Core Schemas & Zero-Leakage Splitting (`conducttraining/schema.py`):**
  - `TaskCard` Pydantic v2 data contracts supporting four task modes: `text_classification`, `quote_verification`, `pairwise_dpo`, and `vision_card` (local image paths and full URLs).
  - `JuryVote`, `JuryAggregation`, `GoldJudgment` (append-only JSONL with replayable `undo` resolution), and cryptographic `DatasetReceipt` with SHA-256 content addressing.
  - Deterministic `split_cards_zero_leakage` group-hash splitter guaranteeing zero `group_id` overlap across `train`, `dev`, and `test`.
- **Tier-1 Deterministic Auto-Labeler (`conducttraining/auto.py`):**
  - Snorkel-style `LabelingFunction` pipeline supporting regex rules, keyword sets, numeric metadata thresholds, and custom Python predicates with `ABSTAIN` support and unanimous, majority, or priority tie-breaking.
- **Tier-2 Blind Multi-Model LLM Jury (`conducttraining/jury.py`):**
  - Pluggable providers (`OpenAICompatibleProvider`, `VLLMBatchProvider`, `OllamaProvider`, `AnthropicProvider`, `GeminiProvider`, and deterministic `MockJuryProvider` for offline CPU tests).
  - Verbatim substring quote verification (`verify_verbatim_quote`) with whitespace-normalized matching to reject hallucinated LLM evidence spans.
  - Active-learning router computing vote consensus and normalized Shannon entropy to partition unanimous verified items into `silver.jsonl` and disagreements/high-entropy cards into `review_deck.json`.
- **Tier-3 3-Second Flashcard Web App (`conducttraining/server.py`, `conducttraining/ui/index.html`):**
  - Zero-build stdlib `ThreadingHTTPServer` supporting ephemeral ports (`127.0.0.1:0`), path-jailed local image serving, atomic append-only JSONL persistence, and blind multi-reviewer sessions (`?reviewer=alice` vs `?reviewer=bob`).
  - `STYLE_GUIDE.md` 1.0.0 Light/Dark UI with `1`-`9` hotkeys, `Space` skip, `Z` undo, `F` flag, `ArrowLeft`/`ArrowRight` navigation, `<mark>` keyword/span highlighting, side-by-side A/B DPO view, image card preview, and live pace counter (`s/card` and ETA).
- **Reliability Scorer (`conducttraining/metrics.py`):**
  - Exact Cohen's kappa (2 raters), Fleiss' kappa (3+ raters or LLM jurors), observed agreement, Wilson score 95% confidence intervals, confusion matrices, per-class precision/recall/F1, and jury-vs-human calibration reports (`BENCHMARK_RECEIPT.json` + Markdown).
- **Disconnect-Proof Google Colab A100 Exporter (`conducttraining/colab.py`):**
  - `ctrain export-colab` generates ready-to-run `.ipynb` notebooks with Google Drive checkpoint mounting, subprocess-isolated multi-model `vLLM` jury cells, `Unsloth` + `TRL` QLoRA SFT/DPO fine-tuning, `DeBERTa-v3` cross-encoder training, and signed receipt `.zip` export.
