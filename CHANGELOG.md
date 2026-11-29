# Changelog

All notable changes to `conducttraining` are documented in this file.
This project adheres to Semantic Versioning (https://semver.org/spec/v2.0.0.html).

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
  - ConductScience `STYLE_GUIDE.md` 1.0.0 Light/Dark UI with `1`-`9` hotkeys, `Space` skip, `Z` undo, `F` flag, `ArrowLeft`/`ArrowRight` navigation, `<mark>` keyword/span highlighting, side-by-side A/B DPO view, vision card preview, and live pace counter (`s/card` and ETA).
- **Scientific Reliability Scorer (`conducttraining/metrics.py`):**
  - Exact Cohen's kappa (2 raters), Fleiss' kappa (3+ raters or LLM jurors), observed agreement, Wilson score 95% confidence intervals, confusion matrices, per-class precision/recall/F1, and jury-vs-human calibration reports.
  - Emits citable `BENCHMARK_RECEIPT.json` and grant/paper-ready Markdown tables (`ctrain score`).
- **Disconnect-Proof Google Colab A100 Exporter (`conducttraining/colab.py`):**
  - `ctrain export-colab` generates ready-to-run `.ipynb` notebooks with Google Drive checkpoint mounting, subprocess-isolated multi-model `vLLM` jury cells, `Unsloth` + `TRL` QLoRA SFT/DPO fine-tuning, `DeBERTa-v3` / `BiomedBERT` cross-encoder training, and signed receipt `.zip` export.
- **CLI & Runnable Examples (`conducttraining/cli.py`, `examples/`):**
  - `ctrain` CLI (`auto`, `jury`, `cards`, `score`, `split`, `export-colab`) and `python -m conducttraining`.
  - Runnable end-to-end quickstarts in `examples/clinical_trial_claims/` and `examples/vision_qc_cards/`.
  - Competitive analysis in `docs/COMPETITIVE_LANDSCAPE.md`.
