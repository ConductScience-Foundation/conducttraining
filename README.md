# ConductTraining (`ctrain`)

**Insert any CSV, TSV, JSONL, TXT, or image folder -> auto-label & blind multi-LLM jury -> 3-second flashcard UI -> cryptographic human-kappa receipt & 1-click Google Colab GPU trainer.**

- **Repository:** https://github.com/ConductScience-Foundation/conducttraining
- **Home:** https://conductscience.org
- **License:** MIT (`LICENSE`)
- **Version:** `0.3.0` (`VERSION`)
- **Citation:** `CITATION.cff`
- **Competitive Landscape:** [`docs/COMPETITIVE_LANDSCAPE.md`](docs/COMPETITIVE_LANDSCAPE.md)
- **UI & Copy Style Guide:** [`STYLE_GUIDE.md`](STYLE_GUIDE.md)

---

## Insert Any Data -> Label -> Train (Zero Docker, Zero Schema)

Most labeling and fine-tuning stacks force you to write custom JSON converters, boot Docker + PostgreSQL, or glue together separate tools for programmatic rules, LLM pre-labeling, human review, inter-rater reliability, and LoRA training.

`conducttraining` (`ctrain`) installs in under one second with **one runtime dependency (`pydantic>=2.0`)** and works directly on the files you already have on disk:

```bash
# Start labeling any CSV, TSV, JSONL, TXT, or folder of images in one command:
ctrain start my_data.csv \
  --prompt "How should this record be classified?" \
  --labels "Relevant,Not Relevant,Needs Follow-up"

# Or point straight at any folder of images:
ctrain start ./my_images/ \
  --prompt "Is this image clear and complete?" \
  --labels "Pass,Defect,Unclear"
```

### The 3-Tier Active Distillation Funnel

```mermaid
flowchart LR
    RAW["Any Raw Data<br/>(.csv / .tsv / .jsonl / .txt / images)"] --> ING["ctrain start / ctrain ingest<br/>Zero-Schema Auto-Mapper"]
    ING --> T1["Tier 1: ctrain auto<br/>Deterministic Regex + Math Rules<br/>(CPU, $0)"]
    T1 -->|"Unanimous rules"| SILVER["silver.jsonl"]
    T1 -->|"Abstain / Conflict"| T2["Tier 2: ctrain jury<br/>Blind 3-Model LLM Jury +<br/>Verbatim Quote Check"]
    T2 -->|"Unanimous + Quote Verified"| SILVER
    T2 -->|"Disagreements + High Entropy +<br/>5% Calibration Slice (~400 cards)"| T3["Tier 3: ctrain cards<br/>3-Second Flashcard Web App<br/>(1-9, Space, Z, F · ~20 min)"]
    T3 -->|"Append-only fsync JSONL"| GOLD["judgments.jsonl"]
    SILVER --> SPLIT["ctrain split<br/>Zero-Leakage Group Hash"]
    GOLD --> SCORE["ctrain score<br/>Cohen's + Fleiss' Kappa +<br/>Wilson 95% CI Receipt"]
    GOLD --> SPLIT
    SPLIT --> COLAB["ctrain export-colab<br/>Disconnect-Proof A100 .ipynb<br/>(vLLM + Unsloth LoRA + DeBERTa-v3)"]
```

---

## Key Capabilities

1. **Universal Zero-Schema Ingestion (`conducttraining.ingest`):**
   - Accepts `.csv`, `.tsv`, `.jsonl`, `.json`, `.txt` (one item per line), or any directory of images (`.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`, `.bmp`, `.svg`).
   - Automatically detects text, ID, group, claim, A/B response pair, or image columns, or lets you override any column via `--text-col`, `--group-col`, `--option-a-col`, `--option-b-col`, and `--labels "A,B,C"`.
2. **Four Native Task Card Modes (`conducttraining.schema`):**
   - `text_classification`: fast passage classification with automatic `<mark>` keyword highlighting.
   - `quote_verification`: claim + source passage verification enforcing character-exact substring checks.
   - `pairwise_dpo`: side-by-side Option A vs. Option B preference cards for RLHF / DPO alignment.
   - `vision_card`: image flashcards for local files (path-jailed) or full URLs with click-to-zoom and dark mode (`T`).
3. **Zero Group Leakage (`split_cards_zero_leakage`):**
   - Locks `group_id` (document ID, thread ID, recording ID, or folder) into a single split (`train`, `dev`, or `test`) and emits a Merkle SHA-256 `DatasetReceipt`.
4. **Blind Multi-Model LLM Jury (`conducttraining.jury`):**
   - Pluggable providers over Python stdlib HTTP: `OpenAICompatibleProvider`, `VLLMBatchProvider`, `OllamaProvider`, `AnthropicProvider`, `GeminiProvider`, plus CPU-deterministic `MockJuryProvider`.
   - Rejects hallucinated evidence via `verify_verbatim_quote` and routes high-Shannon-entropy disagreements to human review.
5. **3-Second Local Server & Zero-Backend Static Web App (`server.py` & `webapp.py`):**
   - `ctrain start` / `ctrain cards`: local HTTP server with append-only `fsync` JSONL saving and blind dual-reviewer links (`?reviewer=alice` vs `?reviewer=bob`).
   - `ctrain export-webapp`: generates a standalone static `index.html` where anyone can drag-and-drop local `.csv`/`.jsonl`/`.txt`/image files in the browser, pick columns, customize `1..9` labels, compute Cohen's kappa, and export labeled `.jsonl` + Colab `.ipynb` with zero backend server.
6. **Cryptographic Reliability Receipts & Colab A100 Exporter (`metrics.py` & `colab.py`):**
   - `ctrain score` computes exact **Cohen's kappa**, **Fleiss' kappa** (3+ raters/models), **Wilson 95% confidence intervals**, confusion matrices, and Jury-vs-Human calibration tables (`BENCHMARK_RECEIPT.json` + Markdown).
   - `ctrain export-colab` generates a disconnect-proof Google Colab `.ipynb` with Drive checkpointing, subprocess-isolated `vLLM` multi-model jury cells, `DeBERTa-v3` cross-encoder training, and `Unsloth` + `TRL` 4-bit QLoRA (`SFTTrainer` / `DPOTrainer`).

---

## Installation

```bash
pip install -e .
# With pytest for running the test suite:
pip install -e ".[dev]"
```

---

## End-to-End CLI Workflow

```bash
# 1. Convert any raw CSV/TSV/TXT/JSONL or image folder into TaskCard JSONL
ctrain ingest examples/text_and_quotes/raw_documents.csv \
  --prompt "Does the source passage support the claim?" \
  --labels "Supported,Unsupported,Contradicted" \
  -o work/cards.jsonl

# 2. Tier-1 deterministic rules (CPU, ~100k items/sec)
ctrain auto work/cards.jsonl \
  --rules examples/text_and_quotes/rules.json \
  --silver-out work/silver_t1.jsonl \
  --remaining-out work/tier2_queue.jsonl

# 3. Tier-2 blind 3-model LLM jury (use mock:* offline or openai:/vllm:/anthropic:/gemini:)
ctrain jury work/tier2_queue.jsonl \
  --juror mock:juror-qwen \
  --juror mock:juror-llama \
  --juror mock:juror-gemma \
  --require-quote \
  --silver-out work/silver_t2.jsonl \
  --deck-out work/review_deck.json

# 4. Tier-3 3-second flashcard web app (blind dual-annotator links)
ctrain cards work/review_deck.json --judgments work/judgments.jsonl --port 8788
# Open http://127.0.0.1:8788/?reviewer=alice and http://127.0.0.1:8788/?reviewer=bob

# 5. Compute Cohen's kappa, Fleiss' kappa, Wilson 95% CIs, and Markdown report
ctrain score work/review_deck.json examples/text_and_quotes/sample_judgments.jsonl \
  --out work/BENCHMARK_RECEIPT.json \
  --markdown work/BENCHMARK_REPORT.md

# 6. Zero-leakage document/group train/dev/test split
ctrain split work/cards.jsonl --out-dir work/splits

# 7. Export disconnect-proof Google Colab A100 trainer + standalone static web app
ctrain export-colab --out work/conducttraining_a100.ipynb --track both
ctrain export-webapp --out-dir work/web_service
```

---

## Python API Example

```python
from conducttraining import (
    ABSTAIN,
    AutoLabelPipeline,
    BlindJuryEngine,
    MockJuryProvider,
    TaskCard,
    ingest_any_data,
    labeling_function,
    split_cards_zero_leakage,
)

cards = ingest_any_data(
    "examples/text_and_quotes/raw_documents.csv",
    prompt="Does the passage support the claim?",
    labels="Supported,Unsupported,Contradicted",
)

@labeling_function(name="low_confidence_score")
def lf_low_score(card: TaskCard) -> str | None:
    score = card.metadata.get("confidence_score")
    if score is not None and float(score) < 0.25:
        return "unsupported"
    return ABSTAIN

silver_t1, queue_t2, _, _ = AutoLabelPipeline([lf_low_score]).run_batch(cards)
jury = BlindJuryEngine([MockJuryProvider("m1"), MockJuryProvider("m2"), MockJuryProvider("m3")])
silver_t2, review_deck, _, _ = jury.run_batch(queue_t2)
splits, receipt = split_cards_zero_leakage(cards)
assert receipt.zero_group_leakage is True
```

---

## Runnable Examples

- [`examples/text_and_quotes/`](examples/text_and_quotes/README.md): Raw CSV ingestion, fact-quote verification, side-by-side A/B response preference ingestion, 3-rater blind kappa scoring, and Colab notebook export.
- [`examples/shape_images/`](examples/shape_images/README.md): Raw image folder ingestion with CPU-generated geometric SVG shapes, local path-jailed media serving, and dual-rater reliability receipt generation.

---

## Running Tests (100% CPU, Ephemeral Ports)

```bash
pytest
```
