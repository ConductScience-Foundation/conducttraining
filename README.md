# ConductTraining (`ctrain`)

**Open-source cross-science dataset distillation, blind multi-LLM jury, 3-second flashcard web app, cryptographic inter-rater kappa receipts, and 1-click Google Colab GPU trainer exporter.**

- **Repository:** https://github.com/ConductScience-Foundation/conducttraining
- **Public Open-Science Home:** https://conductscience.org
- **License:** MIT (`LICENSE`)
- **Version:** `0.2.0` (`VERSION`)
- **Citation:** `CITATION.cff` (GitHub **"Cite this repository"** ready)
- **Competitive Landscape:** [`docs/COMPETITIVE_LANDSCAPE.md`](docs/COMPETITIVE_LANDSCAPE.md)
- **UI & Copy Style Guide:** [`STYLE_GUIDE.md`](STYLE_GUIDE.md)

---

## Built for All of Science (Zero Docker, Free Forever)

Turning 50,000 raw behavioral video frames, confocal microscopy tiles, clinical trial abstracts, qPCR curves, or LLM preference pairs into a trained model and a peer-reviewable *Methods* section usually requires paying per-seat commercial fees (Covidence, Rayyan, Prodigy) or maintaining heavy Docker + database stacks (Argilla, Label Studio).

`conducttraining` (`ctrain`) installs in under one second with a single runtime dependency (`pydantic>=2.0`), ships **6 built-in cross-science starter recipes**, and also exports a **100% browser-local static web service (`ctrain export-webapp`)** for https://conductscience.org where sensitive lab or clinical files never leave the researcher's computer:

| Recipe Slug (`ctrain init <slug>`) | Scientific Domain | Default Card Mode & Zero-Leakage `group_id` | Recommended Backbone |
| --- | --- | --- | --- |
| `animal_behavior` | Neuroscience / Ethology / Behavioral Video | `vision_card` (animal + recording session ID) | `google/vit-base-patch16-224` |
| `microscopy_pathology` | Cell Biology / Glia / Histopathology | `vision_card` in darkroom mode (donor/biopsy ID) | `microsoft/swin-base-patch4-window7-224` |
| `systematic_review` | PRISMA Screening & Clinical Trials | `text_classification` + PICO `<mark>` spans (PMID/DOI) | `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext` |
| `omics_assay_qc` | Bioinformatics / qPCR / Analytical Chemistry | `vision_card` + R-squared/Ct math rules (plate/run ID) | `allenai/scibert_scivocab_uncased` |
| `clinical_dpo` | Scientific & Biomedical LLM Alignment | `pairwise_dpo` A/B preference cards (case ID) | `unsloth/Qwen2.5-7B-Instruct-bnb-4bit` |
| `lab_safety_ppe` | Lab PPE, Microfluidics & Apparatus QC | `vision_card` optical inspection (camera/bay shift ID) | `google/vit-base-patch16-224` |

```mermaid
flowchart LR
    RAW["50,000 Raw Items<br/>(JSONL / Images)"] --> T1["Tier 1: ctrain auto<br/>Deterministic Regex + Math Rules<br/>(CPU, $0)"]
    T1 -->|"Unanimous rules"| SILVER["silver.jsonl"]
    T1 -->|"Abstain / Conflict"| T2["Tier 2: ctrain jury<br/>Blind 3-Model LLM Jury +<br/>Verbatim Quote Check"]
    T2 -->|"Unanimous + Quote Verified"| SILVER
    T2 -->|"Disagreements + High Entropy +<br/>5% Calibration Slice (~400 cards)"| T3["Tier 3: ctrain cards<br/>3-Second Flashcard Web App<br/>(1-9, Space, Z, F · ~20 min)"]
    T3 -->|"Append-only fsync JSONL"| GOLD["judgments.jsonl"]
    SILVER --> SPLIT["ctrain split<br/>Zero-Leakage Group Hash"]
    GOLD --> SCORE["ctrain score<br/>Cohen's + Fleiss' Kappa +<br/>Wilson 95% CI Receipt"]
    GOLD --> SPLIT
    SPLIT --> COLAB["ctrain export-colab<br/>Disconnect-Proof A100 .ipynb<br/>(vLLM + Unsloth LoRA + BiomedBERT)"]
```

---

## Key Capabilities

1. **Four Native Task Card Modes (`conducttraining.schema`):**
   - `text_classification`: fast 2-sentence classification with automatic `<mark>` keyword highlighting.
   - `quote_verification`: claim + source passage verification enforcing character-exact substring checks.
   - `pairwise_dpo`: side-by-side Response A vs. Response B preference cards for RLHF / DPO alignment.
   - `vision_card`: optical inspection cards for local images (path-jailed) or full URLs with click-to-zoom and dark calibration mode.
2. **Zero Group Leakage (`split_cards_zero_leakage`):**
   - Locks `group_id` (article DOI/PMID, patient ID, behavioral video ID, or camera burst) into a single split (`train`, `dev`, or `test`) and emits a Merkle SHA-256 `DatasetReceipt`.
3. **Blind Multi-Model LLM Jury (`conducttraining.jury`):**
   - Pluggable providers over Python stdlib HTTP: `OpenAICompatibleProvider`, `VLLMBatchProvider`, `OllamaProvider`, `AnthropicProvider`, `GeminiProvider`, plus CPU-deterministic `MockJuryProvider`.
   - Rejects hallucinated evidence via `verify_verbatim_quote` and prioritizes high-Shannon-entropy disagreements for human review.
4. **3-Second Flashcard Web UI (`conducttraining.server`):**
   - Zero frontend build step. Supports Light and Dark calibration themes (`T`), hotkeys `1`-`9`, `Space` (Skip), `Z` (Undo via append-only tombstone), `F` (Flag), `ArrowLeft`/`ArrowRight`, mobile thumb dock, live pace + ETA counter, and blind dual-reviewer isolation (`?reviewer=alice` vs `?reviewer=bob`).
5. **Grant- & Paper-Ready Reliability Receipts (`conducttraining.metrics`):**
   - Computes exact **Cohen's kappa** (with Fleiss-Cohen-Everitt asymptotic 95% CI), **Fleiss' kappa** (3+ raters or LLM jurors), **Wilson 95% binomial confidence intervals**, confusion matrices, and Jury-vs-Human calibration tables into `BENCHMARK_RECEIPT.json` + Markdown.
6. **Disconnect-Proof Colab A100 Exporter (`conducttraining.colab`):**
   - Generates a ready-to-run `.ipynb` with Google Drive checkpointing, subprocess-isolated `vLLM` multi-model jury cells (100% VRAM release between models), `BiomedBERT`/`DeBERTa-v3` cross-encoder training, and `Unsloth` + `TRL` 4-bit QLoRA (`SFTTrainer` / `DPOTrainer`).

---

## Installation

```bash
pip install -e .
# With pytest for running the test suite:
pip install -e ".[dev]"
```

---

## 60-Second CLI Quickstart

```bash
# 1. Tier-1 deterministic rules (CPU, ~100k items/sec)
ctrain auto examples/clinical_trial_claims/raw_claims.jsonl \
  --rules examples/clinical_trial_claims/rules.json \
  --silver-out work/silver_t1.jsonl \
  --remaining-out work/tier2_queue.jsonl

# 2. Tier-2 blind 3-model LLM jury (use mock:* offline or openai:/vllm:/anthropic:/gemini:)
ctrain jury work/tier2_queue.jsonl \
  --juror mock:juror-qwen \
  --juror mock:juror-llama \
  --juror mock:juror-gemma \
  --require-quote \
  --silver-out work/silver_t2.jsonl \
  --deck-out work/review_deck.json

# 3. Tier-3 3-second flashcard web app (blind dual-annotator links)
ctrain cards work/review_deck.json --judgments work/judgments.jsonl --port 8788
# Open http://127.0.0.1:8788/?reviewer=alice and http://127.0.0.1:8788/?reviewer=bob

# 4. Compute Cohen's kappa, Fleiss' kappa, Wilson 95% CIs, and Markdown grant table
ctrain score work/review_deck.json examples/clinical_trial_claims/sample_judgments.jsonl \
  --out work/BENCHMARK_RECEIPT.json \
  --markdown work/BENCHMARK_REPORT.md

# 5. Zero-leakage article/group train/dev/test split
ctrain split examples/clinical_trial_claims/raw_claims.jsonl --out-dir work/splits

# 6. Export disconnect-proof Google Colab A100 notebook
ctrain export-colab --out work/conducttraining_a100.ipynb --track both

# 7. Scaffold any cross-science starter workspace (e.g. animal_behavior, microscopy_pathology, systematic_review)
ctrain recipes
ctrain init animal_behavior --out-dir work/mouse_oft

# 8. Export zero-backend static web service for https://conductscience.org or GitHub Pages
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
    TaskType,
    labeling_function,
    split_cards_zero_leakage,
)

@labeling_function(name="explicit_null_p_value")
def lf_null_finding(card: TaskCard) -> str | None:
    p_val = card.metadata.get("p_value")
    if p_val is not None and float(p_val) >= 0.20:
        return "unsupported"
    return ABSTAIN

cards = [
    TaskCard(
        card_id="c1",
        group_id="pmid_39001122",
        task_type=TaskType.QUOTE_VERIFICATION,
        prompt="Does the passage support the efficacy claim?",
        claim="Intervention X significantly reduced 28-day mortality.",
        text="In 420 randomized patients, 28-day mortality did not differ between groups (p = 0.42).",
        quote_span="28-day mortality did not differ between groups",
        metadata={"p_value": 0.42},
    ),
]

silver_t1, queue_t2, _, _ = AutoLabelPipeline([lf_null_finding]).run_batch(cards)
jury = BlindJuryEngine([MockJuryProvider("m1"), MockJuryProvider("m2"), MockJuryProvider("m3")])
silver_t2, review_deck, _, _ = jury.run_batch(queue_t2)
splits, receipt = split_cards_zero_leakage(cards)
assert receipt.zero_group_leakage is True
```

---

## Runnable Examples

- [`examples/clinical_trial_claims/`](examples/clinical_trial_claims/README.md): End-to-end clinical claim quote verification + DPO preference pipeline with dual blind human raters (`alice` and `bob`) and reliability receipt output.
- [`examples/vision_qc_cards/`](examples/vision_qc_cards/README.md): End-to-end CPU-generated SVG optical inspection cards (`vision_card`) for laboratory apparatus & PPE quality control.

---

## Running Tests (100% CPU, Ephemeral Ports)

```bash
pytest
```
