# Document & Fact-Quote Verification Quickstart

Demonstrates zero-schema CSV ingestion (`ingest_any_data` / `ctrain start`), programmatic Tier-1 rules, a 3-model blind LLM jury with verbatim quote verification, side-by-side A/B preference cards, and 3-rater reliability scoring:

1. **Zero-Schema CSV Ingest:** Converts `raw_documents.csv` (encyclopedia and software release notes) and `ab_preferences.csv` (A/B response pairs) directly into `TaskCard` decks.
2. **Tier 1 (`AutoLabelPipeline`):** Resolves low-score items on CPU.
3. **Tier 2 (`BlindJuryEngine`):** Runs a 3-model blind jury with verbatim quote checks.
4. **Psychometric Receipt (`ctrain score`):** Computes pairwise Cohen's kappa, 3-rater Fleiss' kappa, Wilson 95% confidence intervals, zero-leakage `doc_id` splits, and exports `document_trainer_a100.ipynb`.

## Run End-to-End Pipeline

```bash
python examples/text_and_quotes/run_pipeline.py
```

## Launch Flashcards Directly from the Raw CSV

```bash
ctrain start examples/text_and_quotes/raw_documents.csv \
  --prompt "Does the source passage support the claim?" \
  --labels "Supported,Unsupported,Contradicted" \
  --port 8788
```

Then open `http://127.0.0.1:8788/?reviewer=alice` in your browser.
