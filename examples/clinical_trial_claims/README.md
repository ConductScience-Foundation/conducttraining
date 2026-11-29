# Clinical Trial Claim Verification Quickstart

Runs the complete 3-tier `conducttraining` funnel on 10 randomized controlled trial claims grouped by ClinicalTrials.gov `NCT` identifier (`group_id` zero-leakage protection):

1. **Tier 1 (`AutoLabelPipeline`):** Resolves obvious null $p \ge 0.50$ claims and non-verbatim quotes on CPU.
2. **Tier 2 (`BlindJuryEngine`):** Runs a 3-model blind jury with character-exact verbatim quote checks, auto-accepting unanimous quotes into `silver_all.jsonl` and routing subgroup edge cases into `review_deck.json`.
3. **Tier 3 (`ctrain cards`):** Blind multi-rater review (`alice`, `bob`, `carol`) with append-only `undo` replay (`sample_judgments.jsonl`).
4. **Psychometric Receipt (`ctrain score`):** Computes pairwise Cohen's kappa, 3-rater Fleiss' kappa, Wilson 95% confidence intervals, and exports `clinical_claims_a100.ipynb`.

## Run End-to-End

```bash
python examples/clinical_trial_claims/run_pipeline.py
```

## Launch Interactive Flashcards

```bash
ctrain cards work/clinical_demo/review_deck.json --port 8788
```

Then open `http://127.0.0.1:8788/?reviewer=alice` in your browser.
