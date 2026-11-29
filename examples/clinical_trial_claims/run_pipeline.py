"""End-to-end runnable quickstart for clinical trial claim distillation (100% CPU)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

from conducttraining import (
    AutoLabelPipeline,
    BlindJuryEngine,
    ColabExportConfig,
    DeclarativeRuleSpec,
    MockJuryProvider,
    compile_declarative_rule,
    export_colab_notebook,
    load_cards,
    run_score_files,
    save_jsonl,
    split_cards_zero_leakage,
)
from conducttraining.jury import save_review_deck


def run_demo(output_dir: Path | None = None) -> dict[str, object]:
    here = Path(__file__).resolve().parent
    work = output_dir or Path(tempfile.mkdtemp(prefix="ctrain_clinical_"))
    work.mkdir(parents=True, exist_ok=True)

    raw_cards = load_cards(here / "raw_claims.jsonl")

    # Tier 1: Deterministic rules
    rules = [
        compile_declarative_rule(
            DeclarativeRuleSpec(
                name="high_null_p_value",
                kind="math",
                field="metadata.p_value",
                op="gte",
                value=0.50,
                label="unsupported",
            )
        ),
        compile_declarative_rule(
            DeclarativeRuleSpec(
                name="missing_verbatim_quote",
                kind="verbatim_quote_missing",
                label="unsupported",
            )
        ),
    ]
    t1_silver, t2_queue, _, t1_summary = AutoLabelPipeline(rules).run_batch(raw_cards)
    save_jsonl(t1_silver, work / "silver_tier1.jsonl")

    # Tier 2: Blind 3-model LLM jury with verbatim quote verification
    jury = BlindJuryEngine(
        jurors=[
            MockJuryProvider("mock-qwen2.5-7b", disagreement_rate=0.05),
            MockJuryProvider("mock-llama3.1-8b", disagreement_rate=0.08),
            MockJuryProvider("mock-gemma2-9b", disagreement_rate=0.08),
        ],
        require_quote=True,
        calibration_sample_rate=0.10,
        seed=42,
    )
    t2_silver, review_deck, _, t2_summary = jury.run_batch(t2_queue)
    save_jsonl([*t1_silver, *t2_silver], work / "silver_all.jsonl")
    deck_path = work / "review_deck.json"
    save_review_deck(review_deck, deck_path, deck_title="Clinical Trial Claim Adjudication")

    # Tier 3 + Scoring: Score multi-annotator blind judgments (alice, bob, carol)
    receipt, md_report = run_score_files(
        deck_path=deck_path,
        judgments_path=here / "sample_judgments.jsonl",
        receipt_out=work / "BENCHMARK_RECEIPT.json",
        markdown_out=work / "BENCHMARK_REPORT.md",
        study_title="Clinical Trial Claim Verification Reliability",
    )

    # Zero-leakage NCT trial-level split
    splits, split_receipt = split_cards_zero_leakage(raw_cards, seed=42)
    colab_path = export_colab_notebook(
        work / "clinical_claims_a100.ipynb",
        config=ColabExportConfig(run_name="clinical_claims_v1", trainer_track="both"),
    )

    return {
        "work_dir": str(work),
        "tier1_resolved": t1_summary.resolved_count,
        "tier2_silver": t2_summary.silver_count,
        "review_deck_count": t2_summary.review_deck_count,
        "zero_group_leakage": split_receipt.zero_group_leakage,
        "split_counts": split_receipt.split_counts,
        "receipt_sha256": receipt.receipt_sha256,
        "colab_notebook": str(colab_path),
        "markdown_report": md_report,
    }


if __name__ == "__main__":
    out_folder = Path(__file__).resolve().parent.parent.parent / "work" / "clinical_demo"
    result = run_demo(out_folder)
    print(result["markdown_report"])
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "markdown_report"},
            indent=2,
        )
    )
