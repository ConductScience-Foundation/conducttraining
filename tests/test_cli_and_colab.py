"""End-to-end CLI, Colab `.ipynb` exporter, and runnable quickstart example tests."""

from __future__ import annotations

import json
from pathlib import Path

from conducttraining.cli import main as ctrain_main
from examples.clinical_trial_claims.run_pipeline import run_demo as run_clinical_demo
from examples.vision_qc_cards.run_vision_pipeline import run_vision_demo


def test_cli_full_pipeline_and_colab_notebook_validity(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    raw_claims = repo_root / "examples" / "clinical_trial_claims" / "raw_claims.jsonl"
    rules_json = repo_root / "examples" / "clinical_trial_claims" / "rules.json"
    sample_judgments = repo_root / "examples" / "clinical_trial_claims" / "sample_judgments.jsonl"

    silver_t1 = tmp_path / "silver_t1.jsonl"
    queue_t2 = tmp_path / "queue_t2.jsonl"
    silver_t2 = tmp_path / "silver_t2.jsonl"
    deck_json = tmp_path / "review_deck.json"
    receipt_json = tmp_path / "BENCHMARK_RECEIPT.json"
    report_md = tmp_path / "BENCHMARK_REPORT.md"
    splits_dir = tmp_path / "splits"
    colab_ipynb = tmp_path / "conducttraining_a100.ipynb"

    assert (
        ctrain_main(
            [
                "auto",
                str(raw_claims),
                "--rules",
                str(rules_json),
                "--silver-out",
                str(silver_t1),
                "--remaining-out",
                str(queue_t2),
            ]
        )
        == 0
    )
    assert silver_t1.exists() and queue_t2.exists()

    assert (
        ctrain_main(
            [
                "jury",
                str(queue_t2),
                "--juror",
                "mock:qwen",
                "--juror",
                "mock:llama",
                "--juror",
                "mock:gemma",
                "--require-quote",
                "--silver-out",
                str(silver_t2),
                "--deck-out",
                str(deck_json),
            ]
        )
        == 0
    )
    assert silver_t2.exists() and deck_json.exists()

    assert (
        ctrain_main(
            [
                "score",
                str(raw_claims),
                str(sample_judgments),
                "--out",
                str(receipt_json),
                "--markdown",
                str(report_md),
            ]
        )
        == 0
    )
    assert receipt_json.exists() and report_md.exists()

    assert ctrain_main(["split", str(raw_claims), "--out-dir", str(splits_dir)]) == 0
    split_receipt = json.loads((splits_dir / "DATASET_RECEIPT.json").read_text(encoding="utf-8"))
    assert split_receipt["zero_group_leakage"] is True

    assert (
        ctrain_main(
            [
                "export-colab",
                "--out",
                str(colab_ipynb),
                "--run-name",
                "test_a100_run",
                "--track",
                "both",
            ]
        )
        == 0
    )
    nb = json.loads(colab_ipynb.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["metadata"]["colab"]["gpuType"] == "A100"
    all_code = "\n".join(
        "".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"] == "code"
    )
    # Verify disconnect-proof checkpoints, subprocess vLLM, Unsloth/TRL, and cross-encoder
    assert "drive.mount" in all_code
    assert "_run_single_vllm_juror.py" in all_code
    assert "FastLanguageModel" in all_code
    assert "DPOTrainer" in all_code and "SFTTrainer" in all_code
    assert "AutoModelForSequenceClassification" in all_code
    assert "resume_from_checkpoint" in all_code

    # Verify every code cell inside the generated .ipynb compiles as valid Python syntax!
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), filename=f"<cell:{cell['id']}>", mode="exec")


def test_both_quickstart_examples_run_cleanly(tmp_path: Path) -> None:
    clinical_res = run_clinical_demo(tmp_path / "clinical")
    assert clinical_res["zero_group_leakage"] is True
    assert len(str(clinical_res["receipt_sha256"])) == 64

    vision_res = run_vision_demo(tmp_path / "vision")
    assert vision_res["tier1_resolved"] == 1
    assert len(str(vision_res["receipt_sha256"])) == 64
