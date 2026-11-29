"""End-to-end CLI, Colab `.ipynb` exporter, and runnable domain-neutral quickstart tests."""

from __future__ import annotations

import json
from pathlib import Path

from conducttraining.cli import main as ctrain_main
from examples.shape_images.run_shape_pipeline import run_shape_demo
from examples.text_and_quotes.run_pipeline import run_demo as run_text_demo


def test_cli_full_pipeline_and_colab_notebook_validity(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    raw_csv = repo_root / "examples" / "text_and_quotes" / "raw_documents.csv"
    rules_json = repo_root / "examples" / "text_and_quotes" / "rules.json"
    sample_judgments = repo_root / "examples" / "text_and_quotes" / "sample_judgments.jsonl"

    cards_jsonl = tmp_path / "cards.jsonl"
    silver_t1 = tmp_path / "silver_t1.jsonl"
    queue_t2 = tmp_path / "queue_t2.jsonl"
    silver_t2 = tmp_path / "silver_t2.jsonl"
    deck_json = tmp_path / "review_deck.json"
    receipt_json = tmp_path / "BENCHMARK_RECEIPT.json"
    report_md = tmp_path / "BENCHMARK_REPORT.md"
    splits_dir = tmp_path / "splits"
    colab_ipynb = tmp_path / "conducttraining_a100.ipynb"
    webapp_dir = tmp_path / "webapp"

    assert (
        ctrain_main(
            [
                "ingest",
                str(raw_csv),
                "--prompt",
                "Does the passage support the claim?",
                "--labels",
                "Supported,Unsupported,Contradicted",
                "-o",
                str(cards_jsonl),
            ]
        )
        == 0
    )
    assert cards_jsonl.exists()

    assert (
        ctrain_main(
            [
                "auto",
                str(cards_jsonl),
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
                str(cards_jsonl),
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

    assert ctrain_main(["split", str(cards_jsonl), "--out-dir", str(splits_dir)]) == 0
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
    assert "drive.mount" in all_code
    assert "_run_single_vllm_juror.py" in all_code
    assert "FastLanguageModel" in all_code
    assert "DPOTrainer" in all_code and "SFTTrainer" in all_code
    assert "microsoft/deberta-v3-base" in all_code
    assert "resume_from_checkpoint" in all_code

    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), filename=f"<cell:{cell['id']}>", mode="exec")

    assert ctrain_main(["export-webapp", "--out-dir", str(webapp_dir)]) == 0
    assert (webapp_dir / "index.html").exists()


def test_both_domain_neutral_examples_run_cleanly(tmp_path: Path) -> None:
    text_res = run_text_demo(tmp_path / "text_demo")
    assert text_res["zero_group_leakage"] is True
    assert text_res["ingested_doc_cards"] == 10
    assert text_res["ingested_dpo_cards"] == 2
    assert len(str(text_res["receipt_sha256"])) == 64

    shape_res = run_shape_demo(tmp_path / "shape_demo")
    assert shape_res["card_count"] == 4
    assert len(str(shape_res["receipt_sha256"])) == 64
