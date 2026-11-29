"""Unit tests for Cohen's kappa, Fleiss' kappa, Wilson 95% CIs, and benchmark receipts."""

from __future__ import annotations

from conducttraining.metrics import (
    compute_cohens_kappa,
    compute_fleiss_kappa,
    render_markdown_report,
    score_dataset_reliability,
    wilson_interval,
)
from conducttraining.schema import GoldJudgment, TaskCard, TaskType


def test_wilson_interval_bounds_and_accuracy() -> None:
    ci_zero = wilson_interval(0, 20)
    assert ci_zero.estimate == 0.0
    assert ci_zero.ci95_low == 0.0
    assert 0.15 < ci_zero.ci95_high < 0.17

    ci_full = wilson_interval(20, 20)
    assert ci_full.estimate == 1.0
    assert 0.83 < ci_full.ci95_low < 0.85
    assert ci_full.ci95_high == 1.0

    ci_mid = wilson_interval(85, 100)
    assert ci_mid.estimate == 0.85
    assert 0.767 < ci_mid.ci95_low < 0.768
    assert 0.906 < ci_mid.ci95_high < 0.908


def test_cohens_and_fleiss_kappa_exact_values() -> None:
    # Textbook 2-rater table: 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no (N=50)
    # Po = 35/50 = 0.70; P(A=yes)=0.50, P(B=yes)=0.60 -> Pe = 0.30 + 0.20 = 0.50 -> kappa = 0.40
    a = ["yes"] * 20 + ["yes"] * 5 + ["no"] * 10 + ["no"] * 15
    b = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15
    rep = compute_cohens_kappa(a, b, rater_a="alice", rater_b="bob")
    assert rep.n_paired_items == 50
    assert abs(rep.observed_agreement.estimate - 0.70) < 1e-6
    assert abs(rep.expected_agreement - 0.50) < 1e-6
    assert abs(rep.kappa - 0.40) < 1e-6
    assert rep.kappa_ci95_low < rep.kappa < rep.kappa_ci95_high

    # 3 raters with 100% unanimity across 2 classes -> Fleiss' kappa = 1.0
    unanimous_rows = [["pos", "pos", "pos"]] * 5 + [["neg", "neg", "neg"]] * 5
    fk_perfect = compute_fleiss_kappa(unanimous_rows, rater_names=["r1", "r2", "r3"])
    assert fk_perfect.fleiss_kappa == 1.0

    # Balanced disagreement -> moderate kappa
    mixed_rows = [
        ["pos", "pos", "pos"],
        ["neg", "neg", "neg"],
        ["pos", "pos", "neg"],
        ["neg", "neg", "pos"],
    ]
    fk_mixed = compute_fleiss_kappa(mixed_rows, rater_names=["r1", "r2", "r3"])
    assert 0.25 < fk_mixed.fleiss_kappa < 0.40


def test_score_dataset_reliability_and_markdown_receipt() -> None:
    cards = [
        TaskCard(
            card_id=f"c{i}",
            task_type=TaskType.TEXT_CLASSIFICATION,
            text=f"Sample item {i}",
            jury_summary={
                "consensus_label": "positive" if i % 2 == 0 else "negative",
                "votes": [
                    {"model_id": "m1", "label": "positive" if i % 2 == 0 else "negative"},
                    {"model_id": "m2", "label": "positive" if i % 2 == 0 else "negative"},
                    {"model_id": "m3", "label": "positive" if i < 5 else "negative"},
                ],
            },
        )
        for i in range(6)
    ]

    judgments: list[GoldJudgment] = []
    for i in range(6):
        lbl = "positive" if i % 2 == 0 else "negative"
        for rater in ("alice", "bob", "carol"):
            judgments.append(
                GoldJudgment(
                    card_id=f"c{i}",
                    reviewer_id=rater,
                    action="label",
                    label=lbl if not (rater == "carol" and i == 5) else "positive",
                    choice_key="1",
                    response_ms=2500,
                )
            )

    receipt = score_dataset_reliability(cards, judgments, study_title="Grant Reliability Study")
    assert len(receipt.receipt_sha256) == 64
    assert len(receipt.pairwise_cohens_kappa) == 3  # alice-bob, alice-carol, bob-carol
    assert receipt.human_fleiss_kappa is not None
    assert receipt.human_fleiss_kappa.fleiss_kappa > 0.65
    assert receipt.jury_fleiss_kappa is not None
    assert receipt.jury_vs_human_calibration is not None
    assert receipt.jury_vs_human_calibration.accuracy.estimate == 1.0

    md = render_markdown_report(receipt)
    assert "## Pairwise Inter-Rater Reliability (Cohen's Kappa)" in md
    assert "## Multi-Rater Human Reliability (Fleiss' Kappa)" in md
    assert "## Blind LLM Jury Reliability (Fleiss' Kappa)" in md
    assert "## LLM Jury vs. Human Gold Calibration" in md
    assert "\u2014" not in md
