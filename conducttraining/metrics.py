"""Scientific inter-rater reliability, Wilson 95% intervals, confusion matrices, and grant receipts."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from conducttraining.schema import (
    GoldJudgment,
    TaskCard,
    canonical_sha256,
    file_sha256,
    load_cards,
    load_judgments_jsonl,
    resolve_active_judgments,
)

Z_95 = 1.959963984540054


class ConfidenceInterval95(BaseModel):
    """Exact 95% confidence interval around a point estimate."""

    model_config = ConfigDict(extra="forbid")

    estimate: float
    ci95_low: float
    ci95_high: float
    method: str = "wilson"


def wilson_interval(successes: int, total: int, z: float = Z_95) -> ConfidenceInterval95:
    """Compute Wilson score 95% binomial confidence interval.

    Remains bounded in [0, 1] and well-calibrated at small sample sizes or extreme proportions.
    """
    if total <= 0:
        return ConfidenceInterval95(estimate=0.0, ci95_low=0.0, ci95_high=0.0, method="wilson")
    n = float(total)
    p = max(0.0, min(1.0, successes / n))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half_width = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    low = max(0.0, min(1.0, center - half_width))
    high = max(0.0, min(1.0, center + half_width))
    return ConfidenceInterval95(
        estimate=round(p, 6),
        ci95_low=round(low, 6),
        ci95_high=round(high, 6),
        method="wilson",
    )


def interpret_kappa_landis_koch(kappa: float) -> str:
    """Standard Landis and Koch (1977) benchmark band for kappa."""
    if kappa < 0.0:
        return "poor (< 0.00)"
    if kappa <= 0.20:
        return "slight (0.00 to 0.20)"
    if kappa <= 0.40:
        return "fair (0.21 to 0.40)"
    if kappa <= 0.60:
        return "moderate (0.41 to 0.60)"
    if kappa <= 0.80:
        return "substantial (0.61 to 0.80)"
    return "almost perfect (0.81 to 1.00)"


class CohensKappaReport(BaseModel):
    """Pairwise inter-rater reliability report between two raters."""

    model_config = ConfigDict(extra="forbid")

    rater_a: str
    rater_b: str
    n_paired_items: int
    categories: list[str]
    observed_agreement: ConfidenceInterval95
    expected_agreement: float
    kappa: float
    kappa_se: float
    kappa_ci95_low: float
    kappa_ci95_high: float
    landis_koch_band: str
    confusion_matrix: dict[str, dict[str, int]]


def compute_cohens_kappa(
    labels_a: list[str],
    labels_b: list[str],
    rater_a: str = "rater_a",
    rater_b: str = "rater_b",
    categories: list[str] | None = None,
) -> CohensKappaReport:
    """Compute exact Cohen's kappa, asymptotic standard error, 95% CI, and confusion matrix."""
    if len(labels_a) != len(labels_b):
        raise ValueError("labels_a and labels_b must have equal length.")
    n = len(labels_a)
    cats = sorted(set(categories or []) | set(labels_a) | set(labels_b))
    matrix: dict[str, dict[str, int]] = {c1: {c2: 0 for c2 in cats} for c1 in cats}

    if n == 0:
        return CohensKappaReport(
            rater_a=rater_a,
            rater_b=rater_b,
            n_paired_items=0,
            categories=cats,
            observed_agreement=wilson_interval(0, 0),
            expected_agreement=0.0,
            kappa=0.0,
            kappa_se=0.0,
            kappa_ci95_low=0.0,
            kappa_ci95_high=0.0,
            landis_koch_band="insufficient items",
            confusion_matrix=matrix,
        )

    agree_count = 0
    counts_a: dict[str, int] = {c: 0 for c in cats}
    counts_b: dict[str, int] = {c: 0 for c in cats}
    for a, b in zip(labels_a, labels_b):
        matrix[a][b] += 1
        counts_a[a] += 1
        counts_b[b] += 1
        if a == b:
            agree_count += 1

    po_ci = wilson_interval(agree_count, n)
    po = agree_count / n
    pe = sum((counts_a[c] / n) * (counts_b[c] / n) for c in cats)

    if abs(1.0 - pe) < 1e-12:
        # Degenerate single-category case: perfect agreement has kappa = 1.0 by convention
        kappa = 1.0 if abs(1.0 - po) < 1e-12 else 0.0
        se = 0.0
    else:
        kappa = (po - pe) / (1.0 - pe)
        # Fleiss, Cohen & Everitt (1969) large-sample variance for unweighted Cohen's kappa
        p_row = {c: counts_a[c] / n for c in cats}
        p_col = {c: counts_b[c] / n for c in cats}
        term1 = sum(
            (matrix[c][c] / n) * (1.0 - (p_row[c] + p_col[c]) * (1.0 - kappa)) ** 2
            for c in cats
        )
        term2 = ((1.0 - kappa) ** 2) * sum(
            (matrix[ci][cj] / n) * ((p_col[ci] + p_row[cj]) ** 2)
            for ci in cats
            for cj in cats
            if ci != cj
        )
        term3 = (kappa - pe * (1.0 - kappa)) ** 2
        var = max(0.0, (term1 + term2 - term3) / (((1.0 - pe) ** 2) * n))
        se = math.sqrt(var)

    ci_low = max(-1.0, min(1.0, kappa - Z_95 * se))
    ci_high = max(-1.0, min(1.0, kappa + Z_95 * se))

    return CohensKappaReport(
        rater_a=rater_a,
        rater_b=rater_b,
        n_paired_items=n,
        categories=cats,
        observed_agreement=po_ci,
        expected_agreement=round(pe, 6),
        kappa=round(kappa, 6),
        kappa_se=round(se, 6),
        kappa_ci95_low=round(ci_low, 6),
        kappa_ci95_high=round(ci_high, 6),
        landis_koch_band=interpret_kappa_landis_koch(kappa),
        confusion_matrix=matrix,
    )


class FleissKappaReport(BaseModel):
    """Multi-rater inter-rater reliability report for M >= 2 raters (Fleiss 1971)."""

    model_config = ConfigDict(extra="forbid")

    raters: list[str]
    raters_per_item: int
    n_items: int
    categories: list[str]
    mean_pairwise_agreement: float
    expected_agreement: float
    fleiss_kappa: float
    fleiss_se: float
    fleiss_ci95_low: float
    fleiss_ci95_high: float
    landis_koch_band: str


def compute_fleiss_kappa(
    item_ratings: list[list[str]],
    rater_names: list[str] | None = None,
    categories: list[str] | None = None,
) -> FleissKappaReport:
    """Compute exact Fleiss' kappa (1971) with asymptotic standard error and 95% CI.

    `item_ratings` is a list of `N` items, where each item is a list of `M >= 2` category labels.
    """
    if not item_ratings:
        return FleissKappaReport(
            raters=rater_names or [],
            raters_per_item=0,
            n_items=0,
            categories=categories or [],
            mean_pairwise_agreement=0.0,
            expected_agreement=0.0,
            fleiss_kappa=0.0,
            fleiss_se=0.0,
            fleiss_ci95_low=0.0,
            fleiss_ci95_high=0.0,
            landis_koch_band="insufficient items",
        )

    m = len(item_ratings[0])
    if m < 2:
        raise ValueError("Fleiss' kappa requires at least 2 ratings per item.")
    for row in item_ratings:
        if len(row) != m:
            raise ValueError(
                "All items passed to compute_fleiss_kappa must have the same number of ratings."
            )

    n_items = len(item_ratings)
    cats = sorted(set(categories or []) | {lbl for row in item_ratings for lbl in row})
    cat_totals = {c: 0 for c in cats}
    p_items: list[float] = []

    for row in item_ratings:
        row_counts = {c: 0 for c in cats}
        for lbl in row:
            row_counts[lbl] += 1
            cat_totals[lbl] += 1
        # Pairwise agreement proportion P_i on item i
        pi = (sum(cnt * cnt for cnt in row_counts.values()) - m) / (m * (m - 1))
        p_items.append(pi)

    p_bar = sum(p_items) / n_items
    p_j = {c: cat_totals[c] / (n_items * m) for c in cats}
    p_e = sum(pj * pj for pj in p_j.values())

    if abs(1.0 - p_e) < 1e-12:
        kappa = 1.0 if abs(1.0 - p_bar) < 1e-12 else 0.0
        se = 0.0
    else:
        kappa = (p_bar - p_e) / (1.0 - p_e)
        sum_pj3 = sum(pj**3 for pj in p_j.values())
        denom = n_items * m * (m - 1) * ((1.0 - p_e) ** 2)
        numer = 2.0 * (p_e - (2 * m - 3) * (p_e**2) + 2 * (m - 2) * sum_pj3)
        var = max(0.0, numer / denom) if denom > 0 else 0.0
        se = math.sqrt(var)

    ci_low = max(-1.0, min(1.0, kappa - Z_95 * se))
    ci_high = max(-1.0, min(1.0, kappa + Z_95 * se))

    return FleissKappaReport(
        raters=rater_names or [f"rater_{i+1}" for i in range(m)],
        raters_per_item=m,
        n_items=n_items,
        categories=cats,
        mean_pairwise_agreement=round(p_bar, 6),
        expected_agreement=round(p_e, 6),
        fleiss_kappa=round(kappa, 6),
        fleiss_se=round(se, 6),
        fleiss_ci95_low=round(ci_low, 6),
        fleiss_ci95_high=round(ci_high, 6),
        landis_koch_band=interpret_kappa_landis_koch(kappa),
    )


class ClassClassificationMetrics(BaseModel):
    """Per-class precision, recall, F1, and support against human gold labels."""

    model_config = ConfigDict(extra="forbid")

    label: str
    support: int
    precision: float
    recall: float
    f1: float
    recall_wilson_ci95: ConfidenceInterval95


class JuryCalibrationReport(BaseModel):
    """Calibration report comparing Tier-2 LLM Jury consensus against human gold labels."""

    model_config = ConfigDict(extra="forbid")

    n_evaluated: int
    accuracy: ConfidenceInterval95
    macro_f1: float
    cohens_kappa_vs_human: CohensKappaReport
    per_class: list[ClassClassificationMetrics]


def compute_classification_calibration(
    gold_labels: list[str],
    pred_labels: list[str],
    categories: list[str] | None = None,
    pred_name: str = "llm_jury",
    gold_name: str = "human_gold",
) -> JuryCalibrationReport:
    """Evaluate predicted/jury labels against human gold labels with Wilson 95% CIs and kappa."""
    if len(gold_labels) != len(pred_labels):
        raise ValueError("gold_labels and pred_labels must have equal length.")
    n = len(gold_labels)
    cats = sorted(set(categories or []) | set(gold_labels) | set(pred_labels))
    correct = sum(1 for g, p in zip(gold_labels, pred_labels) if g == p)
    acc_ci = wilson_interval(correct, n)
    kappa_rep = compute_cohens_kappa(
        gold_labels, pred_labels, rater_a=gold_name, rater_b=pred_name, categories=cats
    )

    per_class: list[ClassClassificationMetrics] = []
    f1_scores: list[float] = []
    for c in cats:
        tp = sum(1 for g, p in zip(gold_labels, pred_labels) if g == c and p == c)
        fp = sum(1 for g, p in zip(gold_labels, pred_labels) if g != c and p == c)
        fn = sum(1 for g, p in zip(gold_labels, pred_labels) if g == c and p != c)
        support = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / support if support > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if support > 0:
            f1_scores.append(f1)
        per_class.append(
            ClassClassificationMetrics(
                label=c,
                support=support,
                precision=round(prec, 6),
                recall=round(rec, 6),
                f1=round(f1, 6),
                recall_wilson_ci95=wilson_interval(tp, support),
            )
        )

    macro_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0
    return JuryCalibrationReport(
        n_evaluated=n,
        accuracy=acc_ci,
        macro_f1=round(macro_f1, 6),
        cohens_kappa_vs_human=kappa_rep,
        per_class=per_class,
    )


class ReviewerPaceSummary(BaseModel):
    """Per-reviewer throughput and action counts."""

    model_config = ConfigDict(extra="forbid")

    reviewer_id: str
    labeled_count: int
    skipped_count: int
    flagged_count: int
    median_response_ms: float
    mean_response_ms: float


class BenchmarkReceipt(BaseModel):
    """Citable cryptographic reliability receipt emitted by `ctrain score`."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "0.1.0"
    generated_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    study_title: str = "ConductTraining Benchmark Receipt"
    deck_path: str | None = None
    deck_sha256: str | None = None
    judgments_path: str | None = None
    judgments_sha256: str | None = None
    total_deck_cards: int
    reviewers: list[ReviewerPaceSummary]
    pairwise_cohens_kappa: list[CohensKappaReport] = Field(default_factory=list)
    human_fleiss_kappa: FleissKappaReport | None = None
    jury_fleiss_kappa: FleissKappaReport | None = None
    jury_vs_human_calibration: JuryCalibrationReport | None = None
    receipt_sha256: str = ""


def _median(values: list[int]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    mid = len(s) // 2
    if len(s) % 2 == 1:
        return float(s[mid])
    return (s[mid - 1] + s[mid]) / 2.0


def score_dataset_reliability(
    cards: list[TaskCard],
    judgments: list[GoldJudgment],
    study_title: str = "ConductTraining Benchmark Receipt",
    deck_path: str | Path | None = None,
    judgments_path: str | Path | None = None,
) -> BenchmarkReceipt:
    """Compute complete inter-rater reliability, jury Fleiss' kappa, and human calibration receipt."""
    resolved_all = resolve_active_judgments(judgments, reviewer_id=None)
    by_reviewer: dict[str, dict[str, GoldJudgment]] = {}
    for composite_key, jdg in resolved_all.items():
        rev, cid = composite_key.split("::", 1)
        by_reviewer.setdefault(rev, {})[cid] = jdg

    reviewer_ids = sorted(by_reviewer.keys())
    reviewer_summaries: list[ReviewerPaceSummary] = []
    labeled_by_reviewer: dict[str, dict[str, str]] = {}

    for rev in reviewer_ids:
        rev_map = by_reviewer[rev]
        labeled = {cid: j.label for cid, j in rev_map.items() if j.action == "label" and j.label}
        labeled_by_reviewer[rev] = labeled
        skipped_n = sum(1 for j in rev_map.values() if j.action == "skip")
        flagged_n = sum(1 for j in rev_map.values() if j.action == "flag")
        times = [j.response_ms for j in rev_map.values() if j.action == "label" and j.response_ms > 0]
        reviewer_summaries.append(
            ReviewerPaceSummary(
                reviewer_id=rev,
                labeled_count=len(labeled),
                skipped_count=skipped_n,
                flagged_count=flagged_n,
                median_response_ms=round(_median(times), 1),
                mean_response_ms=round(sum(times) / len(times), 1) if times else 0.0,
            )
        )

    all_categories = sorted({c.value for card in cards for c in card.choices})

    # Pairwise Cohen's kappa across every pair of human reviewers sharing >= 1 item
    pairwise_reports: list[CohensKappaReport] = []
    for idx_a in range(len(reviewer_ids)):
        for idx_b in range(idx_a + 1, len(reviewer_ids)):
            ra = reviewer_ids[idx_a]
            rb = reviewer_ids[idx_b]
            shared_ids = sorted(set(labeled_by_reviewer[ra]) & set(labeled_by_reviewer[rb]))
            if shared_ids:
                pairwise_reports.append(
                    compute_cohens_kappa(
                        [labeled_by_reviewer[ra][cid] for cid in shared_ids],
                        [labeled_by_reviewer[rb][cid] for cid in shared_ids],
                        rater_a=ra,
                        rater_b=rb,
                        categories=all_categories,
                    )
                )

    # Human Fleiss' kappa when >= 3 human reviewers overlapped on common items
    human_fleiss: FleissKappaReport | None = None
    if len(reviewer_ids) >= 3:
        common_all = set(cards_id for cards_id in labeled_by_reviewer[reviewer_ids[0]])
        for rev in reviewer_ids[1:]:
            common_all &= set(labeled_by_reviewer[rev])
        if common_all:
            matrix_rows = [
                [labeled_by_reviewer[rev][cid] for rev in reviewer_ids]
                for cid in sorted(common_all)
            ]
            human_fleiss = compute_fleiss_kappa(
                matrix_rows, rater_names=reviewer_ids, categories=all_categories
            )

    # Jury Fleiss' kappa when cards contain >= 2 blind LLM juror votes in `jury_summary.votes`
    jury_fleiss: FleissKappaReport | None = None
    juror_rows: list[list[str]] = []
    juror_names: list[str] = []
    expected_m: int | None = None
    for card in cards:
        js = card.jury_summary
        if isinstance(js, dict) and isinstance(js.get("votes"), list) and len(js["votes"]) >= 2:
            votes_list = js["votes"]
            if expected_m is None:
                expected_m = len(votes_list)
                juror_names = [str(v.get("model_id", f"juror_{i+1}")) for i, v in enumerate(votes_list)]
            if len(votes_list) == expected_m:
                juror_rows.append([str(v["label"]) for v in votes_list])
    if juror_rows and expected_m and expected_m >= 2:
        jury_fleiss = compute_fleiss_kappa(
            juror_rows, rater_names=juror_names, categories=all_categories
        )

    # Adjudicated human gold per card (majority across human raters, breaking ties by first reviewer)
    human_gold_by_card: dict[str, str] = {}
    for card in cards:
        cid = card.card_id
        votes_for_card = [
            labeled_by_reviewer[rev][cid]
            for rev in reviewer_ids
            if cid in labeled_by_reviewer[rev]
        ]
        if votes_for_card:
            counts: dict[str, int] = {}
            for lbl in votes_for_card:
                counts[lbl] = counts.get(lbl, 0) + 1
            best_lbl = sorted(counts.items(), key=lambda kv: (-kv[1], votes_for_card.index(kv[0])))[0][0]
            human_gold_by_card[cid] = best_lbl

    # Jury-vs-Human calibration on cards that have both `jury_summary.consensus_label` and human gold
    calibration: JuryCalibrationReport | None = None
    cal_gold: list[str] = []
    cal_pred: list[str] = []
    for card in cards:
        cid = card.card_id
        js = card.jury_summary
        if cid in human_gold_by_card and isinstance(js, dict) and js.get("consensus_label"):
            cal_gold.append(human_gold_by_card[cid])
            cal_pred.append(str(js["consensus_label"]))
    if cal_gold:
        calibration = compute_classification_calibration(
            gold_labels=cal_gold,
            pred_labels=cal_pred,
            categories=all_categories,
            pred_name="llm_jury_consensus",
            gold_name="human_gold",
        )

    d_sha = file_sha256(deck_path) if deck_path and Path(deck_path).exists() else None
    j_sha = file_sha256(judgments_path) if judgments_path and Path(judgments_path).exists() else None

    receipt = BenchmarkReceipt(
        study_title=study_title,
        deck_path=str(deck_path) if deck_path else None,
        deck_sha256=d_sha,
        judgments_path=str(judgments_path) if judgments_path else None,
        judgments_sha256=j_sha,
        total_deck_cards=len(cards),
        reviewers=reviewer_summaries,
        pairwise_cohens_kappa=pairwise_reports,
        human_fleiss_kappa=human_fleiss,
        jury_fleiss_kappa=jury_fleiss,
        jury_vs_human_calibration=calibration,
    )
    payload = receipt.model_dump(mode="json", exclude={"receipt_sha256"})
    receipt.receipt_sha256 = canonical_sha256(payload)
    return receipt


def render_markdown_report(receipt: BenchmarkReceipt) -> str:
    """Format a publication- and grant-ready Markdown reliability summary (STYLE_GUIDE 1.0.0 compliant)."""
    lines: list[str] = [
        f"# {receipt.study_title}",
        "",
        f"- **Schema version:** `{receipt.schema_version}`",
        f"- **Generated (UTC):** `{receipt.generated_utc}`",
        f"- **Total deck cards:** {receipt.total_deck_cards}",
        f"- **Receipt SHA-256:** `{receipt.receipt_sha256}`",
    ]
    if receipt.deck_sha256:
        lines.append(f"- **Deck SHA-256:** `{receipt.deck_sha256}`")
    if receipt.judgments_sha256:
        lines.append(f"- **Judgments SHA-256:** `{receipt.judgments_sha256}`")
    lines.append("")

    lines.extend(
        [
            "## Reviewer Throughput",
            "",
            "| Reviewer | Labeled | Skipped | Flagged | Median Pace (s/card) | Mean Pace (s/card) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for rev in receipt.reviewers:
        lines.append(
            f"| `{rev.reviewer_id}` | {rev.labeled_count} | {rev.skipped_count} | {rev.flagged_count} "
            f"| {rev.median_response_ms / 1000.0:.2f} | {rev.mean_response_ms / 1000.0:.2f} |"
        )
    lines.append("")

    if receipt.pairwise_cohens_kappa:
        lines.extend(
            [
                "## Pairwise Inter-Rater Reliability (Cohen's Kappa)",
                "",
                "| Rater Pair | Paired N | Observed Agreement (95% Wilson CI) | Cohen's Kappa (95% CI) | Landis-Koch Band |",
                "| --- | ---: | --- | --- | --- |",
            ]
        )
        for rep in receipt.pairwise_cohens_kappa:
            oa = rep.observed_agreement
            lines.append(
                f"| `{rep.rater_a}` vs `{rep.rater_b}` | {rep.n_paired_items} "
                f"| {oa.estimate:.3f} ({oa.ci95_low:.3f} to {oa.ci95_high:.3f}) "
                f"| {rep.kappa:.3f} ({rep.kappa_ci95_low:.3f} to {rep.kappa_ci95_high:.3f}) "
                f"| {rep.landis_koch_band} |"
            )
        lines.append("")

    if receipt.human_fleiss_kappa:
        fk = receipt.human_fleiss_kappa
        lines.extend(
            [
                "## Multi-Rater Human Reliability (Fleiss' Kappa)",
                "",
                f"- **Raters ({fk.raters_per_item}):** {', '.join(f'`{r}`' for r in fk.raters)}",
                f"- **Shared items:** {fk.n_items}",
                f"- **Mean pairwise agreement:** {fk.mean_pairwise_agreement:.3f}",
                f"- **Fleiss' kappa:** {fk.fleiss_kappa:.3f} (95% CI: {fk.fleiss_ci95_low:.3f} to {fk.fleiss_ci95_high:.3f}; {fk.landis_koch_band})",
                "",
            ]
        )

    if receipt.jury_fleiss_kappa:
        jfk = receipt.jury_fleiss_kappa
        lines.extend(
            [
                "## Blind LLM Jury Reliability (Fleiss' Kappa)",
                "",
                f"- **Juror models ({jfk.raters_per_item}):** {', '.join(f'`{r}`' for r in jfk.raters)}",
                f"- **Evaluated items:** {jfk.n_items}",
                f"- **Mean pairwise agreement:** {jfk.mean_pairwise_agreement:.3f}",
                f"- **Fleiss' kappa:** {jfk.fleiss_kappa:.3f} (95% CI: {jfk.fleiss_ci95_low:.3f} to {jfk.fleiss_ci95_high:.3f}; {jfk.landis_koch_band})",
                "",
            ]
        )

    if receipt.jury_vs_human_calibration:
        cal = receipt.jury_vs_human_calibration
        acc = cal.accuracy
        ck = cal.cohens_kappa_vs_human
        lines.extend(
            [
                "## LLM Jury vs. Human Gold Calibration",
                "",
                f"- **Evaluated items:** {cal.n_evaluated}",
                f"- **Accuracy:** {acc.estimate:.3f} (95% Wilson CI: {acc.ci95_low:.3f} to {acc.ci95_high:.3f})",
                f"- **Macro F1:** {cal.macro_f1:.3f}",
                f"- **Cohen's kappa vs. human gold:** {ck.kappa:.3f} (95% CI: {ck.kappa_ci95_low:.3f} to {ck.kappa_ci95_high:.3f})",
                "",
                "| Class | Gold Support | Precision | Recall (95% Wilson CI) | F1 |",
                "| --- | ---: | ---: | --- | ---: |",
            ]
        )
        for cls in cal.per_class:
            rc = cls.recall_wilson_ci95
            lines.append(
                f"| `{cls.label}` | {cls.support} | {cls.precision:.3f} "
                f"| {cls.recall:.3f} ({rc.ci95_low:.3f} to {rc.ci95_high:.3f}) | {cls.f1:.3f} |"
            )
        lines.append("")

    lines.append(
        "> Scores and agreement figures above are research and dataset quality measures computed from recorded judgments."
    )
    return "\n".join(lines) + "\n"


def run_score_files(
    deck_path: str | Path,
    judgments_path: str | Path,
    receipt_out: str | Path = "BENCHMARK_RECEIPT.json",
    markdown_out: str | Path | None = None,
    study_title: str = "ConductTraining Benchmark Receipt",
) -> tuple[BenchmarkReceipt, str]:
    """Load deck + judgments from disk, compute reliability receipt, and write outputs."""
    cards = load_cards(deck_path)
    judgments = load_judgments_jsonl(judgments_path)
    receipt = score_dataset_reliability(
        cards=cards,
        judgments=judgments,
        study_title=study_title,
        deck_path=deck_path,
        judgments_path=judgments_path,
    )
    md = render_markdown_report(receipt)

    out_json = Path(receipt_out)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(receipt.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    if markdown_out:
        out_md = Path(markdown_out)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")

    return receipt, md
