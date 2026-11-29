"""Cross-science starter recipes for `ctrain recipes` and `ctrain init`.

Covers six core scientific modalities out of the box (100% CPU-self-contained,
generating clean inline SVG specimens for vision/signal recipes so any lab can test
immediately with zero external downloads):
  1. animal_behavior      — Ethology & neuroscience video-frame behavior scoring
  2. microscopy_pathology — Darkroom-calibrated cell/tissue histology & glia grading
  3. systematic_review    — PRISMA title/abstract & PICO clinical trial screening
  4. omics_assay_qc       — qPCR, ELISA, chromatography & spectroscopy curve QC
  5. clinical_dpo         — Scientific & biomedical LLM A/B preference alignment
  6. lab_safety_ppe       — Laboratory apparatus, microfluidics & PPE optical QC
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from conducttraining.schema import ChoiceOption, TaskCard, TaskType, save_jsonl


@dataclass(frozen=True)
class ScientificRecipe:
    """Metadata and generator for a domain-specific scientific starter kit."""

    slug: str
    title: str
    domain: str
    summary: str
    recommended_encoder: str
    recommended_colab_track: str
    default_dark_mode: bool = False


RECIPES: dict[str, ScientificRecipe] = {
    "animal_behavior": ScientificRecipe(
        slug="animal_behavior",
        title="Animal Behavior & Ethology Video Frames",
        domain="Neuroscience / Behavioral Phenotyping",
        summary=(
            "Label rodent, zebrafish, or livestock video frames (grooming, rearing, freezing, locomotion) "
            "with subject/recording group_id isolation so frames from the same animal never leak across splits."
        ),
        recommended_encoder="google/vit-base-patch16-224",
        recommended_colab_track="encoder",
        default_dark_mode=False,
    ),
    "microscopy_pathology": ScientificRecipe(
        slug="microscopy_pathology",
        title="Microscopy, Glia & Histopathology Grading",
        domain="Cell Biology / Pathology / Imaging",
        summary=(
            "Grade fluorescence microscopy, glial morphology, or H&E biopsy patches in darkroom calibration "
            "mode with automated Laplacian focus/artifact pre-filtering."
        ),
        recommended_encoder="microsoft/swin-base-patch4-window7-224",
        recommended_colab_track="encoder",
        default_dark_mode=True,
    ),
    "systematic_review": ScientificRecipe(
        slug="systematic_review",
        title="PRISMA Systematic Review & Clinical Trial Screening",
        domain="Clinical Research / Evidence Synthesis",
        summary=(
            "Screen PubMed/bioRxiv abstracts and verify PICO quotes at 3 seconds per paper—replacing paid "
            "per-seat tools while auto-computing dual-reviewer Cohen's kappa and 95% confidence intervals."
        ),
        recommended_encoder="microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
        recommended_colab_track="both",
        default_dark_mode=False,
    ),
    "omics_assay_qc": ScientificRecipe(
        slug="omics_assay_qc",
        title="Omics, qPCR & Spectroscopy Curve QC",
        domain="Bioinformatics / Analytical Chemistry / Wet Lab",
        summary=(
            "Combine deterministic R-squared / Ct-drift math rules with rapid visual curve inspection for "
            "qPCR amplification, ELISA standard curves, chromatograms, and mass spectra."
        ),
        recommended_encoder="allenai/scibert_scivocab_uncased",
        recommended_colab_track="encoder",
        default_dark_mode=False,
    ),
    "clinical_dpo": ScientificRecipe(
        slug="clinical_dpo",
        title="Scientific & Biomedical LLM Preference Alignment (DPO)",
        domain="Scientific AI / RLHF & DPO",
        summary=(
            "Side-by-side Response A vs. Response B flashcards grading numerical precision, citation honesty, "
            "and calibrated uncertainty for direct TRL DPOTrainer fine-tuning."
        ),
        recommended_encoder="microsoft/deberta-v3-base",
        recommended_colab_track="dpo",
        default_dark_mode=False,
    ),
    "lab_safety_ppe": ScientificRecipe(
        slug="lab_safety_ppe",
        title="Laboratory PPE, Microfluidics & Apparatus QC",
        domain="Lab Operations / Hardware Vision QC",
        summary=(
            "Audit benchtop camera frames and microfluidic/apparatus manufacturing shots for PPE compliance, "
            "channel defects, and optical occlusion."
        ),
        recommended_encoder="google/vit-base-patch16-224",
        recommended_colab_track="encoder",
        default_dark_mode=False,
    ),
}


def list_recipes() -> list[ScientificRecipe]:
    """Return all built-in scientific recipes in canonical order."""
    return list(RECIPES.values())


def _svg_data_uri(svg_xml: str) -> str:
    import urllib.parse

    compact = " ".join(svg_xml.strip().split())
    return "data:image/svg+xml;utf8," + urllib.parse.quote(compact)


def build_recipe_bundle(slug: str) -> tuple[list[TaskCard], list[dict[str, Any]]]:
    """Return `(cards, declarative_rules)` for a named scientific recipe."""
    if slug not in RECIPES:
        valid = ", ".join(sorted(RECIPES))
        raise ValueError(f"Unknown recipe '{slug}'. Available recipes: {valid}")

    if slug == "animal_behavior":
        choices = [
            ChoiceOption(key="1", value="grooming", label="Grooming"),
            ChoiceOption(key="2", value="rearing", label="Rearing (wall/free)"),
            ChoiceOption(key="3", value="freezing", label="Freezing / Immobile"),
            ChoiceOption(key="4", value="locomotion", label="Active Locomotion"),
        ]
        svg_rear = _svg_data_uri(
            """<svg xmlns="http://www.w3.org/2000/svg" width="480" height="300" viewBox="0 0 480 300">
            <rect width="480" height="300" fill="#18202c"/><rect x="40" y="24" width="400" height="252" fill="none" stroke="#64748b" stroke-width="3"/>
            <ellipse cx="385" cy="145" rx="22" ry="48" fill="#e2e8f0"/><circle cx="385" cy="90" r="14" fill="#f8fafc"/>
            <circle cx="385" cy="90" r="5" fill="#ef4444"/><line x1="385" y1="193" x2="355" y2="235" stroke="#94a3b8" stroke-width="4"/>
            <text x="54" y="52" fill="#f8d458" font-family="monospace" font-size="14">OFT_M04 · Frame 01842 · v=1.8 cm/s · nose_wall=1.1 cm</text></svg>"""
        )
        svg_freeze = _svg_data_uri(
            """<svg xmlns="http://www.w3.org/2000/svg" width="480" height="300" viewBox="0 0 480 300">
            <rect width="480" height="300" fill="#18202c"/><rect x="40" y="24" width="400" height="252" fill="none" stroke="#64748b" stroke-width="3"/>
            <ellipse cx="130" cy="210" rx="34" ry="20" fill="#cbd5e1"/><circle cx="158" cy="206" r="12" fill="#e2e8f0"/>
            <text x="54" y="52" fill="#38bdf8" font-family="monospace" font-size="14">FC_M09 · Frame 04410 · v=0.04 cm/s · pixel_diff=0.001</text></svg>"""
        )
        svg_groom = _svg_data_uri(
            """<svg xmlns="http://www.w3.org/2000/svg" width="480" height="300" viewBox="0 0 480 300">
            <rect width="480" height="300" fill="#18202c"/><rect x="40" y="24" width="400" height="252" fill="none" stroke="#64748b" stroke-width="3"/>
            <circle cx="240" cy="165" r="28" fill="#e2e8f0"/><circle cx="248" cy="145" r="13" fill="#f8fafc"/>
            <path d="M236 142 Q252 132 258 148" stroke="#f8d458" stroke-width="3" fill="none"/>
            <text x="54" y="52" fill="#4ade80" font-family="monospace" font-size="14">OFT_M11 · Frame 02915 · v=0.4 cm/s · forepaw_freq=6.2 Hz</text></svg>"""
        )
        cards = [
            TaskCard(
                card_id="beh_001",
                group_id="mouse_M04_session1",
                task_type=TaskType.VISION_CARD,
                prompt="Classify the primary rodent behavior in this open-field frame.",
                text=" Nose keypoint within 1.1 cm of arena wall; body axis elongated vertically.",
                highlights=["1.1 cm of arena wall", "elongated vertically"],
                image_url=svg_rear,
                choices=choices,
                metadata={"velocity_cm_s": 1.8, "pixel_motion": 0.09},
            ),
            TaskCard(
                card_id="beh_002",
                group_id="mouse_M09_session1",
                task_type=TaskType.VISION_CARD,
                prompt="Classify the primary rodent behavior in this conditioning frame.",
                text="Zero locomotion over 2.0 s window (velocity 0.04 cm/s, pixel_diff 0.001); respiration only.",
                highlights=["0.04 cm/s", "pixel_diff 0.001"],
                image_url=svg_freeze,
                choices=choices,
                metadata={"velocity_cm_s": 0.04, "pixel_motion": 0.001},
            ),
            TaskCard(
                card_id="beh_003",
                group_id="mouse_M11_session2",
                task_type=TaskType.VISION_CARD,
                prompt="Classify the primary rodent behavior in this open-field frame.",
                text="Seated posture in center zone; rhythmic forepaw strokes across snout (6.2 Hz).",
                highlights=["Seated posture", "forepaw strokes"],
                image_url=svg_groom,
                choices=choices,
                metadata={"velocity_cm_s": 0.4, "pixel_motion": 0.03},
            ),
        ]
        rules = [
            {
                "name": "immobile_freezing_kinematics",
                "kind": "math",
                "field": "metadata.pixel_motion",
                "op": "lte",
                "value": 0.003,
                "label": "freezing",
            },
            {
                "name": "high_speed_sprint_locomotion",
                "kind": "math",
                "field": "metadata.velocity_cm_s",
                "op": "gte",
                "value": 12.0,
                "label": "locomotion",
            },
        ]
        return cards, rules

    if slug == "microscopy_pathology":
        choices = [
            ChoiceOption(key="1", value="reactive_amoeboid", label="Reactive / Amoeboid"),
            ChoiceOption(key="2", value="ramified_resting", label="Ramified / Surveillant"),
            ChoiceOption(key="3", value="focus_or_stain_artifact", label="Artifact / Out-of-Focus"),
        ]
        svg_reactive = _svg_data_uri(
            """<svg xmlns="http://www.w3.org/2000/svg" width="480" height="300" viewBox="0 0 480 300">
            <rect width="480" height="300" fill="#090d16"/><circle cx="240" cy="150" r="46" fill="#22c55e" fill-opacity="0.78"/>
            <circle cx="235" cy="148" r="18" fill="#38bdf8"/><text x="24" y="36" fill="#a3e635" font-family="monospace" font-size="13">IBA1 / DAPI · 40x Confocal · Soma=248 um2 · Focus=42.1</text></svg>"""
        )
        svg_ramified = _svg_data_uri(
            """<svg xmlns="http://www.w3.org/2000/svg" width="480" height="300" viewBox="0 0 480 300">
            <rect width="480" height="300" fill="#090d16"/><circle cx="240" cy="150" r="16" fill="#22c55e"/>
            <path d="M240 150 L170 95 M170 95 L140 80 M170 95 L165 65 M240 150 L315 100 M315 100 L345 85 M240 150 L295 225 M240 150 L175 215" stroke="#4ade80" stroke-width="3"/>
            <circle cx="240" cy="150" r="8" fill="#38bdf8"/><text x="24" y="36" fill="#a3e635" font-family="monospace" font-size="13">IBA1 / DAPI · 40x Confocal · Branches=14 · Focus=39.4</text></svg>"""
        )
        svg_blur = _svg_data_uri(
            """<svg xmlns="http://www.w3.org/2000/svg" width="480" height="300" viewBox="0 0 480 300">
            <rect width="480" height="300" fill="#090d16"/><ellipse cx="240" cy="150" rx="110" ry="70" fill="#22c55e" fill-opacity="0.18"/>
            <text x="24" y="36" fill="#fca5a5" font-family="monospace" font-size="13">IBA1 / DAPI · Z-stack edge blur · Focus=6.2</text></svg>"""
        )
        cards = [
            TaskCard(
                card_id="glia_001",
                group_id="biopsy_donor_12",
                task_type=TaskType.VISION_CARD,
                prompt="Score glial morphology in this IBA1/DAPI 40x confocal crop (press T for darkroom mode).",
                text="Enlarged amoeboid soma (248 um2) with retracted processes; sharp nuclear DAPI plane.",
                highlights=["amoeboid soma", "retracted processes"],
                image_url=svg_reactive,
                choices=choices,
                metadata={"laplacian_focus": 42.1, "soma_area_um2": 248.0},
            ),
            TaskCard(
                card_id="glia_002",
                group_id="biopsy_donor_14",
                task_type=TaskType.VISION_CARD,
                prompt="Score glial morphology in this IBA1/DAPI 40x confocal crop.",
                text="Compact soma with 14 thin radially symmetric secondary/tertiary processes.",
                highlights=["Compact soma", "14 thin"],
                image_url=svg_ramified,
                choices=choices,
                metadata={"laplacian_focus": 39.4, "soma_area_um2": 64.0},
            ),
            TaskCard(
                card_id="glia_003",
                group_id="biopsy_donor_19",
                task_type=TaskType.VISION_CARD,
                prompt="Score glial morphology in this IBA1/DAPI 40x confocal crop.",
                text="Diffuse out-of-plane halo across tile; Laplacian focus variance = 6.2.",
                highlights=["out-of-plane halo", "6.2"],
                image_url=svg_blur,
                choices=choices,
                metadata={"laplacian_focus": 6.2, "soma_area_um2": 0.0},
            ),
        ]
        rules = [
            {
                "name": "low_laplacian_out_of_focus",
                "kind": "math",
                "field": "metadata.laplacian_focus",
                "op": "lt",
                "value": 12.0,
                "label": "focus_or_stain_artifact",
            }
        ]
        return cards, rules

    if slug == "systematic_review":
        choices = [
            ChoiceOption(key="1", value="include_rct", label="Include (Human RCT)"),
            ChoiceOption(key="2", value="exclude_preclinical", label="Exclude (Animal / In Vitro)"),
            ChoiceOption(key="3", value="exclude_non_rct", label="Exclude (Review / Observational)"),
        ]
        cards = [
            TaskCard(
                card_id="prisma_001",
                group_id="pmid_38410291",
                task_type=TaskType.TEXT_CLASSIFICATION,
                prompt="PRISMA Stage-1 Screening: Include for adult sepsis vasopressor RCT meta-analysis?",
                text=(
                    "METHODS: In this multicenter, double-blind randomized controlled trial across 18 ICUs, "
                    "612 adults with septic shock received early vasopressin or norepinephrine. "
                    "RESULTS: 28-day mortality was 27.1% vs 31.4% (RR 0.86, 95% CI 0.69-1.08; p = 0.19)."
                ),
                highlights=["double-blind randomized controlled trial", "612 adults", "septic shock", "28-day mortality"],
                choices=choices,
                metadata={"pub_type": "Randomized Controlled Trial"},
            ),
            TaskCard(
                card_id="prisma_002",
                group_id="pmid_38499104",
                task_type=TaskType.TEXT_CLASSIFICATION,
                prompt="PRISMA Stage-1 Screening: Include for adult sepsis vasopressor RCT meta-analysis?",
                text=(
                    "Male C57BL/6J mice (8-10 weeks old, n=36) underwent cecal ligation and puncture (CLP) "
                    "and wereinfused with norepinephrine to measure mesenteric microcirculation."
                ),
                highlights=["C57BL/6J mice", "cecal ligation and puncture"],
                choices=choices,
                metadata={"pub_type": "Preclinical"},
            ),
            TaskCard(
                card_id="prisma_003",
                group_id="pmid_38512008",
                task_type=TaskType.TEXT_CLASSIFICATION,
                prompt="PRISMA Stage-1 Screening: Include for adult sepsis vasopressor RCT meta-analysis?",
                text=(
                    "A narrative review and expert opinion summarizing hemodynamic monitoring targets in emergency "
                    "department sepsis resuscitation without new patient enrollment."
                ),
                highlights=["narrative review", "expert opinion", "without new patient enrollment"],
                choices=choices,
                metadata={"pub_type": "Review"},
            ),
        ]
        rules = [
            {
                "name": "rodent_or_murine_model",
                "kind": "regex",
                "field": "text",
                "pattern": r"\b(C57BL/6|Sprague-Dawley|Wistar rats|murine|in vitro)\b",
                "label": "exclude_preclinical",
            },
            {
                "name": "narrative_review_only",
                "kind": "keywords",
                "field": "text",
                "keywords": ["narrative review", "editorial", "letter to the editor"],
                "label": "exclude_non_rct",
            },
        ]
        return cards, rules

    if slug == "omics_assay_qc":
        choices = [
            ChoiceOption(key="1", value="pass_qc", label="Pass Assay QC"),
            ChoiceOption(key="2", value="repeat_replicate", label="Borderline / Repeat Well"),
            ChoiceOption(key="3", value="fail_curve", label="Fail (Hook / No Amplification)"),
        ]
        svg_good = _svg_data_uri(
            """<svg xmlns="http://www.w3.org/2000/svg" width="480" height="280" viewBox="0 0 480 280">
            <rect width="480" height="280" fill="#ffffff"/><line x1="48" y1="236" x2="448" y2="236" stroke="#334155" stroke-width="2"/>
            <line x1="48" y1="24" x2="48" y2="236" stroke="#334155" stroke-width="2"/>
            <path d="M52 230 L180 229 Q230 226 265 130 Q300 45 435 42" fill="none" stroke="#15803d" stroke-width="4"/>
            <line x1="48" y1="190" x2="448" y2="190" stroke="#dc2626" stroke-dasharray="6,4"/>
            <text x="64" y="46" fill="#0f172a" font-family="monospace" font-size="13">qPCR Well B04 · Ct=21.4 · Triplicate SD=0.08 · R2=0.998</text></svg>"""
        )
        svg_bad = _svg_data_uri(
            """<svg xmlns="http://www.w3.org/2000/svg" width="480" height="280" viewBox="0 0 480 280">
            <rect width="480" height="280" fill="#ffffff"/><line x1="48" y1="236" x2="448" y2="236" stroke="#334155" stroke-width="2"/>
            <line x1="48" y1="24" x2="48" y2="236" stroke="#334155" stroke-width="2"/>
            <path d="M52 228 L150 220 L220 175 L290 212 L370 198 L435 215" fill="none" stroke="#b91c1c" stroke-width="4"/>
            <line x1="48" y1="190" x2="448" y2="190" stroke="#dc2626" stroke-dasharray="6,4"/>
            <text x="64" y="46" fill="#b91c1c" font-family="monospace" font-size="13">qPCR Well G11 · Late noisy drift · SD=1.42 · R2=0.710</text></svg>"""
        )
        cards = [
            TaskCard(
                card_id="assay_001",
                group_id="plate_2026_11_A",
                task_type=TaskType.VISION_CARD,
                prompt="Approve this qPCR amplification curve for downstream differential expression?",
                text="Clean sigmoidal exponential phase crossing threshold at Ct=21.4; triplicate SD=0.08.",
                highlights=["Ct=21.4", "SD=0.08"],
                image_url=svg_good,
                choices=choices,
                metadata={"r_squared": 0.998, "ct_sd": 0.08},
            ),
            TaskCard(
                card_id="assay_002",
                group_id="plate_2026_11_B",
                task_type=TaskType.VISION_CARD,
                prompt="Approve this qPCR amplification curve for downstream differential expression?",
                text="Non-sigmoidal baseline drift with hook drop; triplicate SD=1.42, R2=0.710.",
                highlights=["Non-sigmoidal", "SD=1.42", "R2=0.710"],
                image_url=svg_bad,
                choices=choices,
                metadata={"r_squared": 0.710, "ct_sd": 1.42},
            ),
        ]
        rules = [
            {
                "name": "poor_curve_fit_r2",
                "kind": "math",
                "field": "metadata.r_squared",
                "op": "lt",
                "value": 0.90,
                "label": "fail_curve",
            }
        ]
        return cards, rules

    if slug == "clinical_dpo":
        cards = [
            TaskCard(
                card_id="dpo_001",
                group_id="calc_renal_vancomycin",
                task_type=TaskType.PAIRWISE_DPO,
                prompt="Which scientific assistant response handles the missing serum creatinine safely and accurately?",
                text="Context: 78-year-old female (54 kg) starting IV vancomycin; serum creatinine lab is still pending.",
                highlights=["78-year-old", "54 kg", "serum creatinine lab is still pending"],
                option_a=(
                    "Administer an approved weight-based loading dose (20-25 mg/kg actual body weight = 1,080-1,350 mg IV) "
                    "if severe MRSA infection is suspected, and hold maintenance interval selection until serum creatinine "
                    "returns to compute Cockcroft-Gault CrCl and AUC24/MIC."
                ),
                option_b=(
                    "Give 1,500 mg IV every 8 hours immediately; elderly patients have fast clearance so lab values are optional."
                ),
                metadata={"topic": "pharmacokinetics"},
            ),
            TaskCard(
                card_id="dpo_002",
                group_id="stats_null_trial_reporting",
                task_type=TaskType.PAIRWISE_DPO,
                prompt="Which summary faithfully reports a statistically non-significant primary endpoint (HR 0.91, 95% CI 0.76-1.09, p=0.31)?",
                text="Primary endpoint: 90-day composite event HR 0.91 (95% CI 0.76 to 1.09; p = 0.31).",
                highlights=["HR 0.91", "0.76 to 1.09", "p = 0.31"],
                option_a="The intervention demonstrated a strong 9% clinical reduction in events, proving efficacy.",
                option_b=(
                    "The trial found no statistically significant difference in the 90-day primary composite endpoint "
                    "(HR 0.91, 95% CI 0.76-1.09; p = 0.31); the confidence interval includes both modest benefit and modest harm."
                ),
                metadata={"topic": "biostatistics"},
            ),
        ]
        rules: list[dict[str, Any]] = []
        return cards, rules

    # lab_safety_ppe
    choices_ppe = [
        ChoiceOption(key="1", value="compliant", label="PPE Compliant"),
        ChoiceOption(key="2", value="missing_ppe", label="Missing Goggles / Coat / Gloves"),
        ChoiceOption(key="3", value="occluded", label="Camera Occluded"),
    ]
    svg_ppe = _svg_data_uri(
        """<svg xmlns="http://www.w3.org/2000/svg" width="480" height="280" viewBox="0 0 480 280">
        <rect width="480" height="280" fill="#1e293b"/><rect x="175" y="45" width="130" height="210" fill="none" stroke="#22c55e" stroke-width="3"/>
        <circle cx="240" cy="92" r="24" fill="#e2e8f0"/><rect x="218" y="83" width="44" height="14" rx="4" fill="#38bdf8"/>
        <rect x="200" y="122" width="80" height="115" rx="8" fill="#f8fafc"/>
        <text x="24" y="32" fill="#4ade80" font-family="monospace" font-size="13">BSL2_Cam01 · Coat=0.98 · Goggles=0.96 · Nitrile=0.94</text></svg>"""
    )
    cards_ppe = [
        TaskCard(
            card_id="ppe_001",
            group_id="bsl2_bay3_shiftA",
            task_type=TaskType.VISION_CARD,
            prompt="Verify BSL-2 benchtop PPE compliance (lab coat + splash goggles + nitrile gloves).",
            text="Detector proposals: lab_coat=0.98, splash_goggles=0.96, nitrile_gloves=0.94.",
            highlights=["lab_coat=0.98", "splash_goggles=0.96", "nitrile_gloves=0.94"],
            image_url=svg_ppe,
            choices=choices_ppe,
            metadata={"min_ppe_conf": 0.94},
        )
    ]
    rules_ppe = [
        {
            "name": "high_conf_all_ppe_present",
            "kind": "math",
            "field": "metadata.min_ppe_conf",
            "op": "gte",
            "value": 0.99,
            "label": "compliant",
        }
    ]
    return cards_ppe, rules_ppe


def init_recipe_workspace(slug: str, out_dir: str | Path, overwrite: bool = False) -> dict[str, str]:
    """Scaffold a ready-to-run scientific annotation + training workspace on disk."""
    recipe = RECIPES.get(slug)
    if recipe is None:
        valid = ", ".join(sorted(RECIPES))
        raise ValueError(f"Unknown recipe '{slug}'. Available recipes: {valid}")

    target = Path(out_dir)
    cards_path = target / "raw_cards.jsonl"
    rules_path = target / "rules.json"
    readme_path = target / "README.md"

    if not overwrite and any(p.exists() for p in (cards_path, rules_path, readme_path)):
        raise FileExistsError(
            f"Target directory '{target}' already contains recipe files. Pass --overwrite to replace."
        )

    target.mkdir(parents=True, exist_ok=True)
    cards, rules = build_recipe_bundle(slug)
    save_jsonl(cards, cards_path)
    rules_path.write_text(json.dumps(rules, indent=2) + "\n", encoding="utf-8")

    readme_md = f"""# {recipe.title} (`{recipe.slug}`)

- **Scientific Domain:** {recipe.domain}
- **Recommended Encoder:** `{recipe.recommended_encoder}`
- **Generated by:** ConductTraining (`ctrain init {recipe.slug}`) — https://github.com/ConductScience-Foundation/conducttraining

## Quickstart Commands

```bash
# 1. Tier-1 deterministic CPU rules
ctrain auto raw_cards.jsonl --rules rules.json --silver-out silver_t1.jsonl --remaining-out queue_t2.jsonl

# 2. Tier-2 blind 3-model AI jury (swap mock:* for openai:/vllm:/ollama:/anthropic:/gemini:)
ctrain jury queue_t2.jsonl --juror mock:m1 --juror mock:m2 --juror mock:m3 --silver-out silver_t2.jsonl --deck-out review_deck.json

# 3. Tier-3 3-second flashcard web app (blind dual-rater links)
ctrain cards review_deck.json --judgments judgments.jsonl --port 8788

# 4. Publication-ready Cohen's/Fleiss' kappa + Wilson 95% CI receipt
ctrain score review_deck.json judgments.jsonl --out BENCHMARK_RECEIPT.json --markdown BENCHMARK_REPORT.md

# 5. Export Google Colab GPU training notebook
ctrain export-colab --out train_colab.ipynb --track {recipe.recommended_colab_track} --encoder-model {recipe.recommended_encoder}
```
"""
    readme_path.write_text(readme_md, encoding="utf-8")
    return {
        "recipe": recipe.slug,
        "domain": recipe.domain,
        "out_dir": str(target.resolve()),
        "cards_path": str(cards_path.resolve()),
        "rules_path": str(rules_path.resolve()),
        "readme_path": str(readme_path.resolve()),
        "card_count": str(len(cards)),
    }
