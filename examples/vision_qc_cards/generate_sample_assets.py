"""Generate deterministic CPU-only SVG laboratory inspection specimens for `vision_qc_cards`."""

from __future__ import annotations

from pathlib import Path

from conducttraining.schema import ChoiceOption, TaskCard, TaskType, save_jsonl

SPECIMEN_SVGS: dict[str, str] = {
    "maze_arm_clean.svg": """<svg xmlns="http://www.w3.org/2000/svg" width="480" height="320" viewBox="0 0 480 320">
  <rect width="480" height="320" fill="#181D26"/>
  <rect x="60" y="90" width="360" height="140" rx="10" fill="#D8DCE3" stroke="#F8D458" stroke-width="3"/>
  <line x1="240" y1="90" x2="240" y2="230" stroke="#9AA3B2" stroke-width="2" stroke-dasharray="6,6"/>
  <circle cx="240" cy="160" r="14" fill="#15803D"/>
  <text x="24" y="38" fill="#F5F6F8" font-family="sans-serif" font-size="16" font-weight="bold">Specimen A01: Acrylic Y-Maze Arm (Clean Calibration)</text>
</svg>""",
    "maze_arm_crack.svg": """<svg xmlns="http://www.w3.org/2000/svg" width="480" height="320" viewBox="0 0 480 320">
  <rect width="480" height="320" fill="#181D26"/>
  <rect x="60" y="90" width="360" height="140" rx="10" fill="#D8DCE3" stroke="#B91C1C" stroke-width="3"/>
  <polyline points="150,92 176,138 164,172 202,228" fill="none" stroke="#B91C1C" stroke-width="5"/>
  <text x="24" y="38" fill="#F5F6F8" font-family="sans-serif" font-size="16" font-weight="bold">Specimen A02: Acrylic Wall Hairline Fracture</text>
</svg>""",
    "ppe_goggles_pass.svg": """<svg xmlns="http://www.w3.org/2000/svg" width="480" height="320" viewBox="0 0 480 320">
  <rect width="480" height="320" fill="#181D26"/>
  <circle cx="240" cy="165" r="78" fill="#2A3242" stroke="#F8D458" stroke-width="3"/>
  <rect x="182" y="135" width="116" height="38" rx="12" fill="#93C5FD" stroke="#FFFFFF" stroke-width="3"/>
  <text x="24" y="38" fill="#F5F6F8" font-family="sans-serif" font-size="16" font-weight="bold">Specimen B01: Lab Eye Protection Seated</text>
</svg>""",
    "camera_occluded.svg": """<svg xmlns="http://www.w3.org/2000/svg" width="480" height="320" viewBox="0 0 480 320">
  <rect width="480" height="320" fill="#0E1015"/>
  <ellipse cx="235" cy="160" rx="180" ry="110" fill="#232730" opacity="0.92"/>
  <text x="24" y="38" fill="#A4ABB8" font-family="sans-serif" font-size="16" font-weight="bold">Specimen C01: Overhead Lens Condensation Blur</text>
</svg>""",
}


def generate_assets(base_dir: Path) -> Path:
    assets_dir = base_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    for filename, svg_content in SPECIMEN_SVGS.items():
        (assets_dir / filename).write_text(svg_content.strip() + "\n", encoding="utf-8")

    qc_choices = [
        ChoiceOption(key="1", value="pass", label="Pass QC"),
        ChoiceOption(key="2", value="defect", label="Surface Defect / Missing PPE"),
        ChoiceOption(key="3", value="occluded", label="Occluded / Re-image"),
    ]

    cards = [
        TaskCard(
            card_id="vis_001",
            group_id="batch_ymaze_01",
            task_type=TaskType.VISION_CARD,
            prompt="Inspect the behavioral apparatus floor and walls for optical defects.",
            text="Camera station 1: Y-maze arm A pre-ship inspection.",
            highlights=["Y-maze arm A"],
            image_path="assets/maze_arm_clean.svg",
            choices=qc_choices,
            metadata={"laplacian_sharpness": 88.4, "mock_consensus_label": "pass"},
        ),
        TaskCard(
            card_id="vis_002",
            group_id="batch_ymaze_01",
            task_type=TaskType.VISION_CARD,
            prompt="Inspect the behavioral apparatus floor and walls for optical defects.",
            text="Camera station 1: Y-maze arm B wall seam.",
            highlights=["wall seam"],
            image_path="assets/maze_arm_crack.svg",
            choices=qc_choices,
            metadata={"laplacian_sharpness": 79.1, "ambiguous": True, "mock_consensus_label": "defect"},
        ),
        TaskCard(
            card_id="vis_003",
            group_id="batch_ppe_02",
            task_type=TaskType.VISION_CARD,
            prompt="Verify operator eye protection before vivarium entry.",
            text="Entry vestibule frame 0042.",
            image_path="assets/ppe_goggles_pass.svg",
            choices=qc_choices,
            metadata={"laplacian_sharpness": 91.0, "ambiguous": True, "mock_consensus_label": "pass"},
        ),
        TaskCard(
            card_id="vis_004",
            group_id="batch_cage_03",
            task_type=TaskType.VISION_CARD,
            prompt="Assess overhead cage tracking frame quality.",
            text="Automated sharpness telemetry flagged low contrast.",
            highlights=["low contrast"],
            image_path="assets/camera_occluded.svg",
            choices=qc_choices,
            metadata={"laplacian_sharpness": 11.2, "mock_consensus_label": "occluded"},
        ),
    ]

    cards_path = base_dir / "vision_cards.jsonl"
    save_jsonl(cards, cards_path)
    return cards_path


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    out = generate_assets(here)
    print(f"Generated 4 SVG specimens and {out}")
