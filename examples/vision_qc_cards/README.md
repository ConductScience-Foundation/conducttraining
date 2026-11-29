# Vision QC Flashcards Quickstart

Demonstrates `vision_card` optical quality-control workflows for ConductScience apparatus manufacturing (Y-maze acrylic inspection) and vivarium PPE compliance:

1. **Deterministic Specimen Generator (`generate_sample_assets.py`):** Writes 4 crisp SVG inspection frames on CPU with zero GPU or external imaging libraries.
2. **Tier 1 (`AutoLabelPipeline`):** Flags blurred frames (`laplacian_sharpness < 20.0 -> occluded`) automatically.
3. **Tier 2 (`BlindJuryEngine`):** Routes remaining frames across a 3-model blind vision jury.
4. **Tier 3 (`create_flashcard_server`):** Serves path-jailed `/api/media/<card_id>` specimens in Dark Calibration Mode (`T` hotkey) and records blind dual-inspector judgments (`inspector_1` and `inspector_2`).

## Run End-to-End

```bash
python -m examples.vision_qc_cards.run_vision_pipeline
```

## Open Vision Deck in Browser

```bash
ctrain cards work/vision_demo/vision_review_deck.json --media-root work/vision_demo --port 8788
```

Then open `http://127.0.0.1:8788/?reviewer=inspector_1` and press `T` for Dark Calibration Mode.
