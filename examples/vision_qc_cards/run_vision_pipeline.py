"""Runnable end-to-end Vision QC flashcard quickstart (CPU + ephemeral HTTP port 127.0.0.1:0)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import urllib.request

from conducttraining import (
    AutoLabelPipeline,
    BlindJuryEngine,
    DeclarativeRuleSpec,
    MockJuryProvider,
    compile_declarative_rule,
    create_flashcard_server,
    load_cards,
    run_score_files,
    save_jsonl,
)
from conducttraining.jury import save_review_deck
from examples.vision_qc_cards.generate_sample_assets import generate_assets


def run_vision_demo(output_dir: Path | None = None) -> dict[str, object]:
    work = output_dir or Path(tempfile.mkdtemp(prefix="ctrain_vision_"))
    work.mkdir(parents=True, exist_ok=True)
    cards_path = generate_assets(work)
    cards = load_cards(cards_path)

    # Tier 1: Flag blurred/occluded camera frames deterministically via Laplacian sharpness
    blur_rule = compile_declarative_rule(
        DeclarativeRuleSpec(
            name="low_laplacian_sharpness",
            kind="math",
            field="metadata.laplacian_sharpness",
            op="lt",
            value=20.0,
            label="occluded",
        )
    )
    t1_silver, t2_queue, _, t1_summary = AutoLabelPipeline([blur_rule]).run_batch(cards)
    save_jsonl(t1_silver, work / "silver_tier1.jsonl")

    # Tier 2: Blind vision jury
    jury = BlindJuryEngine(
        jurors=[
            MockJuryProvider("mock-qwen2.5-vl", disagreement_rate=0.10),
            MockJuryProvider("mock-pixtral-12b", disagreement_rate=0.15),
            MockJuryProvider("mock-gemma3-vision", disagreement_rate=0.15),
        ],
        calibration_sample_rate=0.50,
        seed=7,
    )
    t2_silver, review_deck, _, t2_summary = jury.run_batch(t2_queue)
    deck_path = work / "vision_review_deck.json"
    save_review_deck(review_deck, deck_path, deck_title="Vision Apparatus & PPE QC")

    # Tier 3: Ephemeral HTTP server (127.0.0.1:0) serving SVG media & recording blind dual raters
    judgments_path = work / "vision_judgments.jsonl"
    httpd, _ = create_flashcard_server(
        deck_path=deck_path,
        judgments_path=judgments_path,
        host="127.0.0.1",
        port=0,
        media_root=work,
    )
    host, port = httpd.server_address[:2]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/api/deck?reviewer=inspector_1") as resp:
            deck_payload = json.loads(resp.read().decode("utf-8"))

        for card_item in deck_payload["cards"]:
            cid = card_item["card_id"]
            media_url = f"http://{host}:{port}{card_item['resolved_image_url']}"
            with urllib.request.urlopen(media_url) as mresp:
                svg_bytes = mresp.read()
                assert b"<svg" in svg_bytes

            chosen_label = "defect" if "crack" in (card_item.get("text") or "").lower() or cid == "vis_002" else "pass"
            for rater in ("inspector_1", "inspector_2"):
                req = urllib.request.Request(
                    f"http://{host}:{port}/api/judgment",
                    data=json.dumps(
                        {
                            "reviewer_id": rater,
                            "card_id": cid,
                            "action": "label",
                            "label": chosen_label,
                            "choice_key": "2" if chosen_label == "defect" else "1",
                            "response_ms": 2150,
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req) as jresp:
                    assert jresp.status == 200
    finally:
        httpd.shutdown()
        httpd.server_close()

    receipt, md_report = run_score_files(
        deck_path=deck_path,
        judgments_path=judgments_path,
        receipt_out=work / "BENCHMARK_RECEIPT.json",
        markdown_out=work / "BENCHMARK_REPORT.md",
        study_title="Vision QC Inter-Inspector Reliability",
    )
    return {
        "work_dir": str(work),
        "tier1_resolved": t1_summary.resolved_count,
        "tier2_silver": t2_summary.silver_count,
        "review_deck_count": t2_summary.review_deck_count,
        "receipt_sha256": receipt.receipt_sha256,
        "markdown_report": md_report,
    }


if __name__ == "__main__":
    root_work = Path(__file__).resolve().parent.parent.parent / "work" / "vision_demo"
    res = run_vision_demo(root_work)
    print(res["markdown_report"])
    print(json.dumps({k: v for k, v in res.items() if k != "markdown_report"}, indent=2))
