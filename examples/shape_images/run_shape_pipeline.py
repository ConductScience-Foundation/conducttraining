"""Runnable end-to-end generic image folder ingestion + flashcard server quickstart."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import urllib.request

from conducttraining import run_score_files
from conducttraining.cli import prepare_start_session
from examples.shape_images.generate_sample_shapes import generate_shape_folder


def run_shape_demo(output_dir: Path | None = None) -> dict[str, object]:
    work = output_dir or Path(tempfile.mkdtemp(prefix="ctrain_shapes_"))
    work.mkdir(parents=True, exist_ok=True)
    assets_dir = generate_shape_folder(work)

    judgments_path = work / "shape_judgments.jsonl"
    deck_out = work / "shape_cards.jsonl"

    # 1-call `prepare_start_session` ingests the raw image folder and binds an ephemeral port
    httpd, _, deck_path = prepare_start_session(
        assets_dir,
        prompt="Which geometric shape is shown in this image?",
        labels="Circle,Square,Triangle,Empty",
        deck_out=deck_out,
        judgments_path=judgments_path,
        host="127.0.0.1",
        port=0,
    )
    host, port = httpd.server_address[:2]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/api/deck?reviewer=rater_1") as resp:
            deck_payload = json.loads(resp.read().decode("utf-8"))

        for idx, card_item in enumerate(deck_payload["cards"], start=1):
            cid = card_item["card_id"]
            media_url = f"http://{host}:{port}{card_item['resolved_image_url']}"
            with urllib.request.urlopen(media_url) as mresp:
                svg_bytes = mresp.read()
                assert b"<svg" in svg_bytes

            txt = (card_item.get("text") or "").lower()
            if "circle" in txt:
                chosen, key = "circle", "1"
            elif "square" in txt:
                chosen, key = "square", "2"
            elif "triangle" in txt:
                chosen, key = "triangle", "3"
            else:
                chosen, key = "empty", "4"

            for rater in ("rater_1", "rater_2"):
                req = urllib.request.Request(
                    f"http://{host}:{port}/api/judgment",
                    data=json.dumps(
                        {
                            "reviewer_id": rater,
                            "card_id": cid,
                            "action": "label",
                            "label": chosen,
                            "choice_key": key,
                            "response_ms": 1950 + idx * 50,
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
        study_title="Geometric Shape Labeling Reliability",
    )
    return {
        "work_dir": str(work),
        "card_count": receipt.total_deck_cards,
        "receipt_sha256": receipt.receipt_sha256,
        "markdown_report": md_report,
    }


if __name__ == "__main__":
    root_work = Path(__file__).resolve().parent.parent.parent / "work" / "shape_demo"
    res = run_shape_demo(root_work)
    print(res["markdown_report"])
    print(json.dumps({k: v for k, v in res.items() if k != "markdown_report"}, indent=2))
