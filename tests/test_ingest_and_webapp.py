"""Unit & integration tests for universal data ingestion (`ingest.py`), `ctrain start`, and generic `webapp.py`."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import urllib.request
import pytest

from conducttraining import (
    TaskType,
    build_static_webapp_html,
    export_static_webapp,
    ingest_any_data,
    parse_labels_spec,
)
from conducttraining.cli import main as ctrain_main, prepare_start_session


def test_parse_labels_spec_and_limits() -> None:
    choices = parse_labels_spec("Option A, Option B, Option A")
    assert [c.key for c in choices] == ["1", "2", "3"]
    assert [c.value for c in choices] == ["option_a", "option_b", "option_a_3"]

    with pytest.raises(ValueError):
        parse_labels_spec(",".join(f"L{i}" for i in range(10)))


def test_ingest_csv_tsv_txt_json_and_image_folder(tmp_path: Path) -> None:
    # 1. CSV text + group auto-detection
    csv_file = tmp_path / "tickets.csv"
    csv_file.write_text(
        'id,thread_id,message,priority\n'
        't1,th_10,"Billing page failed to load invoice.",high\n'
        't2,th_10,"Follow-up: invoice PDF downloaded after refresh.",low\n',
        encoding="utf-8",
    )
    cards_csv = ingest_any_data(
        csv_file,
        prompt="Classify ticket category.",
        labels="Billing,Technical,Other",
        text_col="message",
    )
    assert len(cards_csv) == 2
    assert cards_csv[0].task_type == TaskType.TEXT_CLASSIFICATION
    assert cards_csv[0].group_id == "th_10"
    assert cards_csv[0].valid_label_values() == {"billing", "technical", "other"}
    assert cards_csv[0].metadata["priority"] == "high"

    # 2. TSV pairwise A/B preference auto-detection
    tsv_file = tmp_path / "pairs.tsv"
    tsv_file.write_text(
        "id\tquestion\tresponse_a\tresponse_b\n"
        "p1\tExplain caching\tClear explanation.\tVague explanation.\n",
        encoding="utf-8",
    )
    cards_tsv = ingest_any_data(tsv_file)
    assert len(cards_tsv) == 1
    assert cards_tsv[0].task_type == TaskType.PAIRWISE_DPO
    assert cards_tsv[0].option_a == "Clear explanation."
    assert cards_tsv[0].option_b == "Vague explanation."

    # 3. TXT lines
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("First line item\n\nSecond line item\n", encoding="utf-8")
    cards_txt = ingest_any_data(txt_file, prompt="Rate clarity", labels="Clear,Unclear")
    assert len(cards_txt) == 2
    assert cards_txt[1].text == "Second line item"

    # 4. Arbitrary JSON object list
    json_file = tmp_path / "records.json"
    json_file.write_text(
        json.dumps({"items": [{"doc_id": "d1", "claim": "Sky is blue", "body": "Daytime sky appears blue."}]}),
        encoding="utf-8",
    )
    cards_json = ingest_any_data(json_file)
    assert len(cards_json) == 1
    assert cards_json[0].task_type == TaskType.QUOTE_VERIFICATION
    assert cards_json[0].claim == "Sky is blue"

    # 5. Folder of images
    img_dir = tmp_path / "shapes"
    (img_dir / "batch1").mkdir(parents=True)
    (img_dir / "batch1" / "circle_01.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"></svg>', encoding="utf-8")
    (img_dir / "batch1" / "square_02.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"></svg>', encoding="utf-8")
    cards_img = ingest_any_data(img_dir, prompt="Identify shape", labels="Circle,Square")
    assert len(cards_img) == 2
    assert all(c.task_type == TaskType.VISION_CARD for c in cards_img)
    assert all(c.group_id == "batch1" for c in cards_img)


def test_cli_ingest_and_prepare_start_session_ephemeral_port(tmp_path: Path) -> None:
    raw_csv = tmp_path / "items.csv"
    raw_csv.write_text("id,text\nr1,First sample item\nr2,Second sample item\n", encoding="utf-8")
    out_jsonl = tmp_path / "ingested.jsonl"

    rc = ctrain_main(
        [
            "ingest",
            str(raw_csv),
            "--prompt",
            "Is this actionable?",
            "--labels",
            "Yes,No,Unsure",
            "-o",
            str(out_jsonl),
        ]
    )
    assert rc == 0
    assert out_jsonl.exists()

    httpd, store, deck_file = prepare_start_session(
        raw_csv,
        prompt="Is this actionable?",
        labels="Yes,No,Unsure",
        host="127.0.0.1",
        port=0,
    )
    host, port = httpd.server_address[:2]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        assert deck_file.exists()
        assert len(store.cards) == 2
        with urllib.request.urlopen(f"http://{host}:{port}/api/deck?reviewer=alice") as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        assert payload["ok"] is True
        assert len(payload["cards"]) == 2
        assert [c["label"] for c in payload["cards"][0]["choices"]] == ["Yes", "No", "Unsure"]
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_generic_static_webapp_has_zero_presets_and_clean_controls(tmp_path: Path) -> None:
    html = build_static_webapp_html()
    assert "presetSelect" not in html
    assert "PRESETS" not in html
    assert "dropzone" in html
    assert "columnSelect" in html
    assert "promptInput" in html
    assert "labelsInput" in html
    assert "conducttraining_colab_trainer.ipynb" in html
    assert "\u2014" not in html  # STYLE_GUIDE 1.0.0: no em dashes

    out_index = export_static_webapp(tmp_path / "web")
    assert out_index.exists()
    assert out_index.name == "index.html"
