"""HTTP integration and STYLE_GUIDE compliance tests for `conducttraining.server` and UI."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import urllib.error
import urllib.request

from conducttraining.jury import save_review_deck
from conducttraining.schema import TaskCard, TaskType
from conducttraining.server import create_flashcard_server


def _http_json(url: str, payload: dict | None = None) -> tuple[int, dict]:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_flashcard_server_blind_review_undo_and_media_jail(tmp_path: Path) -> None:
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "ok.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"></svg>', encoding="utf-8")
    secret_outside = tmp_path.parent / "outside_secret_test.svg"
    secret_outside.write_text("<svg></svg>", encoding="utf-8")

    try:
        cards = [
            TaskCard(
                card_id="c1",
                group_id="g1",
                task_type=TaskType.QUOTE_VERIFICATION,
                prompt="Verify claim",
                claim="Claim 1",
                text="Passage 1 supporting evidence.",
                highlights=["supporting evidence"],
                jury_summary={"consensus_label": "supported", "secret_llm_vote": "supported"},
            ),
            TaskCard(
                card_id="c2_vis",
                group_id="g2",
                task_type=TaskType.VISION_CARD,
                prompt="Inspect image",
                image_path="assets/ok.svg",
            ),
            TaskCard(
                card_id="c3_escape",
                group_id="g3",
                task_type=TaskType.VISION_CARD,
                prompt="Traversal attempt",
                image_path="../outside_secret_test.svg",
            ),
        ]
        deck_file = tmp_path / "review_deck.json"
        judgments_file = tmp_path / "judgments.jsonl"
        save_review_deck(cards, deck_file, deck_title="Unit Test Deck")

        httpd, _ = create_flashcard_server(
            deck_path=deck_file,
            judgments_path=judgments_file,
            host="127.0.0.1",
            port=0,
            media_root=tmp_path,
        )
        host, port = httpd.server_address[:2]
        base = f"http://{host}:{port}"
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()

        try:
            # 1. Verify UI HTML + STYLE_GUIDE 1.0.0 voice rules (no em dashes, no hype words)
            with urllib.request.urlopen(f"{base}/?reviewer=alice") as ui_resp:
                html = ui_resp.read().decode("utf-8")
            assert ui_resp.status == 200
            assert "--ct-primary: #F8D458" in html
            assert '[data-theme="dark"]' in html
            assert "\u2014" not in html  # No em dashes per STYLE_GUIDE.md 1.0.0
            for banned in ("revolutionary", "world-class", "seamless", "actionable insights"):
                assert banned not in html.lower()

            # 2. Verify /api/deck strips jury_summary for blind annotation
            st, alice_deck = _http_json(f"{base}/api/deck?reviewer=alice")
            assert st == 200
            assert len(alice_deck["cards"]) == 3
            assert "jury_summary" not in alice_deck["cards"][0]
            assert "secret_llm_vote" not in json.dumps(alice_deck)
            assert alice_deck["cards"][1]["resolved_image_url"] == "/api/media/c2_vis"

            # 3. Alice labels c1 and skips c2_vis; Bob stays isolated with 0 judgments
            st, res1 = _http_json(
                f"{base}/api/judgment",
                {
                    "reviewer_id": "alice",
                    "card_id": "c1",
                    "action": "label",
                    "label": "supported",
                    "choice_key": "1",
                    "response_ms": 2300,
                },
            )
            assert st == 200 and res1["stats"]["labeled_count"] == 1

            st, res2 = _http_json(
                f"{base}/api/judgment",
                {
                    "reviewer_id": "alice",
                    "card_id": "c2_vis",
                    "action": "skip",
                    "response_ms": 1400,
                },
            )
            assert st == 200 and res2["stats"]["skipped_count"] == 1

            st, bob_deck = _http_json(f"{base}/api/deck?reviewer=bob")
            assert st == 200
            assert bob_deck["stats"]["completed_count"] == 0
            assert bob_deck["active_judgments"] == {}

            # 4. Bob flags c1; Alice presses Undo (Z) -> reverts Alice's skip on c2_vis only!
            st, _ = _http_json(
                f"{base}/api/judgment",
                {
                    "reviewer_id": "bob",
                    "card_id": "c1",
                    "action": "flag",
                    "flag_reason": "ocr artifact",
                    "response_ms": 3100,
                },
            )
            assert st == 200

            st, undo_res = _http_json(f"{base}/api/undo", {"reviewer_id": "alice"})
            assert st == 200
            assert undo_res["undone_card_id"] == "c2_vis"
            assert set(undo_res["active_judgments"].keys()) == {"c1"}

            # Invalid label rejected cleanly with 400
            st_bad, _ = _http_json(
                f"{base}/api/judgment",
                {
                    "reviewer_id": "alice",
                    "card_id": "c1",
                    "action": "label",
                    "label": "not_a_valid_choice",
                },
            )
            assert st_bad == 400

            # 5. Media serving: valid local SVG returns 200; path traversal returns 403
            with urllib.request.urlopen(f"{base}/api/media/c2_vis") as media_ok:
                assert media_ok.status == 200
                assert b"<svg" in media_ok.read()

            st_escape, err_escape = _http_json(f"{base}/api/media/c3_escape")
            assert st_escape == 403
            assert "escapes" in err_escape["error"].lower()

            # Verify append-only JSONL contains all 4 immutable events (2 alice + 1 bob + 1 alice undo)
            lines = judgments_file.read_text(encoding="utf-8").strip().splitlines()
            assert len(lines) == 4
        finally:
            httpd.shutdown()
            httpd.server_close()
    finally:
        if secret_outside.exists():
            secret_outside.unlink()
