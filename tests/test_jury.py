"""Unit and local mock HTTP tests for Tier-2 blind LLM Jury (`conducttraining.jury`)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from typing import Any

from conducttraining.jury import (
    BlindJuryEngine,
    MockJuryProvider,
    OpenAICompatibleProvider,
    VLLMBatchProvider,
    compute_vote_entropy,
    verify_verbatim_quote,
)
from conducttraining.schema import TaskCard, TaskType


def test_verify_verbatim_quote_strictness() -> None:
    passage = "In 312 randomized participants, systolic blood pressure fell by 11.4 mmHg (p < 0.001)."
    assert verify_verbatim_quote("systolic blood pressure fell by 11.4 mmHg", [passage]) is True
    # Whitespace and smart quote normalization allowed
    assert verify_verbatim_quote("systolic   blood\npressure fell by 11.4 mmHg", [passage]) is True
    # Ellipsis splice rejected
    assert verify_verbatim_quote("In 312 randomized ... fell by 11.4 mmHg", [passage]) is False
    # Hallucinated paraphrase rejected
    assert verify_verbatim_quote("blood pressure dropped by 11.4 mmHg", [passage]) is False
    # Too short rejected
    assert verify_verbatim_quote("by 11", [passage], min_chars=8) is False


def test_vote_entropy_and_jury_routing() -> None:
    h0, n0 = compute_vote_entropy({"supported": 3}, num_classes=3)
    assert h0 == 0.0 and n0 == 0.0

    h_max, n_max = compute_vote_entropy({"supported": 1, "unsupported": 1, "contradicted": 1}, num_classes=3)
    assert abs(n_max - 1.0) < 1e-5
    assert h_max > 1.58

    cards = [
        TaskCard(
            card_id="clean_1",
            task_type=TaskType.QUOTE_VERIFICATION,
            claim="Mortality decreased.",
            text="Treatment statistically significantly reduced mortality at day 30 (p = 0.003).",
            quote_span="statistically significantly reduced mortality at day 30",
            metadata={"mock_consensus_label": "supported"},
        ),
        TaskCard(
            card_id="hallucinated_quote_card",
            task_type=TaskType.QUOTE_VERIFICATION,
            claim="Mortality decreased.",
            text="Short trial report with different wording altogether.",
            quote_span="nonexistent span in passage",
            metadata={"mock_consensus_label": "supported"},
        ),
    ]

    # Juror 3 hallucinates quotes on purpose -> clean_1 must ALSO fail quote verification!
    hallucinating_engine = BlindJuryEngine(
        jurors=[
            MockJuryProvider("j1", disagreement_rate=0.0),
            MockJuryProvider("j2", disagreement_rate=0.0),
            MockJuryProvider("j3", disagreement_rate=0.0, hallucinate_quote=True),
        ],
        require_quote=True,
        calibration_sample_rate=0.0,
    )
    silver_h, deck_h, aggs_h, sum_h = hallucinating_engine.run_batch(cards)
    assert len(silver_h) == 0
    assert len(deck_h) == 2
    assert sum_h.unverified_quote_count == 2
    assert all(a.routing_reason == "unverified_quote" for a in aggs_h)

    # Honest unanimous jurors accept clean_1 into silver and reject hallucinated_quote_card
    clean_engine = BlindJuryEngine(
        jurors=[
            MockJuryProvider("j1", disagreement_rate=0.0),
            MockJuryProvider("j2", disagreement_rate=0.0),
            MockJuryProvider("j3", disagreement_rate=0.0),
        ],
        require_quote=True,
        calibration_sample_rate=0.0,
    )
    # Remove text fallback on card 2 by making text shorter than 12 chars so no valid quote exists
    cards[1] = TaskCard(
        card_id="no_quote_possible",
        task_type=TaskType.QUOTE_VERIFICATION,
        claim="Claim",
        text="Too short",
        metadata={"mock_consensus_label": "supported"},
    )
    silver_c, deck_c, _, _ = clean_engine.run_batch(cards)
    assert [s.card_id for s in silver_c] == ["clean_1"]
    assert [d.card_id for d in deck_c] == ["no_quote_possible"]


def test_openai_compatible_and_vllm_batch_over_ephemeral_http() -> None:
    class MockOpenAIHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            model_name = req["model"]
            reply = json.dumps(
                {
                    "label": "supported",
                    "confidence": 0.93,
                    "quote": "primary endpoint met with p = 0.001",
                    "rationale": f"Verified by {model_name}",
                }
            )
            resp = {"choices": [{"message": {"content": f"```json\n{reply}\n```"}}]}
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), MockOpenAIHandler)
    host, port = httpd.server_address[:2]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://{host}:{port}/v1"
        p1 = OpenAICompatibleProvider(model_id="qwen-test", base_url=base_url, api_key="test")
        p2 = VLLMBatchProvider(model_id="llama-test", base_url=base_url, max_concurrency=4)

        card = TaskCard(
            card_id="http_card_1",
            task_type=TaskType.QUOTE_VERIFICATION,
            claim="Primary endpoint succeeded.",
            text="Trial report confirmed the primary endpoint met with p = 0.001 in all cohorts.",
        )
        engine = BlindJuryEngine(jurors=[p1, p2], require_quote=True, calibration_sample_rate=0.0)
        silver, deck, _, _ = engine.run_batch([card])
        assert len(silver) == 1
        assert len(deck) == 0
        assert silver[0].label == "supported"

        batch_votes = p2.vote_batch([card, card], require_quote=True)
        assert len(batch_votes) == 2
        assert all(v.quote_verified for v in batch_votes)
    finally:
        httpd.shutdown()
        httpd.server_close()
