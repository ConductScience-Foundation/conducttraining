"""Tier-3 zero-build HTTP server for the 3-Second Flashcard Web App (`ctrain cards`)."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import threading
from typing import Any
from urllib.parse import parse_qs, urlparse

from conducttraining.schema import (
    GoldJudgment,
    TaskCard,
    load_cards,
    load_judgments_jsonl,
    resolve_active_judgments,
)

_SAFE_REVIEWER_RE = re.compile(r"^[A-Za-z0-9_.\-@]{1,64}$")
_ALLOWED_IMAGE_MIMES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".svg": "image/svg+xml",
}


def sanitize_reviewer_id(raw: str | None) -> str:
    """Validate and normalize reviewer identifier from query string or request body."""
    candidate = (raw or "default").strip()
    if not candidate:
        return "default"
    if not _SAFE_REVIEWER_RE.match(candidate):
        raise ValueError(
            "Invalid reviewer_id. Use 1 to 64 letters, digits, underscores, dots, or hyphens."
        )
    return candidate


def _median_int(values: list[int]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


class FlashcardDeckStore:
    """Thread-safe state + atomic append-only JSONL persistence for flashcard sessions."""

    def __init__(
        self,
        deck_path: str | Path,
        judgments_path: str | Path | None = None,
        media_root: str | Path | None = None,
        deck_title: str | None = None,
    ) -> None:
        self.deck_path = Path(deck_path).resolve()
        self.cards: list[TaskCard] = load_cards(self.deck_path)
        self.cards_by_id: dict[str, TaskCard] = {c.card_id: c for c in self.cards}

        if judgments_path is not None:
            self.judgments_path = Path(judgments_path).resolve()
        else:
            self.judgments_path = self.deck_path.with_name(f"{self.deck_path.stem}_judgments.jsonl")

        self.media_root = (
            Path(media_root).resolve() if media_root is not None else self.deck_path.parent.resolve()
        )
        self.deck_title = deck_title or self._infer_deck_title()
        self._lock = threading.Lock()
        self._events: list[GoldJudgment] = load_judgments_jsonl(self.judgments_path)
        self._ui_html = (Path(__file__).parent / "ui" / "index.html").read_text(encoding="utf-8")

    def _infer_deck_title(self) -> str:
        try:
            raw = json.loads(self.deck_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and raw.get("deck_title"):
                return str(raw["deck_title"])
        except Exception:
            pass
        return f"ConductTraining Deck ({self.deck_path.name})"

    def _append_event_locked(self, event: GoldJudgment) -> None:
        """Append one `GoldJudgment` JSON line atomically and fsync to disk."""
        self.judgments_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(event.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":")) + "\n"
        with self.judgments_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())
        self._events.append(event)

    def blind_card_payload(self, card: TaskCard) -> dict[str, Any]:
        """Serialize `TaskCard` for the browser with `jury_summary` stripped to preserve blind review."""
        data = card.model_dump(mode="json", exclude={"jury_summary", "image_path"})
        data["card_sha256"] = card.content_sha256()
        if card.image_url:
            data["resolved_image_url"] = card.image_url
        elif card.image_path:
            data["resolved_image_url"] = f"/api/media/{card.card_id}"
        else:
            data["resolved_image_url"] = None
        return data

    def reviewer_snapshot(self, reviewer_id: str) -> dict[str, Any]:
        """Return active judgments and live pace stats for `reviewer_id`."""
        with self._lock:
            active = resolve_active_judgments(self._events, reviewer_id=reviewer_id)
            serialized_active = {cid: j.model_dump(mode="json") for cid, j in active.items()}
            labeled_n = sum(1 for j in active.values() if j.action == "label")
            skipped_n = sum(1 for j in active.values() if j.action == "skip")
            flagged_n = sum(1 for j in active.values() if j.action == "flag")
            completed_n = labeled_n + skipped_n + flagged_n
            remaining_n = max(0, len(self.cards) - len(active))

            # Rolling pace from last 20 positive-duration decisions (< 60s to ignore idle pauses)
            recent_times = [
                j.response_ms
                for j in active.values()
                if j.action == "label" and 0 < j.response_ms <= 60_000
            ][-20:]
            median_ms = _median_int(recent_times)
            eta_seconds = round((median_ms / 1000.0) * remaining_n, 1) if median_ms > 0 else None

            return {
                "reviewer_id": reviewer_id,
                "active_judgments": serialized_active,
                "stats": {
                    "total_cards": len(self.cards),
                    "labeled_count": labeled_n,
                    "skipped_count": skipped_n,
                    "flagged_count": flagged_n,
                    "completed_count": completed_n,
                    "remaining_count": remaining_n,
                    "median_response_ms": round(median_ms, 1),
                    "eta_seconds": eta_seconds,
                },
            }

    def record_judgment(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate and persist a `label`, `skip`, or `flag` flashcard decision."""
        reviewer_id = sanitize_reviewer_id(payload.get("reviewer_id"))
        card_id = str(payload.get("card_id", "")).strip()
        if card_id not in self.cards_by_id:
            raise KeyError(f"Unknown card_id '{card_id}'.")

        card = self.cards_by_id[card_id]
        action = str(payload.get("action", "label")).strip()
        if action not in ("label", "skip", "flag"):
            raise ValueError(f"Unsupported judgment action '{action}'.")

        label_val: str | None = None
        choice_key: str | None = payload.get("choice_key")
        if action == "label":
            raw_label = str(payload.get("label", "")).strip()
            allowed = card.valid_label_values()
            if raw_label not in allowed:
                raise ValueError(
                    f"Invalid label '{raw_label}' for card '{card_id}'. Allowed: {sorted(allowed)}"
                )
            label_val = raw_label

        try:
            response_ms = max(0, int(payload.get("response_ms", 0)))
        except (TypeError, ValueError):
            response_ms = 0

        flag_reason = str(payload.get("flag_reason", "")).strip() or None
        event = GoldJudgment(
            card_id=card_id,
            reviewer_id=reviewer_id,
            action=action,  # type: ignore[arg-type]
            label=label_val,
            choice_key=str(choice_key) if choice_key is not None else None,
            flag_reason=flag_reason,
            response_ms=response_ms,
            card_sha256=card.content_sha256(),
        )
        with self._lock:
            self._append_event_locked(event)

        snap = self.reviewer_snapshot(reviewer_id)
        return {
            "ok": True,
            "judgment": event.model_dump(mode="json"),
            **snap,
        }

    def record_undo(self, reviewer_id_raw: str | None) -> dict[str, Any]:
        """Undo the most recent active judgment for `reviewer_id` via an append-only tombstone."""
        reviewer_id = sanitize_reviewer_id(reviewer_id_raw)
        with self._lock:
            # Replay stack to identify top active judgment for this reviewer
            stack: list[GoldJudgment] = []
            for ev in self._events:
                if ev.reviewer_id != reviewer_id:
                    continue
                if ev.action == "undo":
                    if ev.target_judgment_id:
                        for idx in range(len(stack) - 1, -1, -1):
                            if stack[idx].judgment_id == ev.target_judgment_id:
                                stack.pop(idx)
                                break
                    elif stack:
                        stack.pop()
                else:
                    stack.append(ev)

            if not stack:
                undone: GoldJudgment | None = None
            else:
                last_ev = stack[-1]
                undo_ev = GoldJudgment(
                    card_id=last_ev.card_id,
                    reviewer_id=reviewer_id,
                    action="undo",
                    target_judgment_id=last_ev.judgment_id,
                    card_sha256=last_ev.card_sha256,
                )
                self._append_event_locked(undo_ev)
                undone = last_ev

        snap = self.reviewer_snapshot(reviewer_id)
        return {
            "ok": True,
            "undone_card_id": undone.card_id if undone else None,
            "undone_judgment_id": undone.judgment_id if undone else None,
            **snap,
        }

    def resolve_media_file(self, card_id: str) -> tuple[Path, str]:
        """Resolve and path-jail local image asset for `card_id`."""
        if card_id not in self.cards_by_id:
            raise FileNotFoundError(f"Unknown card_id '{card_id}'.")
        card = self.cards_by_id[card_id]
        if not card.image_path:
            raise FileNotFoundError(f"Card '{card_id}' has no local image_path.")

        raw_img = Path(card.image_path)
        candidate = (raw_img if raw_img.is_absolute() else (self.media_root / raw_img)).resolve()
        if not candidate.is_relative_to(self.media_root):
            raise PermissionError("Image path escapes allowed media_root directory.")
        if not candidate.is_file():
            raise FileNotFoundError(f"Image file not found: {candidate.name}")

        suffix = candidate.suffix.lower()
        mime = _ALLOWED_IMAGE_MIMES.get(suffix) or mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
        return candidate, mime


def _make_handler(store: FlashcardDeckStore) -> type[BaseHTTPRequestHandler]:
    class FlashcardRequestHandler(BaseHTTPRequestHandler):
        server_version = "ConductTraining/0.1.0"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Silence per-card HTTP stdout spam so CLI stays crisp
            return

        def _send_json(self, status: int, data: dict[str, Any]) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 2_097_152:
                raise ValueError("Request body must be between 1 byte and 2 MiB.")
            raw = self.rfile.read(length)
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON body must be an object.")
            return parsed

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            route = parsed.path
            qs = parse_qs(parsed.query)

            if route in ("/", "/index.html"):
                raw = store._ui_html.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if route == "/api/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "version": "0.1.0",
                        "deck_title": store.deck_title,
                        "card_count": len(store.cards),
                    },
                )
                return

            if route == "/api/deck":
                try:
                    reviewer_id = sanitize_reviewer_id(qs.get("reviewer", ["default"])[0])
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                    return

                snap = store.reviewer_snapshot(reviewer_id)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "deck_title": store.deck_title,
                        "judgments_file": store.judgments_path.name,
                        "cards": [store.blind_card_payload(c) for c in store.cards],
                        **snap,
                    },
                )
                return

            if route.startswith("/api/media/"):
                card_id = route.split("/api/media/", 1)[1]
                try:
                    img_path, mime = store.resolve_media_file(card_id)
                except PermissionError as exc:
                    self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": str(exc)})
                    return
                except FileNotFoundError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": str(exc)})
                    return

                img_bytes = img_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", mime)
                self.send_header("Cache-Control", "private, max-age=300")
                self.send_header("Content-Length", str(len(img_bytes)))
                self.end_headers()
                self.wfile.write(img_bytes)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Not found: {route}"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            route = parsed.path

            try:
                body = self._read_json_body()
            except Exception as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"ok": False, "error": f"Invalid JSON request: {exc}"},
                )
                return

            if route == "/api/judgment":
                try:
                    res = store.record_judgment(body)
                    self._send_json(HTTPStatus.OK, res)
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": str(exc)})
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                return

            if route == "/api/undo":
                try:
                    res = store.record_undo(body.get("reviewer_id"))
                    self._send_json(HTTPStatus.OK, res)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Not found: {route}"})

    return FlashcardRequestHandler


def create_flashcard_server(
    deck_path: str | Path,
    judgments_path: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8788,
    media_root: str | Path | None = None,
    deck_title: str | None = None,
) -> tuple[ThreadingHTTPServer, FlashcardDeckStore]:
    """Create a bound `ThreadingHTTPServer` (supports `port=0` ephemeral OS port for tests)."""
    store = FlashcardDeckStore(
        deck_path=deck_path,
        judgments_path=judgments_path,
        media_root=media_root,
        deck_title=deck_title,
    )
    handler_cls = _make_handler(store)
    httpd = ThreadingHTTPServer((host, port), handler_cls)
    return httpd, store
