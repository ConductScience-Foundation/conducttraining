"""Tier-2 multi-model blind LLM Jury engine with verbatim quote verification and entropy routing."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Protocol
import urllib.error
import urllib.request

from pydantic import BaseModel, ConfigDict

from conducttraining.schema import (
    JuryAggregation,
    JuryVote,
    SilverRecord,
    TaskCard,
    TaskType,
    canonical_sha256,
)

_QUOTE_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00a0": " ",
    }
)


def normalize_for_quote_check(text: str) -> str:
    """Canonicalize smart quotes and collapse runs of whitespace without altering words."""
    translated = text.translate(_QUOTE_TRANSLATION)
    return re.sub(r"\s+", " ", translated).strip()


def verify_verbatim_quote(
    quote: str | None,
    source_texts: list[str],
    min_chars: int = 8,
    case_sensitive: bool = False,
) -> bool:
    """Verify that `quote` appears verbatim inside at least one string in `source_texts`.

    Rejects empty quotes, ultra-short fragments (`< min_chars`), and any LLM-paraphrased
    or fabricated span (`...` ellipses splices that do not exist contiguously).
    """
    if not quote:
        return False
    norm_q = normalize_for_quote_check(quote).strip("\"' ")
    if len(norm_q) < min_chars:
        return False
    if "..." in norm_q or "\u2026" in norm_q:
        return False

    needle = norm_q if case_sensitive else norm_q.lower()
    for src in source_texts:
        if not src:
            continue
        haystack = normalize_for_quote_check(src)
        if not case_sensitive:
            haystack = haystack.lower()
        if needle in haystack:
            return True
    return False


def card_source_texts(card: TaskCard) -> list[str]:
    """Collect candidate ground-truth text fields on `card` against which quotes may be checked."""
    fields = [card.text, card.option_a, card.option_b]
    return [f for f in fields if f]


def build_blind_juror_prompt(card: TaskCard, require_quote: bool) -> tuple[str, str]:
    """Construct system + user prompts for an independent blind LLM juror."""
    allowed = [{"value": c.value, "description": c.label} for c in card.choices]
    quote_rule = (
        "You MUST return an exact, contiguous verbatim substring copied character-for-character "
        "from the passage in `quote` (at least 8 characters, no ellipses). "
        if require_quote
        else "Return `quote` as an exact substring from the passage if relevant, or null. "
    )
    system_msg = (
        "You are an independent blind scientific rater. Judge the item strictly from the "
        "provided stimulus without external assumptions. "
        + quote_rule
        + "Respond ONLY with valid JSON matching: "
        '{"label": "<allowed_value>", "confidence": 0.0-1.0, "quote": "<exact_substring_or_null>", '
        '"rationale": "<one concise sentence>"}.'
    )

    parts = [f"Task: {card.prompt}", f"Allowed labels: {json.dumps(allowed, ensure_ascii=False)}"]
    if card.claim:
        parts.append(f"Claim: {card.claim}")
    if card.quote_span:
        parts.append(f"Candidate quote span: {card.quote_span}")
    if card.text:
        parts.append(f"Passage:\n{card.text}")
    if card.task_type == TaskType.PAIRWISE_DPO:
        parts.append(f"Response A:\n{card.option_a}\n\nResponse B:\n{card.option_b}")
    if card.image_url:
        parts.append(f"Image reference URL: {card.image_url}")
    elif card.image_path:
        parts.append(f"Image file: {Path(card.image_path).name}")

    return system_msg, "\n\n".join(parts)


def parse_juror_json(raw_text: str) -> dict[str, Any]:
    """Extract and parse JSON object from an LLM completion string."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_sec: float = 45.0,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", "Accept": "application/json", **headers}
    req = urllib.request.Request(url=url, data=body, headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw_bytes = resp.read()
            return json.loads(raw_bytes.decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {err_body[:400]}") from exc


class JuryProvider(Protocol):
    """Protocol implemented by every blind LLM juror backend."""

    provider_name: str
    model_id: str

    def vote(self, card: TaskCard, require_quote: bool = False) -> JuryVote:
        """Cast a single blind vote on `card`."""


class OpenAICompatibleProvider:
    """Blind juror speaking the OpenAI `/v1/chat/completions` protocol (OpenAI, vLLM, Groq, Together)."""

    provider_name = "openai_compatible"

    def __init__(
        self,
        model_id: str,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        temperature: float = 0.0,
        timeout_sec: float = 45.0,
    ) -> None:
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.temperature = temperature
        self.timeout_sec = timeout_sec

    def vote(self, card: TaskCard, require_quote: bool = False) -> JuryVote:
        sys_msg, user_msg = build_blind_juror_prompt(card, require_quote=require_quote)
        user_content: Any = user_msg
        if card.image_url and (
            card.image_url.startswith("http://")
            or card.image_url.startswith("https://")
            or card.image_url.startswith("data:image/")
        ):
            user_content = [
                {"type": "text", "text": user_msg},
                {"type": "image_url", "image_url": {"url": card.image_url}},
            ]

        payload: dict[str, Any] = {
            "model": self.model_id,
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_content},
            ],
        }
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        t0 = time.perf_counter()
        resp = _http_post_json(
            f"{self.base_url}/chat/completions",
            payload=payload,
            headers=headers,
            timeout_sec=self.timeout_sec,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        content = resp["choices"][0]["message"]["content"]
        return _build_vote_from_completion(
            card=card,
            model_id=self.model_id,
            provider=self.provider_name,
            raw_content=content,
            latency_ms=latency_ms,
            require_quote=require_quote,
        )


class VLLMBatchProvider(OpenAICompatibleProvider):
    """High-throughput OpenAI-compatible vLLM provider supporting concurrent batch requests."""

    provider_name = "vllm"

    def __init__(
        self,
        model_id: str,
        base_url: str = "http://127.0.0.1:8000/v1",
        api_key: str = "EMPTY",
        max_concurrency: int = 16,
        temperature: float = 0.0,
        timeout_sec: float = 60.0,
    ) -> None:
        super().__init__(
            model_id=model_id,
            base_url=base_url,
            api_key=api_key,
            temperature=temperature,
            timeout_sec=timeout_sec,
        )
        self.max_concurrency = max(1, max_concurrency)

    def vote_batch(self, cards: list[TaskCard], require_quote: bool = False) -> list[JuryVote]:
        with ThreadPoolExecutor(max_workers=self.max_concurrency) as pool:
            futures = [pool.submit(self.vote, card, require_quote) for card in cards]
            return [f.result() for f in futures]


class OllamaProvider:
    """Blind juror using an explicit Ollama `/api/chat` endpoint."""

    provider_name = "ollama"

    def __init__(
        self,
        model_id: str,
        base_url: str = "http://127.0.0.1:11434",
        temperature: float = 0.0,
        timeout_sec: float = 60.0,
    ) -> None:
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.timeout_sec = timeout_sec

    def vote(self, card: TaskCard, require_quote: bool = False) -> JuryVote:
        sys_msg, user_msg = build_blind_juror_prompt(card, require_quote=require_quote)
        payload = {
            "model": self.model_id,
            "stream": False,
            "format": "json",
            "options": {"temperature": self.temperature},
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
        }
        t0 = time.perf_counter()
        resp = _http_post_json(
            f"{self.base_url}/api/chat",
            payload=payload,
            headers={},
            timeout_sec=self.timeout_sec,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        content = resp["message"]["content"]
        return _build_vote_from_completion(
            card=card,
            model_id=self.model_id,
            provider=self.provider_name,
            raw_content=content,
            latency_ms=latency_ms,
            require_quote=require_quote,
        )


class AnthropicProvider:
    """Blind juror using the Anthropic Messages REST API (`https://api.anthropic.com/v1/messages`)."""

    provider_name = "anthropic"

    def __init__(
        self,
        model_id: str = "claude-3-5-haiku-latest",
        api_key: str | None = None,
        base_url: str = "https://api.anthropic.com/v1",
        max_tokens: int = 512,
        timeout_sec: float = 45.0,
    ) -> None:
        self.model_id = model_id
        self.api_key = api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self.timeout_sec = timeout_sec

    def vote(self, card: TaskCard, require_quote: bool = False) -> JuryVote:
        sys_msg, user_msg = build_blind_juror_prompt(card, require_quote=require_quote)
        payload = {
            "model": self.model_id,
            "max_tokens": self.max_tokens,
            "temperature": 0.0,
            "system": sys_msg,
            "messages": [{"role": "user", "content": user_msg}],
        }
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        t0 = time.perf_counter()
        resp = _http_post_json(
            f"{self.base_url}/messages",
            payload=payload,
            headers=headers,
            timeout_sec=self.timeout_sec,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        content = resp["content"][0]["text"]
        return _build_vote_from_completion(
            card=card,
            model_id=self.model_id,
            provider=self.provider_name,
            raw_content=content,
            latency_ms=latency_ms,
            require_quote=require_quote,
        )


class GeminiProvider:
    """Blind juror using Google Gemini `generateContent` REST API."""

    provider_name = "gemini"

    def __init__(
        self,
        model_id: str = "gemini-2.5-flash",
        api_key: str | None = None,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_sec: float = 45.0,
    ) -> None:
        self.model_id = model_id
        self.api_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec

    def vote(self, card: TaskCard, require_quote: bool = False) -> JuryVote:
        sys_msg, user_msg = build_blind_juror_prompt(card, require_quote=require_quote)
        payload = {
            "systemInstruction": {"parts": [{"text": sys_msg}]},
            "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
        }
        url = f"{self.base_url}/models/{self.model_id}:generateContent?key={self.api_key}"
        t0 = time.perf_counter()
        resp = _http_post_json(url, payload=payload, headers={}, timeout_sec=self.timeout_sec)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        content = resp["candidates"][0]["content"]["parts"][0]["text"]
        return _build_vote_from_completion(
            card=card,
            model_id=self.model_id,
            provider=self.provider_name,
            raw_content=content,
            latency_ms=latency_ms,
            require_quote=require_quote,
        )


class MockJuryProvider:
    """Deterministic CPU-only mock juror for tests, CI, and offline quickstarts.

    Uses lexical signals + `card.metadata.get("expected_label")` / `card.metadata.get("ambiguous")`
    + deterministic SHA-256 juror noise so multi-model consensus and disagreement behavior is
    100% reproducible without network or GPU calls.
    """

    provider_name = "mock"

    def __init__(
        self,
        model_id: str = "mock-juror-1",
        disagreement_rate: float = 0.15,
        hallucinate_quote: bool = False,
    ) -> None:
        self.model_id = model_id
        self.disagreement_rate = max(0.0, min(1.0, disagreement_rate))
        self.hallucinate_quote = hallucinate_quote

    def vote(self, card: TaskCard, require_quote: bool = False) -> JuryVote:
        choices = [c.value for c in card.choices]
        digest = hashlib.sha256(f"{self.model_id}::{card.card_id}".encode("utf-8")).digest()
        roll = int.from_bytes(digest[:4], "big") / 0xFFFFFFFF

        # Determine anchor label from metadata hint or lexical heuristics
        anchor = card.metadata.get("mock_consensus_label")
        if anchor not in choices:
            blob = " ".join(
                filter(None, [card.text, card.claim, card.option_a, card.option_b])
            ).lower()
            if "statistically significant" in blob or "reduced mortality" in blob or "clear_pass" in blob:
                anchor = choices[0]
            elif "no significant difference" in blob or "contradict" in blob or "defect" in blob:
                anchor = choices[min(1, len(choices) - 1)]
            else:
                anchor = choices[digest[4] % len(choices)]

        is_ambiguous = bool(card.metadata.get("ambiguous", False))
        effective_disagree = 0.55 if is_ambiguous else self.disagreement_rate

        if roll < effective_disagree and len(choices) > 1:
            alt_choices = [c for c in choices if c != anchor]
            chosen = alt_choices[digest[5] % len(alt_choices)]
            confidence = round(0.52 + 0.18 * (digest[6] / 255.0), 3)
        else:
            chosen = anchor
            confidence = round(0.84 + 0.14 * (digest[6] / 255.0), 3)

        quote: str | None = None
        sources = card_source_texts(card)
        if self.hallucinate_quote:
            quote = "fabricated quote span not present anywhere in source text"
        elif card.quote_span and sources and verify_verbatim_quote(card.quote_span, sources):
            quote = card.quote_span
        elif sources:
            first_src = normalize_for_quote_check(sources[0])
            if len(first_src) >= 12:
                quote = first_src[: min(64, len(first_src))]

        quote_ok = verify_verbatim_quote(quote, sources) if require_quote else (
            verify_verbatim_quote(quote, sources) if quote else True
        )
        raw_json = json.dumps(
            {
                "label": chosen,
                "confidence": confidence,
                "quote": quote,
                "rationale": f"Mock blind evaluation by {self.model_id}.",
            }
        )
        return JuryVote(
            card_id=card.card_id,
            model_id=self.model_id,
            provider=self.provider_name,
            label=chosen,
            confidence=confidence,
            quote=quote,
            quote_verified=quote_ok,
            rationale=f"Mock blind evaluation by {self.model_id}.",
            latency_ms=0.2,
            raw_response_sha256=hashlib.sha256(raw_json.encode("utf-8")).hexdigest(),
        )


def _build_vote_from_completion(
    card: TaskCard,
    model_id: str,
    provider: str,
    raw_content: str,
    latency_ms: float,
    require_quote: bool,
) -> JuryVote:
    parsed = parse_juror_json(raw_content)
    raw_label = str(parsed.get("label", "")).strip()
    allowed = card.valid_label_values()
    if raw_label not in allowed:
        # Case-insensitive fallback match against allowed values
        lower_map = {v.lower(): v for v in allowed}
        raw_label = lower_map.get(raw_label.lower(), next(iter(allowed)))

    try:
        conf = float(parsed.get("confidence", 0.75))
    except (TypeError, ValueError):
        conf = 0.75
    conf = max(0.0, min(1.0, conf))

    quote_raw = parsed.get("quote")
    quote = str(quote_raw).strip() if quote_raw else None
    sources = card_source_texts(card)
    if require_quote:
        quote_ok = verify_verbatim_quote(quote, sources)
    else:
        quote_ok = verify_verbatim_quote(quote, sources) if quote else True

    rationale = str(parsed.get("rationale", "")).strip() or None
    return JuryVote(
        card_id=card.card_id,
        model_id=model_id,
        provider=provider,
        label=raw_label,
        confidence=conf,
        quote=quote,
        quote_verified=quote_ok,
        rationale=rationale,
        latency_ms=round(latency_ms, 2),
        raw_response_sha256=hashlib.sha256(raw_content.encode("utf-8")).hexdigest(),
    )


def compute_vote_entropy(vote_counts: dict[str, int], num_classes: int) -> tuple[float, float]:
    """Compute `(shannon_entropy_bits, normalized_entropy_0_to_1)` over juror vote distribution."""
    total = sum(vote_counts.values())
    if total <= 0 or num_classes <= 1:
        return 0.0, 0.0
    entropy = 0.0
    for count in vote_counts.values():
        if count > 0:
            p = count / total
            entropy -= p * math.log2(p)
    max_entropy = math.log2(max(2, num_classes))
    norm_entropy = min(1.0, entropy / max_entropy) if max_entropy > 0 else 0.0
    return round(entropy, 6), round(norm_entropy, 6)


class JuryRunSummary(BaseModel):
    """Aggregate summary of a `BlindJuryEngine.run_batch` pass."""

    model_config = ConfigDict(extra="forbid")

    total_cards: int
    juror_models: list[str]
    silver_count: int
    review_deck_count: int
    unanimous_count: int
    disagreement_count: int
    unverified_quote_count: int
    calibration_audit_count: int


class BlindJuryEngine:
    """Multi-model blind LLM Jury engine with active-learning uncertainty routing."""

    def __init__(
        self,
        jurors: list[JuryProvider],
        min_agreement: float = 1.0,
        min_confidence: float = 0.75,
        max_silver_entropy: float = 0.0,
        require_quote: bool | None = None,
        calibration_sample_rate: float = 0.05,
        seed: int = 42,
    ) -> None:
        if not jurors:
            raise ValueError("BlindJuryEngine requires at least one JuryProvider.")
        self.jurors = list(jurors)
        self.min_agreement = min_agreement
        self.min_confidence = min_confidence
        self.max_silver_entropy = max_silver_entropy
        self.require_quote = require_quote
        self.calibration_sample_rate = max(0.0, min(1.0, calibration_sample_rate))
        self.seed = seed

    def _requires_quote_for(self, card: TaskCard) -> bool:
        if self.require_quote is not None:
            return self.require_quote
        return card.task_type == TaskType.QUOTE_VERIFICATION and bool(card_source_texts(card))

    def _is_calibration_audit_card(self, card_id: str) -> bool:
        if self.calibration_sample_rate <= 0.0:
            return False
        digest = hashlib.sha256(f"cal::{self.seed}::{card_id}".encode("utf-8")).digest()
        u = int.from_bytes(digest[:4], "big") / 0xFFFFFFFF
        return u < self.calibration_sample_rate

    def judge_card(self, card: TaskCard) -> JuryAggregation:
        """Collect blind votes from all jurors on `card` and compute routing decision."""
        req_quote = self._requires_quote_for(card)
        votes = [juror.vote(card, require_quote=req_quote) for juror in self.jurors]

        counts: dict[str, int] = {}
        for v in votes:
            counts[v.label] = counts.get(v.label, 0) + 1

        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        consensus_label, top_count = ranked[0]
        total_votes = len(votes)
        agreement_ratio = top_count / total_votes
        unanimous = len(counts) == 1
        mean_conf = sum(v.confidence for v in votes) / total_votes
        entropy, norm_entropy = compute_vote_entropy(counts, num_classes=len(card.choices))
        all_quotes_ok = all(v.quote_verified for v in votes)

        route: Any = "silver"
        reason = "unanimous_verified_consensus"

        if req_quote and not all_quotes_ok:
            route = "review_deck"
            reason = "unverified_quote"
        elif agreement_ratio < self.min_agreement:
            route = "review_deck"
            reason = "juror_disagreement"
        elif norm_entropy > self.max_silver_entropy:
            route = "review_deck"
            reason = "high_vote_entropy"
        elif mean_conf < self.min_confidence:
            route = "review_deck"
            reason = "low_juror_confidence"
        elif self._is_calibration_audit_card(card.card_id):
            route = "review_deck"
            reason = "calibration_audit_sample"

        return JuryAggregation(
            card_id=card.card_id,
            card_sha256=card.content_sha256(),
            votes=votes,
            vote_counts=counts,
            consensus_label=consensus_label,
            unanimous=unanimous,
            agreement_ratio=round(agreement_ratio, 4),
            mean_confidence=round(mean_conf, 4),
            shannon_entropy=entropy,
            normalized_entropy=norm_entropy,
            all_quotes_verified=all_quotes_ok,
            route=route,
            routing_reason=reason,
        )

    def run_batch(
        self,
        cards: list[TaskCard],
        max_workers: int = 1,
    ) -> tuple[list[SilverRecord], list[TaskCard], list[JuryAggregation], JuryRunSummary]:
        """Run the blind LLM Jury across `cards`.

        Returns `(silver_records, review_deck_cards, aggregations, summary)`.
        `review_deck_cards` are ordered by active-learning priority: unverified quotes and
        highest vote entropy / lowest confidence first.
        """
        if max_workers > 1 and len(cards) > 1:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                aggregations = list(pool.map(self.judge_card, cards))
        else:
            aggregations = [self.judge_card(card) for card in cards]

        silver: list[SilverRecord] = []
        review_pairs: list[tuple[tuple[int, float, float, str], TaskCard]] = []

        unanimous_n = 0
        disagree_n = 0
        unverified_n = 0
        calibration_n = 0

        for card, agg in zip(cards, aggregations):
            if agg.unanimous:
                unanimous_n += 1
            else:
                disagree_n += 1
            if not agg.all_quotes_verified:
                unverified_n += 1
            if agg.routing_reason == "calibration_audit_sample":
                calibration_n += 1

            if agg.route == "silver" and agg.consensus_label is not None:
                verified_quotes = list(
                    dict.fromkeys(
                        v.quote for v in agg.votes if v.quote and v.quote_verified
                    )
                )
                silver.append(
                    SilverRecord(
                        card_id=card.card_id,
                        group_id=card.group_id,
                        card_sha256=agg.card_sha256,
                        label=agg.consensus_label,
                        source="tier2_jury",
                        confidence=agg.mean_confidence,
                        verified_quotes=verified_quotes,
                        juror_models=[v.model_id for v in agg.votes],
                        card=card,
                    )
                )
            else:
                # Attach internal jury telemetry on the deck object for post-hoc `ctrain score`
                # calibration; `conducttraining.server` strips `jury_summary` before serving cards
                # to blind human raters!
                enriched = card.model_copy(
                    update={
                        "jury_summary": {
                            "consensus_label": agg.consensus_label,
                            "vote_counts": agg.vote_counts,
                            "normalized_entropy": agg.normalized_entropy,
                            "mean_confidence": agg.mean_confidence,
                            "all_quotes_verified": agg.all_quotes_verified,
                            "routing_reason": agg.routing_reason,
                            "votes": [
                                {
                                    "model_id": v.model_id,
                                    "label": v.label,
                                    "confidence": v.confidence,
                                    "quote_verified": v.quote_verified,
                                }
                                for v in agg.votes
                            ],
                        }
                    }
                )
                # Active-learning priority key: unverified quotes first, then highest entropy,
                # then lowest confidence
                priority_key = (
                    0 if not agg.all_quotes_verified else 1,
                    -agg.normalized_entropy,
                    agg.mean_confidence,
                    card.card_id,
                )
                review_pairs.append((priority_key, enriched))

        review_pairs.sort(key=lambda item: item[0])
        review_deck = [card for _, card in review_pairs]

        summary = JuryRunSummary(
            total_cards=len(cards),
            juror_models=[j.model_id for j in self.jurors],
            silver_count=len(silver),
            review_deck_count=len(review_deck),
            unanimous_count=unanimous_n,
            disagreement_count=disagree_n,
            unverified_quote_count=unverified_n,
            calibration_audit_count=calibration_n,
        )
        return silver, review_deck, aggregations, summary


def save_review_deck(
    cards: list[TaskCard],
    path: str | Path,
    deck_title: str = "ConductTraining Active Review Deck",
    metadata: dict[str, Any] | None = None,
) -> None:
    """Save `review_deck.json` with deck provenance and SHA-256 digest."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    serialized_cards = [c.model_dump(mode="json") for c in cards]
    deck_obj = {
        "schema_version": "0.1.0",
        "deck_title": deck_title,
        "card_count": len(serialized_cards),
        "deck_sha256": canonical_sha256(
            [{"card_id": c.card_id, "sha256": c.content_sha256()} for c in cards]
        ),
        "metadata": metadata or {},
        "cards": serialized_cards,
    }
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_text(json.dumps(deck_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(dest)


def build_jurors_from_specs(specs: list[str]) -> list[JuryProvider]:
    """Parse CLI juror specs like `mock:juror-a`, `openai:gpt-4o-mini`, `vllm:Qwen/Qwen2.5-7B-Instruct@http://127.0.0.1:8000/v1`."""
    jurors: list[JuryProvider] = []
    for raw in specs:
        if ":" not in raw:
            jurors.append(MockJuryProvider(model_id=raw))
            continue
        provider_tag, rest = raw.split(":", 1)
        provider_tag = provider_tag.strip().lower()
        base_url: str | None = None
        if "@" in rest:
            model_id, base_url = rest.split("@", 1)
        else:
            model_id = rest

        if provider_tag == "mock":
            jurors.append(MockJuryProvider(model_id=model_id))
        elif provider_tag in ("openai", "openai_compatible"):
            kwargs: dict[str, Any] = {"model_id": model_id}
            if base_url:
                kwargs["base_url"] = base_url
            jurors.append(OpenAICompatibleProvider(**kwargs))
        elif provider_tag == "vllm":
            kwargs = {"model_id": model_id}
            if base_url:
                kwargs["base_url"] = base_url
            jurors.append(VLLMBatchProvider(**kwargs))
        elif provider_tag == "ollama":
            kwargs = {"model_id": model_id}
            if base_url:
                kwargs["base_url"] = base_url
            jurors.append(OllamaProvider(**kwargs))
        elif provider_tag == "anthropic":
            jurors.append(AnthropicProvider(model_id=model_id))
        elif provider_tag == "gemini":
            jurors.append(GeminiProvider(model_id=model_id))
        else:
            raise ValueError(
                f"Unknown juror provider '{provider_tag}'. Expected mock, openai, vllm, ollama, anthropic, or gemini."
            )
    return jurors
