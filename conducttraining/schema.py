"""Core Pydantic v2 schemas, JSONL I/O, SHA-256 content addressing, and zero-leakage splitting."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Literal
import uuid

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TaskType(str, Enum):
    """Supported flashcard and dataset distillation task types."""

    TEXT_CLASSIFICATION = "text_classification"
    QUOTE_VERIFICATION = "quote_verification"
    PAIRWISE_DPO = "pairwise_dpo"
    VISION_CARD = "vision_card"


class ChoiceOption(BaseModel):
    """Single keyboard/touch choice option rendered on a flashcard."""

    model_config = ConfigDict(extra="forbid")

    key: str = Field(..., min_length=1, max_length=2, description="1-9 hotkey character")
    value: str = Field(..., min_length=1, description="Canonical machine label value")
    label: str = Field(..., min_length=1, description="Short human-facing button label")
    description: str | None = Field(default=None, description="Optional secondary hint")


def default_choices_for_task(task_type: TaskType) -> list[ChoiceOption]:
    """Return sensible default 1..N hotkey choices when a card omits explicit choices."""
    if task_type == TaskType.QUOTE_VERIFICATION:
        return [
            ChoiceOption(key="1", value="supported", label="Supported by quote"),
            ChoiceOption(key="2", value="unsupported", label="Not supported"),
            ChoiceOption(key="3", value="contradicted", label="Contradicted"),
        ]
    if task_type == TaskType.PAIRWISE_DPO:
        return [
            ChoiceOption(key="1", value="prefer_a", label="Prefer Response A"),
            ChoiceOption(key="2", value="prefer_b", label="Prefer Response B"),
            ChoiceOption(key="3", value="tie", label="Tie (both acceptable)"),
            ChoiceOption(key="4", value="both_bad", label="Reject both"),
        ]
    if task_type == TaskType.VISION_CARD:
        return [
            ChoiceOption(key="1", value="pass", label="Pass"),
            ChoiceOption(key="2", value="defect", label="Defect / Fail"),
            ChoiceOption(key="3", value="occluded", label="Occluded / Unclear"),
        ]
    return [
        ChoiceOption(key="1", value="positive", label="Positive"),
        ChoiceOption(key="2", value="negative", label="Negative"),
        ChoiceOption(key="3", value="neutral", label="Neutral"),
    ]


def canonical_sha256(payload: Any) -> str:
    """Compute deterministic SHA-256 hex digest over canonical JSON."""
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


class TaskCard(BaseModel):
    """Canonical unit of work across Tier-1 rules, Tier-2 LLM jury, and Tier-3 flashcards."""

    model_config = ConfigDict(extra="allow")

    card_id: str = Field(default="", description="Unique card identifier; auto-derived if empty")
    group_id: str | None = Field(
        default=None,
        description="Article ID, video ID, subject ID, or batch ID for zero-leakage splitting",
    )
    task_type: TaskType = Field(default=TaskType.TEXT_CLASSIFICATION)
    prompt: str = Field(
        default="Classify this item.",
        min_length=1,
        description="Short question shown at the top of the card",
    )
    text: str | None = Field(default=None, description="Primary passage or context text")
    claim: str | None = Field(default=None, description="Target claim or hypothesis to verify")
    quote_span: str | None = Field(
        default=None, description="Candidate verbatim quote span inside text"
    )
    highlights: list[str] = Field(
        default_factory=list,
        description="Keywords or spans highlighted with <mark> in the flashcard UI",
    )
    option_a: str | None = Field(
        default=None, description="Left candidate response for pairwise_dpo"
    )
    option_b: str | None = Field(
        default=None, description="Right candidate response for pairwise_dpo"
    )
    image_path: str | None = Field(
        default=None, description="Local filesystem path to image for vision_card"
    )
    image_url: str | None = Field(
        default=None, description="Full http(s):// or data: URL for vision_card"
    )
    choices: list[ChoiceOption] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    jury_summary: dict[str, Any] | None = Field(
        default=None,
        description="Internal jury telemetry; hidden from blind human annotators in the UI",
    )

    @model_validator(mode="after")
    def _validate_and_populate_defaults(self) -> "TaskCard":
        if not self.choices:
            self.choices = default_choices_for_task(self.task_type)

        keys = [c.key for c in self.choices]
        if len(keys) != len(set(keys)):
            raise ValueError(f"Duplicate hotkey keys in choices: {keys}")
        values = [c.value for c in self.choices]
        if len(values) != len(set(values)):
            raise ValueError(f"Duplicate choice values in choices: {values}")

        if self.task_type == TaskType.TEXT_CLASSIFICATION and not self.text:
            raise ValueError("text_classification cards require non-empty `text`.")
        if self.task_type == TaskType.QUOTE_VERIFICATION and not self.text:
            raise ValueError("quote_verification cards require non-empty `text`.")
        if self.task_type == TaskType.PAIRWISE_DPO:
            if not self.option_a or not self.option_b:
                raise ValueError("pairwise_dpo cards require both `option_a` and `option_b`.")
        if self.task_type == TaskType.VISION_CARD:
            if not self.image_path and not self.image_url:
                raise ValueError("vision_card requires `image_path` or `image_url`.")

        if not self.card_id:
            self.card_id = f"card_{self.content_sha256()[:16]}"
        return self

    def content_payload(self) -> dict[str, Any]:
        """Canonical task payload excluding transient jury metadata."""
        return {
            "task_type": self.task_type.value,
            "group_id": self.group_id,
            "prompt": self.prompt,
            "text": self.text,
            "claim": self.claim,
            "quote_span": self.quote_span,
            "option_a": self.option_a,
            "option_b": self.option_b,
            "image_path": self.image_path,
            "image_url": self.image_url,
            "choices": [c.model_dump() for c in self.choices],
        }

    def content_sha256(self) -> str:
        """Return deterministic SHA-256 content hash of the card's stimulus and choices."""
        return canonical_sha256(self.content_payload())

    def valid_label_values(self) -> set[str]:
        """Return allowed label values defined on this card."""
        return {c.value for c in self.choices}


class AutoLabelResult(BaseModel):
    """Result from Tier-1 deterministic labeling rules (`conducttraining.auto`)."""

    model_config = ConfigDict(extra="forbid")

    card_id: str
    abstained: bool
    label: str | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    winning_rule: str | None = None
    fired_rules: dict[str, str] = Field(default_factory=dict)
    rationale: str | None = None


class JuryVote(BaseModel):
    """Single blind vote from one LLM juror (`conducttraining.jury`)."""

    model_config = ConfigDict(extra="forbid")

    card_id: str
    model_id: str
    provider: str
    label: str
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    quote: str | None = None
    quote_verified: bool = True
    rationale: str | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)
    raw_response_sha256: str = ""


class JuryAggregation(BaseModel):
    """Aggregated multi-model blind LLM Jury outcome for one `TaskCard`."""

    model_config = ConfigDict(extra="forbid")

    card_id: str
    card_sha256: str
    votes: list[JuryVote]
    vote_counts: dict[str, int]
    consensus_label: str | None
    unanimous: bool
    agreement_ratio: float = Field(ge=0.0, le=1.0)
    mean_confidence: float = Field(ge=0.0, le=1.0)
    shannon_entropy: float = Field(ge=0.0)
    normalized_entropy: float = Field(ge=0.0, le=1.0)
    all_quotes_verified: bool
    route: Literal["silver", "review_deck"]
    routing_reason: str


class SilverRecord(BaseModel):
    """High-confidence unanimous record written to `silver.jsonl`."""

    model_config = ConfigDict(extra="forbid")

    card_id: str
    group_id: str | None = None
    card_sha256: str
    label: str
    source: Literal["tier1_auto", "tier2_jury"]
    confidence: float = Field(ge=0.0, le=1.0)
    verified_quotes: list[str] = Field(default_factory=list)
    juror_models: list[str] = Field(default_factory=list)
    card: TaskCard


class GoldJudgment(BaseModel):
    """Immutable append-only human flashcard event written by `conducttraining.server`."""

    model_config = ConfigDict(extra="forbid")

    judgment_id: str = Field(default_factory=lambda: f"jdg_{uuid.uuid4().hex[:16]}")
    card_id: str
    reviewer_id: str = Field(default="default", min_length=1)
    action: Literal["label", "skip", "flag", "undo"] = "label"
    label: str | None = None
    choice_key: str | None = None
    flag_reason: str | None = None
    target_judgment_id: str | None = Field(
        default=None, description="Populated when action == 'undo'"
    )
    response_ms: int = Field(default=0, ge=0)
    card_sha256: str = ""
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    @model_validator(mode="after")
    def _check_action_fields(self) -> "GoldJudgment":
        if self.action == "label" and not self.label:
            raise ValueError("GoldJudgment with action='label' requires `label`.")
        return self


def resolve_active_judgments(
    events: Iterable[GoldJudgment],
    reviewer_id: str | None = None,
) -> dict[str, GoldJudgment]:
    """Replay append-only JSONL judgment events into active per-card judgments.

    For each reviewer:
    - `label`, `skip`, and `flag` push onto that reviewer's history and set the active state
      for `card_id`.
    - `undo` pops the reviewer's most recent active event (or `target_judgment_id` if given),
      restoring any prior event on that card or leaving the card unanswered.

    If `reviewer_id` is given, returns `{card_id: GoldJudgment}` for that reviewer.
    If `reviewer_id` is None, returns `{"{reviewer_id}::{card_id}": GoldJudgment}`.
    """
    stacks_by_reviewer: dict[str, list[GoldJudgment]] = {}
    for ev in events:
        if reviewer_id is not None and ev.reviewer_id != reviewer_id:
            continue
        stack = stacks_by_reviewer.setdefault(ev.reviewer_id, [])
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

    resolved: dict[str, GoldJudgment] = {}
    if reviewer_id is not None:
        for item in stacks_by_reviewer.get(reviewer_id, []):
            resolved[item.card_id] = item
        return resolved

    for rev, stack in stacks_by_reviewer.items():
        for item in stack:
            resolved[f"{rev}::{item.card_id}"] = item
    return resolved


class DatasetReceipt(BaseModel):
    """Cryptographic provenance and zero-leakage split receipt."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "0.1.0"
    created_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    seed: int
    total_cards: int
    total_groups: int
    zero_group_leakage: bool
    split_counts: dict[str, int]
    split_group_counts: dict[str, int]
    split_sha256: dict[str, str]
    label_counts_by_split: dict[str, dict[str, int]]
    dataset_merkle_sha256: str


def split_cards_zero_leakage(
    cards: list[TaskCard],
    labels_by_card_id: dict[str, str] | None = None,
    train_ratio: float = 0.8,
    dev_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[dict[str, list[TaskCard]], DatasetReceipt]:
    """Deterministically partition `cards` into `train`, `dev`, and `test` with zero group leakage.

    Cards sharing the same `group_id` (e.g., sentences from one PubMed abstract, frames from
    one behavioral video, or claims from one clinical trial) are locked into the same split.
    """
    total_ratio = train_ratio + dev_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.6f}")
    if any(r < 0.0 for r in (train_ratio, dev_ratio, test_ratio)):
        raise ValueError("Split ratios must be non-negative.")

    groups: dict[str, list[TaskCard]] = {}
    for card in cards:
        gid = card.group_id if card.group_id else f"__singleton__::{card.card_id}"
        groups.setdefault(gid, []).append(card)

    # Sort groups deterministically using SHA-256(seed || group_id)
    def _group_order_key(gid: str) -> str:
        return hashlib.sha256(f"{seed}::{gid}".encode("utf-8")).hexdigest()

    ordered_gids = sorted(groups.keys(), key=_group_order_key)
    total_cards = len(cards)
    targets = {
        "train": train_ratio * total_cards,
        "dev": dev_ratio * total_cards,
        "test": test_ratio * total_cards,
    }
    active_splits = [s for s, r in (("train", train_ratio), ("dev", dev_ratio), ("test", test_ratio)) if r > 0]

    splits: dict[str, list[TaskCard]] = {"train": [], "dev": [], "test": []}
    split_groups: dict[str, set[str]] = {"train": set(), "dev": set(), "test": set()}

    # If we have >= 3 groups and all three splits have positive targets, seed one group into
    # dev and test first when total groups allow, then fill proportionally by largest deficit.
    for gid in ordered_gids:
        bucket_cards = groups[gid]
        # Pick split with highest remaining fractional deficit: (target - current_len) / max(target, 1)
        best_split = max(
            active_splits,
            key=lambda s: (
                1.0 if (len(splits[s]) == 0 and targets[s] >= 0.5 and len(ordered_gids) >= len(active_splits)) else 0.0,
                (targets[s] - len(splits[s])) / max(targets[s], 1e-9),
            ),
        )
        splits[best_split].extend(bucket_cards)
        split_groups[best_split].add(gid)

    # Prove zero group leakage mathematically
    overlap_td = split_groups["train"] & split_groups["dev"]
    overlap_tt = split_groups["train"] & split_groups["test"]
    overlap_dt = split_groups["dev"] & split_groups["test"]
    zero_leakage = not (overlap_td or overlap_tt or overlap_dt)
    if not zero_leakage:
        raise RuntimeError("Zero-leakage invariant violated.")

    labels_map = labels_by_card_id or {}
    split_hashes: dict[str, str] = {}
    label_counts: dict[str, dict[str, int]] = {}
    for split_name in ("train", "dev", "test"):
        split_items = sorted(splits[split_name], key=lambda c: c.card_id)
        splits[split_name] = split_items
        split_hashes[split_name] = canonical_sha256(
            [{"card_id": c.card_id, "sha256": c.content_sha256()} for c in split_items]
        )
        counts: dict[str, int] = {}
        for c in split_items:
            lbl = labels_map.get(c.card_id) or str(c.metadata.get("label", "unlabeled"))
            counts[lbl] = counts.get(lbl, 0) + 1
        label_counts[split_name] = dict(sorted(counts.items()))

    merkle = canonical_sha256(split_hashes)
    receipt = DatasetReceipt(
        seed=seed,
        total_cards=total_cards,
        total_groups=len(groups),
        zero_group_leakage=zero_leakage,
        split_counts={k: len(v) for k, v in splits.items()},
        split_group_counts={k: len(v) for k, v in split_groups.items()},
        split_sha256=split_hashes,
        label_counts_by_split=label_counts,
        dataset_merkle_sha256=merkle,
    )
    return splits, receipt


def load_cards(path: str | Path) -> list[TaskCard]:
    """Load `TaskCard` records from either a `.jsonl` file or a `.json` list/deck object."""
    file_path = Path(path)
    raw_text = file_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []
    if file_path.suffix.lower() == ".json" or raw_text.startswith("{") or raw_text.startswith("["):
        # Try full JSON parse first; fall back to JSONL if multiple root objects exist
        try:
            parsed = json.loads(raw_text)
            if isinstance(parsed, list):
                return [TaskCard.model_validate(item) for item in parsed]
            if isinstance(parsed, dict) and "cards" in parsed:
                return [TaskCard.model_validate(item) for item in parsed["cards"]]
            return [TaskCard.model_validate(parsed)]
        except json.JSONDecodeError:
            pass

    cards: list[TaskCard] = []
    for line_no, line in enumerate(raw_text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL at {file_path}:{line_no}: {exc}") from exc
        cards.append(TaskCard.model_validate(obj))
    return cards


def save_jsonl(records: Iterable[BaseModel | dict[str, Any]], path: str | Path) -> int:
    """Write Pydantic models or dicts to a UTF-8 JSONL file atomically."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    count = 0
    with tmp_path.open("w", encoding="utf-8", newline="\n") as handle:
        for rec in records:
            payload = rec.model_dump(mode="json") if isinstance(rec, BaseModel) else rec
            handle.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    tmp_path.replace(dest)
    return count


def load_judgments_jsonl(path: str | Path) -> list[GoldJudgment]:
    """Load append-only `GoldJudgment` events from a JSONL file if it exists."""
    file_path = Path(path)
    if not file_path.exists():
        return []
    events: list[GoldJudgment] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                events.append(GoldJudgment.model_validate(json.loads(stripped)))
            except Exception as exc:
                raise ValueError(f"Invalid GoldJudgment at {file_path}:{line_no}: {exc}") from exc
    return events
