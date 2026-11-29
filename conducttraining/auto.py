"""Tier-1 deterministic programmatic rule labeler (Snorkel-style labeling functions)."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field

from conducttraining.schema import AutoLabelResult, SilverRecord, TaskCard

ABSTAIN: None = None


def _extract_field_value(card: TaskCard, field_name: str) -> Any:
    """Resolve `text`, `claim`, `quote_span`, `option_a`, `option_b`, or `metadata.<key>`."""
    if field_name.startswith("metadata."):
        subkey = field_name.split(".", 1)[1]
        cur: Any = card.metadata
        for part in subkey.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                return None
        return cur
    return getattr(card, field_name, None)


class LabelingFunction:
    """Callable deterministic rule returning a label string or `ABSTAIN` (`None`)."""

    def __init__(
        self,
        name: str,
        fn: Callable[[TaskCard], str | None],
        weight: float = 1.0,
        description: str = "",
    ) -> None:
        if not name:
            raise ValueError("LabelingFunction requires a non-empty name.")
        if weight <= 0:
            raise ValueError("LabelingFunction weight must be positive.")
        self.name = name
        self.fn = fn
        self.weight = weight
        self.description = description

    def __call__(self, card: TaskCard) -> str | None:
        return self.fn(card)


def labeling_function(
    name: str | None = None,
    weight: float = 1.0,
    description: str = "",
) -> Callable[[Callable[[TaskCard], str | None]], LabelingFunction]:
    """Decorator turning a Python predicate into a `LabelingFunction`."""

    def _decorator(fn: Callable[[TaskCard], str | None]) -> LabelingFunction:
        lf_name = name or fn.__name__
        return LabelingFunction(
            name=lf_name,
            fn=fn,
            weight=weight,
            description=description or (fn.__doc__ or "").strip(),
        )

    return _decorator


class DeclarativeRuleSpec(BaseModel):
    """JSON-serializable rule specification for `ctrain auto --rules rules.json`."""

    model_config = ConfigDict(extra="forbid")

    name: str
    kind: Literal["regex", "keywords", "math", "verbatim_quote_missing"]
    label: str
    field: str = "text"
    pattern: str | None = None
    exclude_pattern: str | None = None
    keywords: list[str] = Field(default_factory=list)
    match_all: bool = False
    case_sensitive: bool = False
    word_boundary: bool = True
    op: Literal["lt", "lte", "gt", "gte", "eq", "neq", "between"] | None = None
    value: float | None = None
    min_value: float | None = None
    max_value: float | None = None
    weight: float = Field(default=1.0, gt=0.0)


def compile_declarative_rule(spec: DeclarativeRuleSpec) -> LabelingFunction:
    """Compile a `DeclarativeRuleSpec` into an executable `LabelingFunction`."""
    flags = 0 if spec.case_sensitive else re.IGNORECASE

    if spec.kind == "regex":
        if not spec.pattern:
            raise ValueError(f"Regex rule '{spec.name}' requires `pattern`.")
        pos_re = re.compile(spec.pattern, flags)
        neg_re = re.compile(spec.exclude_pattern, flags) if spec.exclude_pattern else None

        def _regex_fn(card: TaskCard) -> str | None:
            raw = _extract_field_value(card, spec.field)
            if raw is None:
                return ABSTAIN
            text_val = str(raw)
            if neg_re and neg_re.search(text_val):
                return ABSTAIN
            return spec.label if pos_re.search(text_val) else ABSTAIN

        return LabelingFunction(name=spec.name, fn=_regex_fn, weight=spec.weight)

    if spec.kind == "keywords":
        if not spec.keywords:
            raise ValueError(f"Keyword rule '{spec.name}' requires non-empty `keywords`.")
        compiled_kws = [
            re.compile(
                rf"\b{re.escape(kw)}\b" if spec.word_boundary else re.escape(kw),
                flags,
            )
            for kw in spec.keywords
        ]

        def _kw_fn(card: TaskCard) -> str | None:
            raw = _extract_field_value(card, spec.field)
            if raw is None:
                return ABSTAIN
            text_val = str(raw)
            hits = [bool(rx.search(text_val)) for rx in compiled_kws]
            matched = all(hits) if spec.match_all else any(hits)
            return spec.label if matched else ABSTAIN

        return LabelingFunction(name=spec.name, fn=_kw_fn, weight=spec.weight)

    if spec.kind == "math":
        if spec.op is None:
            raise ValueError(f"Math rule '{spec.name}' requires `op`.")

        def _math_fn(card: TaskCard) -> str | None:
            raw = _extract_field_value(card, spec.field)
            if raw is None:
                return ABSTAIN
            try:
                num = float(raw)
            except (TypeError, ValueError):
                if spec.pattern:
                    m = re.search(spec.pattern, str(raw))
                    if not m:
                        return ABSTAIN
                    num = float(m.group(1) if m.groups() else m.group(0))
                else:
                    return ABSTAIN

            if spec.op == "lt" and spec.value is not None and num < spec.value:
                return spec.label
            if spec.op == "lte" and spec.value is not None and num <= spec.value:
                return spec.label
            if spec.op == "gt" and spec.value is not None and num > spec.value:
                return spec.label
            if spec.op == "gte" and spec.value is not None and num >= spec.value:
                return spec.label
            if spec.op == "eq" and spec.value is not None and num == spec.value:
                return spec.label
            if spec.op == "neq" and spec.value is not None and num != spec.value:
                return spec.label
            if (
                spec.op == "between"
                and spec.min_value is not None
                and spec.max_value is not None
                and spec.min_value <= num <= spec.max_value
            ):
                return spec.label
            return ABSTAIN

        return LabelingFunction(name=spec.name, fn=_math_fn, weight=spec.weight)

    if spec.kind == "verbatim_quote_missing":

        def _missing_quote_fn(card: TaskCard) -> str | None:
            if not card.quote_span or not card.text:
                return ABSTAIN
            norm_quote = " ".join(card.quote_span.split())
            norm_text = " ".join(card.text.split())
            if norm_quote not in norm_text:
                return spec.label
            return ABSTAIN

        return LabelingFunction(name=spec.name, fn=_missing_quote_fn, weight=spec.weight)

    raise ValueError(f"Unsupported rule kind: {spec.kind}")


def load_rules_file(path: str | Path) -> list[LabelingFunction]:
    """Load declarative `LabelingFunction` list from a JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = raw["rules"] if isinstance(raw, dict) and "rules" in raw else raw
    if not isinstance(items, list):
        raise ValueError("Rules JSON must be a list of rule objects or {'rules': [...]}.")
    return [compile_declarative_rule(DeclarativeRuleSpec.model_validate(obj)) for obj in items]


class AutoLabelSummary(BaseModel):
    """Aggregate statistics returned by `AutoLabelPipeline.run_batch`."""

    model_config = ConfigDict(extra="forbid")

    total_cards: int
    resolved_count: int
    abstained_count: int
    conflict_count: int
    rule_hit_counts: dict[str, int]
    label_counts: dict[str, int]


class AutoLabelPipeline:
    """Tier-1 Snorkel-style deterministic labeling pipeline."""

    def __init__(
        self,
        rules: list[LabelingFunction],
        tie_policy: Literal["unanimous", "majority", "priority"] = "unanimous",
        min_votes: int = 1,
        min_margin: float = 0.5,
        enforce_valid_choices: bool = True,
    ) -> None:
        self.rules = list(rules)
        self.tie_policy = tie_policy
        self.min_votes = max(1, min_votes)
        self.min_margin = min_margin
        self.enforce_valid_choices = enforce_valid_choices

    def evaluate_card(self, card: TaskCard) -> tuple[AutoLabelResult, bool]:
        """Evaluate all rules on `card`. Returns `(AutoLabelResult, had_conflict)`."""
        fired: dict[str, str] = {}
        weights_by_label: dict[str, float] = {}
        allowed = card.valid_label_values()

        for rule in self.rules:
            pred = rule(card)
            if pred is ABSTAIN:
                continue
            if self.enforce_valid_choices and pred not in allowed:
                raise ValueError(
                    f"Rule '{rule.name}' emitted label '{pred}' not in card choices {sorted(allowed)}"
                )
            fired[rule.name] = pred
            weights_by_label[pred] = weights_by_label.get(pred, 0.0) + rule.weight

        if len(fired) < self.min_votes:
            return (
                AutoLabelResult(
                    card_id=card.card_id,
                    abstained=True,
                    fired_rules=fired,
                    rationale="Fewer than min_votes deterministic rules matched.",
                ),
                False,
            )

        distinct_labels = list(weights_by_label.keys())
        had_conflict = len(distinct_labels) > 1

        if self.tie_policy == "unanimous":
            if had_conflict:
                return (
                    AutoLabelResult(
                        card_id=card.card_id,
                        abstained=True,
                        fired_rules=fired,
                        rationale=f"Conflicting Tier-1 rules fired: {fired}",
                    ),
                    True,
                )
            winning_label = distinct_labels[0]
            first_rule = next(iter(fired.keys()))
            return (
                AutoLabelResult(
                    card_id=card.card_id,
                    abstained=False,
                    label=winning_label,
                    confidence=1.0,
                    winning_rule=first_rule,
                    fired_rules=fired,
                    rationale=f"Unanimous Tier-1 match ({len(fired)} rule(s)).",
                ),
                False,
            )

        if self.tie_policy == "priority":
            first_rule, winning_label = next(iter(fired.items()))
            total_w = sum(weights_by_label.values())
            conf = weights_by_label[winning_label] / total_w if total_w > 0 else 1.0
            return (
                AutoLabelResult(
                    card_id=card.card_id,
                    abstained=False,
                    label=winning_label,
                    confidence=round(conf, 4),
                    winning_rule=first_rule,
                    fired_rules=fired,
                    rationale=f"Priority rule '{first_rule}' matched.",
                ),
                had_conflict,
            )

        # majority policy
        ranked = sorted(weights_by_label.items(), key=lambda kv: kv[1], reverse=True)
        top_label, top_weight = ranked[0]
        runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
        total_w = sum(weights_by_label.values())
        share = top_weight / total_w if total_w > 0 else 0.0
        margin = (top_weight - runner_up) / total_w if total_w > 0 else 0.0

        if margin < self.min_margin and had_conflict:
            return (
                AutoLabelResult(
                    card_id=card.card_id,
                    abstained=True,
                    fired_rules=fired,
                    rationale=f"Weighted margin {margin:.2f} below min_margin {self.min_margin:.2f}.",
                ),
                True,
            )

        winning_rule = next(r for r, lbl in fired.items() if lbl == top_label)
        return (
            AutoLabelResult(
                card_id=card.card_id,
                abstained=False,
                label=top_label,
                confidence=round(share, 4),
                winning_rule=winning_rule,
                fired_rules=fired,
                rationale=f"Weighted majority '{top_label}' ({share:.2%}).",
            ),
            had_conflict,
        )

    def run_batch(
        self, cards: list[TaskCard]
    ) -> tuple[list[SilverRecord], list[TaskCard], list[AutoLabelResult], AutoLabelSummary]:
        """Run Tier-1 deterministic pipeline across `cards`.

        Returns `(silver_records, unresolved_cards, all_results, summary)`.
        """
        silver: list[SilverRecord] = []
        remaining: list[TaskCard] = []
        results: list[AutoLabelResult] = []
        rule_hits: dict[str, int] = {r.name: 0 for r in self.rules}
        label_counts: dict[str, int] = {}
        conflicts = 0

        for card in cards:
            res, had_conflict = self.evaluate_card(card)
            results.append(res)
            if had_conflict:
                conflicts += 1
            for rname in res.fired_rules:
                rule_hits[rname] = rule_hits.get(rname, 0) + 1

            if not res.abstained and res.label is not None:
                label_counts[res.label] = label_counts.get(res.label, 0) + 1
                quotes = [card.quote_span] if card.quote_span else []
                silver.append(
                    SilverRecord(
                        card_id=card.card_id,
                        group_id=card.group_id,
                        card_sha256=card.content_sha256(),
                        label=res.label,
                        source="tier1_auto",
                        confidence=res.confidence,
                        verified_quotes=quotes,
                        juror_models=[f"rule:{r}" for r in res.fired_rules],
                        card=card,
                    )
                )
            else:
                remaining.append(card)

        summary = AutoLabelSummary(
            total_cards=len(cards),
            resolved_count=len(silver),
            abstained_count=len(remaining),
            conflict_count=conflicts,
            rule_hit_counts=rule_hits,
            label_counts=label_counts,
        )
        return silver, remaining, results, summary
