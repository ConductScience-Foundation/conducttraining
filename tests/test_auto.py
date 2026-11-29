"""Unit tests for Tier-1 deterministic rule labeling (`conducttraining.auto`)."""

from __future__ import annotations

from conducttraining.auto import (
    ABSTAIN,
    AutoLabelPipeline,
    DeclarativeRuleSpec,
    compile_declarative_rule,
    labeling_function,
)
from conducttraining.schema import TaskCard, TaskType


def test_python_decorator_and_declarative_rules() -> None:
    @labeling_function(name="explicit_deprecation")
    def lf_deprecated(card: TaskCard) -> str | None:
        if card.text and "deprecated in version" in card.text.lower():
            return "negative"
        return ABSTAIN

    rx_pos = compile_declarative_rule(
        DeclarativeRuleSpec(
            name="rx_improved",
            kind="regex",
            pattern=r"measurable\s+throughput\s+gain",
            exclude_pattern=r"did\s+not\s+observe",
            label="positive",
        )
    )
    math_neg = compile_declarative_rule(
        DeclarativeRuleSpec(
            name="math_high_error_rate",
            kind="math",
            field="metadata.error_rate",
            op="gte",
            value=0.50,
            label="negative",
        )
    )

    cards = [
        TaskCard(
            card_id="c1",
            task_type=TaskType.TEXT_CLASSIFICATION,
            text="Benchmarks confirmed a measurable throughput gain under load.",
            metadata={"error_rate": 0.004},
        ),
        TaskCard(
            card_id="c2",
            task_type=TaskType.TEXT_CLASSIFICATION,
            text="Requests timed out frequently.",
            metadata={"error_rate": 0.81},
        ),
        # Conflict: both rx_improved (positive) and math_high_error_rate (negative) fire -> abstain
        TaskCard(
            card_id="c3_conflict",
            task_type=TaskType.TEXT_CLASSIFICATION,
            text="Reported a measurable throughput gain despite high failures.",
            metadata={"error_rate": 0.72},
        ),
        TaskCard(
            card_id="c4_ambig",
            task_type=TaskType.TEXT_CLASSIFICATION,
            text="Modest latency shift on cold start.",
            metadata={"error_rate": 0.09},
        ),
    ]

    pipeline = AutoLabelPipeline([lf_deprecated, rx_pos, math_neg], tie_policy="unanimous")
    silver, remaining, _, summary = pipeline.run_batch(cards)

    assert summary.total_cards == 4
    assert summary.resolved_count == 2
    assert summary.abstained_count == 2
    assert summary.conflict_count == 1
    assert {s.card_id: s.label for s in silver} == {"c1": "positive", "c2": "negative"}
    assert [r.card_id for r in remaining] == ["c3_conflict", "c4_ambig"]

    prio_pipeline = AutoLabelPipeline([rx_pos, math_neg], tie_policy="priority")
    res_prio, had_conflict = prio_pipeline.evaluate_card(cards[2])
    assert had_conflict is True
    assert res_prio.abstained is False
    assert res_prio.label == "positive"
