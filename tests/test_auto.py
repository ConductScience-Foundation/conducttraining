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
    @labeling_function(name="explicit_retraction")
    def lf_retracted(card: TaskCard) -> str | None:
        if card.text and "retracted by the authors" in card.text.lower():
            return "negative"
        return ABSTAIN

    rx_pos = compile_declarative_rule(
        DeclarativeRuleSpec(
            name="rx_improved",
            kind="regex",
            pattern=r"statistically\s+significant\s+improvement",
            exclude_pattern=r"not\s+observe",
            label="positive",
        )
    )
    math_neg = compile_declarative_rule(
        DeclarativeRuleSpec(
            name="math_high_p",
            kind="math",
            field="metadata.p_value",
            op="gte",
            value=0.50,
            label="negative",
        )
    )

    cards = [
        TaskCard(
            card_id="c1",
            task_type=TaskType.TEXT_CLASSIFICATION,
            text="We observed a statistically significant improvement in gait speed.",
            metadata={"p_value": 0.004},
        ),
        TaskCard(
            card_id="c2",
            task_type=TaskType.TEXT_CLASSIFICATION,
            text="No difference between groups.",
            metadata={"p_value": 0.81},
        ),
        # Conflict: both rx_improved (positive) and high_p (negative) fire -> unanimous policy MUST abstain!
        TaskCard(
            card_id="c3_conflict",
            task_type=TaskType.TEXT_CLASSIFICATION,
            text="Claimed a statistically significant improvement despite p=0.72.",
            metadata={"p_value": 0.72},
        ),
        # Unmatched -> abstain
        TaskCard(
            card_id="c4_ambig",
            task_type=TaskType.TEXT_CLASSIFICATION,
            text="Borderline trend toward faster recovery.",
            metadata={"p_value": 0.09},
        ),
    ]

    pipeline = AutoLabelPipeline([lf_retracted, rx_pos, math_neg], tie_policy="unanimous")
    silver, remaining, _, summary = pipeline.run_batch(cards)

    assert summary.total_cards == 4
    assert summary.resolved_count == 2
    assert summary.abstained_count == 2
    assert summary.conflict_count == 1
    assert {s.card_id: s.label for s in silver} == {"c1": "positive", "c2": "negative"}
    assert [r.card_id for r in remaining] == ["c3_conflict", "c4_ambig"]

    # Priority policy resolves conflicts in rule order
    prio_pipeline = AutoLabelPipeline([rx_pos, math_neg], tie_policy="priority")
    res_prio, had_conflict = prio_pipeline.evaluate_card(cards[2])
    assert had_conflict is True
    assert res_prio.abstained is False
    assert res_prio.label == "positive"
