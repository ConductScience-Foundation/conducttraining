"""Unit tests for `conducttraining.schema` and zero-leakage group splitting."""

from __future__ import annotations

from pathlib import Path
import pytest

from conducttraining.schema import (
    ChoiceOption,
    GoldJudgment,
    TaskCard,
    TaskType,
    load_cards,
    resolve_active_judgments,
    save_jsonl,
    split_cards_zero_leakage,
)


def test_task_card_four_modes_and_validation() -> None:
    c_text = TaskCard(
        task_type=TaskType.TEXT_CLASSIFICATION,
        prompt="Classify sentiment",
        text="Two short clear sentences. Outcomes improved.",
    )
    assert c_text.card_id.startswith("card_")
    assert len(c_text.choices) == 3

    c_quote = TaskCard(
        task_type=TaskType.QUOTE_VERIFICATION,
        prompt="Verify claim",
        claim="Pain decreased",
        text="Pain decreased by 40% at day 14.",
        quote_span="Pain decreased by 40%",
    )
    assert c_quote.valid_label_values() == {"supported", "unsupported", "contradicted"}

    c_dpo = TaskCard(
        task_type=TaskType.PAIRWISE_DPO,
        prompt="Choose better summary",
        option_a="Concise accurate clinical summary.",
        option_b="Verbose speculative summary.",
    )
    assert "prefer_a" in c_dpo.valid_label_values()

    c_vis = TaskCard(
        task_type=TaskType.VISION_CARD,
        prompt="Check maze wall",
        image_url="https://example.com/specimens/maze_01.png",
    )
    assert "pass" in c_vis.valid_label_values()

    with pytest.raises(ValueError):
        TaskCard(task_type=TaskType.PAIRWISE_DPO, prompt="Missing B", option_a="Only A")

    with pytest.raises(ValueError):
        TaskCard(task_type=TaskType.VISION_CARD, prompt="Missing image")

    with pytest.raises(ValueError):
        TaskCard(
            task_type=TaskType.TEXT_CLASSIFICATION,
            text="Duplicate hotkey check",
            choices=[
                ChoiceOption(key="1", value="a", label="A"),
                ChoiceOption(key="1", value="b", label="B"),
            ],
        )


def test_content_sha256_determinism_and_jsonl_roundtrip(tmp_path: Path) -> None:
    c1 = TaskCard(
        card_id="fixed_id",
        group_id="pmid_100",
        task_type=TaskType.TEXT_CLASSIFICATION,
        prompt="Prompt",
        text="Identical stimulus text.",
        jury_summary={"consensus_label": "positive"},
    )
    c2 = TaskCard(
        card_id="different_id",
        group_id="pmid_100",
        task_type=TaskType.TEXT_CLASSIFICATION,
        prompt="Prompt",
        text="Identical stimulus text.",
        jury_summary=None,
    )
    # Content hash depends only on canonical stimulus + choices, not transient jury_summary
    assert c1.content_sha256() == c2.content_sha256()

    out_file = tmp_path / "cards.jsonl"
    save_jsonl([c1, c2], out_file)
    reloaded = load_cards(out_file)
    assert [r.card_id for r in reloaded] == ["fixed_id", "different_id"]


def test_resolve_active_judgments_with_undo_and_reviewer_isolation() -> None:
    events = [
        GoldJudgment(judgment_id="j1", card_id="c1", reviewer_id="alice", action="label", label="positive"),
        GoldJudgment(judgment_id="j2", card_id="c2", reviewer_id="alice", action="label", label="negative"),
        GoldJudgment(judgment_id="j3", card_id="c1", reviewer_id="bob", action="label", label="negative"),
        # Alice presses Z (undo) to pop j2 on c2
        GoldJudgment(judgment_id="j4", card_id="c2", reviewer_id="alice", action="undo"),
    ]
    alice_map = resolve_active_judgments(events, reviewer_id="alice")
    bob_map = resolve_active_judgments(events, reviewer_id="bob")

    assert set(alice_map.keys()) == {"c1"}
    assert alice_map["c1"].label == "positive"
    assert set(bob_map.keys()) == {"c1"}
    assert bob_map["c1"].label == "negative"


def test_zero_leakage_group_splitter() -> None:
    cards: list[TaskCard] = []
    # 20 articles, each with 4 sentences = 80 cards
    for g in range(20):
        for s in range(4):
            cards.append(
                TaskCard(
                    card_id=f"art{g:02d}_s{s}",
                    group_id=f"PMID_{1000 + g}",
                    task_type=TaskType.TEXT_CLASSIFICATION,
                    text=f"Article {g} sentence {s}.",
                )
            )

    splits, receipt = split_cards_zero_leakage(
        cards, train_ratio=0.7, dev_ratio=0.15, test_ratio=0.15, seed=123
    )
    assert receipt.zero_group_leakage is True
    assert receipt.total_cards == 80
    assert receipt.total_groups == 20
    assert sum(receipt.split_counts.values()) == 80

    train_groups = {c.group_id for c in splits["train"]}
    dev_groups = {c.group_id for c in splits["dev"]}
    test_groups = {c.group_id for c in splits["test"]}
    assert train_groups.isdisjoint(dev_groups)
    assert train_groups.isdisjoint(test_groups)
    assert dev_groups.isdisjoint(test_groups)

    # Repeatability with same seed
    splits_2, receipt_2 = split_cards_zero_leakage(
        cards, train_ratio=0.7, dev_ratio=0.15, test_ratio=0.15, seed=123
    )
    assert receipt.dataset_merkle_sha256 == receipt_2.dataset_merkle_sha256
    assert [c.card_id for c in splits["test"]] == [c.card_id for c in splits_2["test"]]
