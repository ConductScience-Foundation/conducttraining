"""Tests for cross-science recipes (`ctrain recipes`, `ctrain init`) and zero-backend webapp (`ctrain export-webapp`)."""

from __future__ import annotations

import json
from pathlib import Path

from conducttraining.auto import AutoLabelPipeline, load_rules_file
from conducttraining.cli import main as cli_main
from conducttraining.recipes import RECIPES, build_recipe_bundle, init_recipe_workspace, list_recipes
from conducttraining.schema import load_cards, split_cards_zero_leakage
from conducttraining.webapp import export_static_webapp


def test_all_six_scientific_recipes_validate_and_run_tier1(tmp_path: Path) -> None:
    recipes = list_recipes()
    assert len(recipes) == 6
    expected = {
        "animal_behavior",
        "microscopy_pathology",
        "systematic_review",
        "omics_assay_qc",
        "clinical_dpo",
        "lab_safety_ppe",
    }
    assert {r.slug for r in recipes} == expected

    for slug in sorted(RECIPES):
        ws = tmp_path / slug
        info = init_recipe_workspace(slug, ws)
        assert Path(info["cards_path"]).exists()
        assert Path(info["rules_path"]).exists()
        assert Path(info["readme_path"]).exists()

        cards = load_cards(info["cards_path"])
        assert len(cards) >= 1
        rules = load_rules_file(info["rules_path"])
        silver, remaining, _, summary = AutoLabelPipeline(rules=rules).run_batch(cards)
        assert len(silver) + len(remaining) == len(cards)
        assert summary.total_cards == len(cards)

        splits, receipt = split_cards_zero_leakage(cards)
        assert receipt.zero_group_leakage is True
        assert sum(len(v) for v in splits.values()) == len(cards)


def test_cli_recipes_init_and_export_webapp(tmp_path: Path, capsys) -> None:
    rc = cli_main(["recipes"])
    assert rc == 0
    out_recipes = json.loads(capsys.readouterr().out)
    assert len(out_recipes) == 6

    beh_dir = tmp_path / "beh_proj"
    rc_init = cli_main(["init", "animal_behavior", "--out-dir", str(beh_dir)])
    assert rc_init == 0
    capsys.readouterr()
    assert (beh_dir / "raw_cards.jsonl").exists()

    web_dir = tmp_path / "public_web"
    rc_web = cli_main(["export-webapp", "--out-dir", str(web_dir)])
    assert rc_web == 0
    html_file = web_dir / "index.html"
    assert html_file.exists()
    html_txt = html_file.read_text(encoding="utf-8")
    assert "ConductTraining" in html_txt
    assert "https://conductscience.org" in html_txt
    assert "https://github.com/ConductScience-Foundation/conducttraining" in html_txt
    for slug in RECIPES:
        assert slug in html_txt
