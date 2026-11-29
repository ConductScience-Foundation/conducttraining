"""Command-line interface for `conducttraining` (`ctrain` and `python -m conducttraining`)."""

from __future__ import annotations

import argparse
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sys
import webbrowser

from conducttraining.auto import AutoLabelPipeline, load_rules_file
from conducttraining.colab import ColabExportConfig, export_colab_notebook
from conducttraining.ingest import ingest_any_data
from conducttraining.jury import BlindJuryEngine, build_jurors_from_specs, save_review_deck
from conducttraining.metrics import run_score_files
from conducttraining.schema import TaskCard, load_cards, save_jsonl, split_cards_zero_leakage
from conducttraining.server import FlashcardDeckStore, create_flashcard_server, sanitize_reviewer_id
from conducttraining.webapp import export_static_webapp


def _version_str() -> str:
    version_file = Path(__file__).resolve().parent.parent / "VERSION"
    if version_file.exists():
        return version_file.read_text(encoding="utf-8").strip()
    return "0.3.0"


def _add_ingest_options(parser: argparse.ArgumentParser) -> None:
    """Attach shared column/prompt/label flags to `ingest` and `start` subcommands."""
    parser.add_argument(
        "--prompt",
        default="",
        help="Question displayed at the top of each flashcard",
    )
    parser.add_argument(
        "--labels",
        default=None,
        help="Comma-separated button labels mapped to keys 1..9 (e.g. 'Option A,Option B,Unsure')",
    )
    parser.add_argument("--text-col", default=None, help="Column/field name for primary text")
    parser.add_argument("--id-col", default=None, help="Column/field name for item ID")
    parser.add_argument(
        "--group-col",
        default=None,
        help="Column/field name for zero-leakage split group ID",
    )
    parser.add_argument("--claim-col", default=None, help="Column/field name for claim verification")
    parser.add_argument("--option-a-col", default=None, help="Column/field name for Response A (DPO)")
    parser.add_argument("--option-b-col", default=None, help="Column/field name for Response B (DPO)")
    parser.add_argument("--image-col", default=None, help="Column/field name for image path or URL")
    parser.add_argument(
        "--highlight",
        action="append",
        dest="highlights",
        default=[],
        help="Keyword or phrase to highlight on cards (repeatable)",
    )


def _load_or_ingest_cards(path: str | Path) -> list[TaskCard]:
    """Load `TaskCard` JSON/JSONL directly, falling back to `ingest_any_data` for CSV/TSV/TXT/images."""
    src = Path(path)
    if src.is_file() and src.suffix.lower() in {".json", ".jsonl"}:
        try:
            return load_cards(src)
        except Exception:  # noqa: BLE001
            pass
    return ingest_any_data(src)


def prepare_start_session(
    source: str | Path,
    *,
    prompt: str = "",
    labels: str | None = None,
    deck_out: str | Path | None = None,
    judgments_path: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8788,
    media_root: str | Path | None = None,
    text_col: str | None = None,
    id_col: str | None = None,
    group_col: str | None = None,
    claim_col: str | None = None,
    option_a_col: str | None = None,
    option_b_col: str | None = None,
    image_col: str | None = None,
    highlights: list[str] | None = None,
) -> tuple[ThreadingHTTPServer, FlashcardDeckStore, Path]:
    """Ingest any raw file or image folder into cards on disk and bind a flashcard HTTP server."""
    src_path = Path(source).resolve()
    cards = ingest_any_data(
        src_path,
        prompt=prompt,
        labels=labels,
        text_col=text_col,
        id_col=id_col,
        group_col=group_col,
        claim_col=claim_col,
        option_a_col=option_a_col,
        option_b_col=option_b_col,
        image_col=image_col,
        highlights=highlights,
    )

    if deck_out is not None:
        resolved_deck = Path(deck_out).resolve()
    elif src_path.is_dir():
        resolved_deck = src_path.parent / f"{src_path.name}_cards.jsonl"
    else:
        resolved_deck = src_path.with_name(f"{src_path.stem}_cards.jsonl")

    save_jsonl(cards, resolved_deck)

    effective_media_root = (
        Path(media_root).resolve()
        if media_root is not None
        else (src_path if src_path.is_dir() else src_path.parent)
    )
    httpd, store = create_flashcard_server(
        deck_path=resolved_deck,
        judgments_path=judgments_path,
        host=host,
        port=port,
        media_root=effective_media_root,
        deck_title=f"ConductTraining ({src_path.name})",
    )
    return httpd, store, resolved_deck


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ctrain",
        description=(
            "ConductTraining (ctrain): insert any CSV, TSV, JSONL, TXT, or image folder -> "
            "auto-label & blind LLM jury -> 3-second flashcard UI -> kappa receipt & Colab trainer."
        ),
    )
    parser.add_argument("--version", action="version", version=f"ctrain {_version_str()}")
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. ctrain start (1-command raw data -> flashcard UI)
    p_start = sub.add_parser(
        "start",
        help="Ingest any CSV, TSV, JSON, JSONL, TXT, or image folder and launch flashcards immediately.",
    )
    p_start.add_argument("source", help="Path to raw .csv, .tsv, .jsonl, .json, .txt, or image folder")
    _add_ingest_options(p_start)
    p_start.add_argument(
        "--deck-out",
        default=None,
        help="Where to write converted TaskCard JSONL (defaults to <source>_cards.jsonl)",
    )
    p_start.add_argument(
        "--judgments",
        default=None,
        help="Append-only judgments JSONL output path (defaults to <deck>_judgments.jsonl)",
    )
    p_start.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_start.add_argument("--port", type=int, default=8788, help="Bind port (default: 8788)")
    p_start.add_argument(
        "--reviewer",
        default="default",
        help="Default reviewer ID printed in launch URL (default: default)",
    )
    p_start.add_argument(
        "--media-root",
        default=None,
        help="Allowed root directory for local images (defaults to source folder)",
    )
    p_start.add_argument(
        "--open-browser",
        action="store_true",
        help="Open default system browser automatically on startup",
    )

    # 2. ctrain ingest (convert any raw data -> TaskCard JSONL)
    p_ingest = sub.add_parser(
        "ingest",
        help="Convert any raw CSV, TSV, JSON, JSONL, TXT, or image folder into TaskCard JSONL.",
    )
    p_ingest.add_argument("source", help="Path to raw .csv, .tsv, .jsonl, .json, .txt, or image folder")
    _add_ingest_options(p_ingest)
    p_ingest.add_argument(
        "-o",
        "--out",
        default="cards.jsonl",
        help="Output TaskCard JSONL path (default: cards.jsonl)",
    )

    # 3. ctrain auto
    p_auto = sub.add_parser(
        "auto",
        help="Tier-1 deterministic regex, keyword, and numeric math labeling pipeline.",
    )
    p_auto.add_argument("input", help="Input data (.jsonl, .json, .csv, .tsv, .txt, or image folder)")
    p_auto.add_argument("--rules", required=True, help="Declarative rules JSON path")
    p_auto.add_argument(
        "--tie-policy",
        choices=["unanimous", "majority", "priority"],
        default="unanimous",
        help="Conflict resolution policy across firing rules (default: unanimous)",
    )
    p_auto.add_argument(
        "--silver-out",
        default="silver_tier1.jsonl",
        help="Output path for resolved SilverRecord JSONL",
    )
    p_auto.add_argument(
        "--remaining-out",
        default="tier2_queue.jsonl",
        help="Output path for abstained/conflicting cards routed to Tier-2 Jury",
    )

    # 4. ctrain jury
    p_jury = sub.add_parser(
        "jury",
        help="Tier-2 blind multi-model LLM Jury with verbatim quote verification and entropy routing.",
    )
    p_jury.add_argument("input", help="Input cards (.jsonl, .json, .csv, .tsv, .txt)")
    p_jury.add_argument(
        "--juror",
        action="append",
        dest="jurors",
        default=[],
        help=(
            "Juror spec (repeatable), e.g. mock:juror-a, openai:gpt-4o-mini, "
            "vllm:Qwen/Qwen2.5-7B-Instruct@http://127.0.0.1:8000/v1, anthropic:claude-3-5-haiku-latest, "
            "gemini:gemini-2.5-flash"
        ),
    )
    p_jury.add_argument(
        "--silver-out",
        default="silver.jsonl",
        help="Output path for unanimous verified SilverRecord JSONL",
    )
    p_jury.add_argument(
        "--deck-out",
        default="review_deck.json",
        help="Output path for active-learning human review deck JSON",
    )
    p_jury.add_argument(
        "--min-confidence",
        type=float,
        default=0.75,
        help="Minimum mean juror confidence for silver auto-acceptance (default: 0.75)",
    )
    p_jury.add_argument(
        "--calibration-rate",
        type=float,
        default=0.05,
        help="Fraction of unanimous cards sampled into human review for calibration (default: 0.05)",
    )
    p_jury.add_argument(
        "--require-quote",
        action="store_true",
        help="Require verbatim substring quote verification on all cards",
    )
    p_jury.add_argument("--workers", type=int, default=1, help="Concurrent card workers")
    p_jury.add_argument("--seed", type=int, default=42, help="Deterministic calibration seed")

    # 5. ctrain cards
    p_cards = sub.add_parser(
        "cards",
        help="Tier-3 local 3-second flashcard web app (hotkeys 1-9, Space, Z, F; ?reviewer=alice).",
    )
    p_cards.add_argument("deck", help="Path to review_deck.json or cards.jsonl")
    p_cards.add_argument(
        "--judgments",
        default=None,
        help="Append-only judgments JSONL output path (defaults to <deck>_judgments.jsonl)",
    )
    p_cards.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_cards.add_argument("--port", type=int, default=8788, help="Bind port (default: 8788)")
    p_cards.add_argument(
        "--reviewer",
        default="default",
        help="Default reviewer ID printed in launch URL (default: default)",
    )
    p_cards.add_argument(
        "--media-root",
        default=None,
        help="Allowed root directory for local vision card images (defaults to deck folder)",
    )
    p_cards.add_argument(
        "--open-browser",
        action="store_true",
        help="Open default system browser automatically on startup",
    )

    # 6. ctrain score
    p_score = sub.add_parser(
        "score",
        help="Compute Cohen's kappa, Fleiss' kappa, Wilson 95%% CIs, and BENCHMARK_RECEIPT.json.",
    )
    p_score.add_argument("deck", help="Path to review_deck.json or cards.jsonl")
    p_score.add_argument("judgments", help="Path to judgments.jsonl")
    p_score.add_argument(
        "--out",
        default="BENCHMARK_RECEIPT.json",
        help="Output JSON receipt path (default: BENCHMARK_RECEIPT.json)",
    )
    p_score.add_argument(
        "--markdown",
        default=None,
        help="Optional Markdown report path (e.g. BENCHMARK_REPORT.md)",
    )
    p_score.add_argument(
        "--title",
        default="ConductTraining Benchmark Receipt",
        help="Benchmark title recorded in receipt",
    )

    # 7. ctrain split
    p_split = sub.add_parser(
        "split",
        help="Deterministic document/group-level zero-leakage train/dev/test splitter.",
    )
    p_split.add_argument("input", help="Input cards (.jsonl, .json, .csv, .tsv, .txt)")
    p_split.add_argument("--out-dir", default="splits", help="Output directory (default: splits)")
    p_split.add_argument("--train", type=float, default=0.8, help="Train ratio (default: 0.8)")
    p_split.add_argument("--dev", type=float, default=0.1, help="Dev ratio (default: 0.1)")
    p_split.add_argument("--test", type=float, default=0.1, help="Test ratio (default: 0.1)")
    p_split.add_argument("--seed", type=int, default=42, help="Deterministic hash seed")

    # 8. ctrain export-colab
    p_colab = sub.add_parser(
        "export-colab",
        help="Generate a 1-click disconnect-proof Google Colab A100 training notebook (.ipynb).",
    )
    p_colab.add_argument(
        "--out",
        default="conducttraining_a100.ipynb",
        help="Output .ipynb path (default: conducttraining_a100.ipynb)",
    )
    p_colab.add_argument(
        "--run-name",
        default="conducttraining_run_v1",
        help="Run folder name under Google Drive",
    )
    p_colab.add_argument(
        "--track",
        choices=["both", "encoder", "sft", "dpo"],
        default="both",
        help="Training track(s) enabled in notebook (default: both)",
    )
    p_colab.add_argument(
        "--encoder-model",
        default="microsoft/deberta-v3-base",
        help="Hugging Face cross-encoder checkpoint (default: microsoft/deberta-v3-base)",
    )
    p_colab.add_argument(
        "--llm-model",
        default="unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
        help="Unsloth/HF base LLM checkpoint for QLoRA",
    )

    # 9. ctrain export-webapp
    p_web = sub.add_parser(
        "export-webapp",
        help="Export zero-backend static flashcard web app (index.html) for browser-only use.",
    )
    p_web.add_argument(
        "--out-dir",
        default="web_service",
        help="Output directory for self-contained index.html (default: web_service)",
    )

    return parser


def _serve_httpd(httpd: ThreadingHTTPServer, store: FlashcardDeckStore, reviewer_raw: str, open_browser: bool) -> int:
    reviewer = sanitize_reviewer_id(reviewer_raw)
    bound_host, bound_port = httpd.server_address[:2]
    url = f"http://{bound_host}:{bound_port}/?reviewer={reviewer}"
    alice_url = f"http://{bound_host}:{bound_port}/?reviewer=alice"
    bob_url = f"http://{bound_host}:{bound_port}/?reviewer=bob"
    print(f"ConductTraining Flashcards ({len(store.cards)} cards)")
    print(f"  Active URL:        {url}")
    print(f"  Blind Rater Alice: {alice_url}")
    print(f"  Blind Rater Bob:   {bob_url}")
    print(f"  Judgments JSONL:   {store.judgments_path}")
    print("Press Ctrl+C to stop.")
    if open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "ingest":
        cards = ingest_any_data(
            args.source,
            prompt=args.prompt,
            labels=args.labels,
            text_col=args.text_col,
            id_col=args.id_col,
            group_col=args.group_col,
            claim_col=args.claim_col,
            option_a_col=args.option_a_col,
            option_b_col=args.option_b_col,
            image_col=args.image_col,
            highlights=args.highlights,
        )
        out_path = Path(args.out)
        count = save_jsonl(cards, out_path)
        print(
            json.dumps(
                {
                    "stage": "ingest",
                    "source": str(Path(args.source).resolve()),
                    "out": str(out_path.resolve()),
                    "card_count": count,
                    "task_types": sorted({c.task_type.value for c in cards}),
                    "choices": [c.model_dump() for c in cards[0].choices] if cards else [],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "start":
        httpd, store, deck_file = prepare_start_session(
            args.source,
            prompt=args.prompt,
            labels=args.labels,
            deck_out=args.deck_out,
            judgments_path=args.judgments,
            host=args.host,
            port=args.port,
            media_root=args.media_root,
            text_col=args.text_col,
            id_col=args.id_col,
            group_col=args.group_col,
            claim_col=args.claim_col,
            option_a_col=args.option_a_col,
            option_b_col=args.option_b_col,
            image_col=args.image_col,
            highlights=args.highlights,
        )
        print(f"Ingested {len(store.cards)} cards -> {deck_file}")
        return _serve_httpd(httpd, store, args.reviewer, args.open_browser)

    if args.command == "auto":
        cards = _load_or_ingest_cards(args.input)
        rules = load_rules_file(args.rules)
        pipeline = AutoLabelPipeline(rules=rules, tie_policy=args.tie_policy)
        silver, remaining, _, summary = pipeline.run_batch(cards)
        save_jsonl(silver, args.silver_out)
        save_jsonl(remaining, args.remaining_out)
        print(
            json.dumps(
                {
                    "stage": "tier1_auto",
                    "silver_out": str(Path(args.silver_out).resolve()),
                    "remaining_out": str(Path(args.remaining_out).resolve()),
                    **summary.model_dump(),
                },
                indent=2,
            )
        )
        return 0

    if args.command == "jury":
        cards = _load_or_ingest_cards(args.input)
        juror_specs = args.jurors or ["mock:juror-alpha", "mock:juror-beta", "mock:juror-gamma"]
        jurors = build_jurors_from_specs(juror_specs)
        engine = BlindJuryEngine(
            jurors=jurors,
            min_confidence=args.min_confidence,
            require_quote=True if args.require_quote else None,
            calibration_sample_rate=args.calibration_rate,
            seed=args.seed,
        )
        silver, review_deck, _, summary = engine.run_batch(cards, max_workers=args.workers)
        save_jsonl(silver, args.silver_out)
        save_review_deck(
            review_deck,
            args.deck_out,
            metadata={"juror_models": summary.juror_models, "seed": args.seed},
        )
        print(
            json.dumps(
                {
                    "stage": "tier2_jury",
                    "silver_out": str(Path(args.silver_out).resolve()),
                    "deck_out": str(Path(args.deck_out).resolve()),
                    **summary.model_dump(),
                },
                indent=2,
            )
        )
        return 0

    if args.command == "cards":
        httpd, store = create_flashcard_server(
            deck_path=args.deck,
            judgments_path=args.judgments,
            host=args.host,
            port=args.port,
            media_root=args.media_root,
        )
        return _serve_httpd(httpd, store, args.reviewer, args.open_browser)

    if args.command == "score":
        receipt, md = run_score_files(
            deck_path=args.deck,
            judgments_path=args.judgments,
            receipt_out=args.out,
            markdown_out=args.markdown,
            study_title=args.title,
        )
        print(md)
        print(f"Saved JSON receipt: {Path(args.out).resolve()} (sha256={receipt.receipt_sha256})")
        return 0

    if args.command == "split":
        cards = _load_or_ingest_cards(args.input)
        splits, receipt = split_cards_zero_leakage(
            cards,
            train_ratio=args.train,
            dev_ratio=args.dev,
            test_ratio=args.test,
            seed=args.seed,
        )
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, items in splits.items():
            save_jsonl(items, out_dir / f"{name}.jsonl")
        receipt_path = out_dir / "DATASET_RECEIPT.json"
        receipt_path.write_text(
            json.dumps(receipt.model_dump(mode="json"), indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            json.dumps(
                {
                    "out_dir": str(out_dir.resolve()),
                    "zero_group_leakage": receipt.zero_group_leakage,
                    "split_counts": receipt.split_counts,
                    "dataset_merkle_sha256": receipt.dataset_merkle_sha256,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "export-colab":
        cfg = ColabExportConfig(
            run_name=args.run_name,
            trainer_track=args.track,
            encoder_model=args.encoder_model,
            llm_base_model=args.llm_model,
        )
        dest = export_colab_notebook(args.out, config=cfg)
        print(f"Exported disconnect-proof Colab A100 notebook: {dest.resolve()}")
        return 0

    if args.command == "export-webapp":
        dest = export_static_webapp(args.out_dir)
        print(f"Exported zero-backend ConductTraining static web app: {dest.resolve()}")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
