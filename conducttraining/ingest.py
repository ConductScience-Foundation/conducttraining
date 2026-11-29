"""Universal zero-schema data ingestion (`ctrain start` and `ctrain ingest`).

Accepts raw data in the formats people actually have on disk without requiring
pre-formatted `TaskCard` JSONL:
  - `.csv` / `.tsv` spreadsheets (auto-sniffs delimiter and text/ID/group/pair columns)
  - `.json` / `.jsonl` arrays or newline-delimited objects with arbitrary keys
  - `.txt` plain text files (one item per non-empty line)
  - Any directory of images (`.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`, `.bmp`, `.svg`)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
from typing import Any

from conducttraining.schema import ChoiceOption, TaskCard, TaskType, load_cards

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".svg"}

_TEXT_CANDIDATES = (
    "text",
    "abstract",
    "content",
    "body",
    "passage",
    "sentence",
    "description",
    "notes",
    "summary",
    "input",
    "question",
)
_ID_CANDIDATES = ("card_id", "id", "item_id", "row_id", "record_id", "uid", "uuid", "doc_id")
_GROUP_CANDIDATES = (
    "group_id",
    "doc_id",
    "document_id",
    "article_id",
    "source_id",
    "thread_id",
    "conversation_id",
    "video_id",
    "session_id",
    "batch_id",
    "folder_id",
)
_CLAIM_CANDIDATES = ("claim", "hypothesis", "statement", "target_claim")
_PAIR_A_CANDIDATES = ("option_a", "response_a", "chosen", "candidate_a", "output_a", "answer_a")
_PAIR_B_CANDIDATES = ("option_b", "response_b", "rejected", "candidate_b", "output_b", "answer_b")


def slugify_label(label: str) -> str:
    """Convert a human button label like 'Supports Claim' into 'supports_claim'."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", label.strip().lower()).strip("_")
    return cleaned or "option"


def parse_labels_spec(labels_spec: str | list[str] | None) -> list[ChoiceOption]:
    """Turn `'Yes, No, Unclear'` or `['Yes', 'No']` into `1..9` `ChoiceOption` objects."""
    if not labels_spec:
        return []
    raw_items = (
        [part.strip() for part in labels_spec.split(",") if part.strip()]
        if isinstance(labels_spec, str)
        else [str(part).strip() for part in labels_spec if str(part).strip()]
    )
    if len(raw_items) > 9:
        raise ValueError("At most 9 hotkey labels (keys 1-9) are supported per card.")

    seen_values: set[str] = set()
    choices: list[ChoiceOption] = []
    for idx, label in enumerate(raw_items, start=1):
        val = slugify_label(label)
        if val in seen_values:
            val = f"{val}_{idx}"
        seen_values.add(val)
        choices.append(ChoiceOption(key=str(idx), value=val, label=label))
    return choices


def _pick_key(row: dict[str, Any], explicit: str | None, candidates: tuple[str, ...]) -> str | None:
    if explicit:
        if explicit in row:
            return explicit
        lower_map = {k.lower(): k for k in row}
        if explicit.lower() in lower_map:
            return lower_map[explicit.lower()]
        raise ValueError(f"Column/field '{explicit}' not found in available keys: {list(row.keys())}")
    lower_map = {k.lower(): k for k in row}
    for cand in candidates:
        if cand in lower_map and row[lower_map[cand]] not in (None, ""):
            return lower_map[cand]
    return None


def _row_to_card(
    row: dict[str, Any],
    idx: int,
    *,
    prompt: str,
    choices: list[ChoiceOption],
    text_col: str | None = None,
    id_col: str | None = None,
    group_col: str | None = None,
    claim_col: str | None = None,
    option_a_col: str | None = None,
    option_b_col: str | None = None,
    image_col: str | None = None,
    highlights: list[str] | None = None,
) -> TaskCard:
    # Fast-path if already shaped like a TaskCard and caller did not override columns/labels
    if (
        "task_type" in row
        and not any((text_col, id_col, group_col, claim_col, option_a_col, option_b_col, image_col))
        and not choices
    ):
        return TaskCard.model_validate(row)

    id_key = _pick_key(row, id_col, _ID_CANDIDATES)
    grp_key = _pick_key(row, group_col, _GROUP_CANDIDATES)
    claim_key = _pick_key(row, claim_col, _CLAIM_CANDIDATES)
    col_a = _pick_key(row, option_a_col, _PAIR_A_CANDIDATES)
    col_b = _pick_key(row, option_b_col, _PAIR_B_CANDIDATES)
    img_key = _pick_key(row, image_col, ("image_path", "image_url", "image", "img", "filepath"))
    txt_key = _pick_key(row, text_col, _TEXT_CANDIDATES)

    card_id = str(row[id_key]).strip() if id_key and row.get(id_key) not in (None, "") else f"item_{idx:05d}"
    group_id = str(row[grp_key]).strip() if grp_key and row.get(grp_key) not in (None, "") else card_id
    used_keys = {k for k in (id_key, grp_key, claim_key, col_a, col_b, img_key, txt_key) if k}
    extra_meta = {k: v for k, v in row.items() if k not in used_keys and v not in (None, "")}

    # 1. Pairwise A/B comparison
    if col_a and col_b and row.get(col_a) and row.get(col_b):
        context_txt = str(row[txt_key]).strip() if txt_key and row.get(txt_key) else None
        return TaskCard(
            card_id=card_id,
            group_id=group_id,
            task_type=TaskType.PAIRWISE_DPO,
            prompt=prompt or "Which option is better?",
            text=context_txt,
            option_a=str(row[col_a]).strip(),
            option_b=str(row[col_b]).strip(),
            highlights=list(highlights or []),
            choices=choices,
            metadata=extra_meta,
        )

    # 2. Image card via column
    if img_key and row.get(img_key):
        img_val = str(row[img_key]).strip()
        is_url = img_val.startswith(("http://", "https://", "data:"))
        caption = str(row[txt_key]).strip() if txt_key and row.get(txt_key) else None
        return TaskCard(
            card_id=card_id,
            group_id=group_id,
            task_type=TaskType.VISION_CARD,
            prompt=prompt or "Classify this image.",
            text=caption,
            image_url=img_val if is_url else None,
            image_path=None if is_url else img_val,
            highlights=list(highlights or []),
            choices=choices,
            metadata=extra_meta,
        )

    # 3. Text / claim card (fallback: join non-empty fields cleanly so ANY CSV/JSON works immediately)
    if txt_key and row.get(txt_key) not in (None, ""):
        body = str(row[txt_key]).strip()
        if "title" in {k.lower() for k in row} and txt_key.lower() != "title":
            t_col = next(k for k in row if k.lower() == "title")
            if row.get(t_col):
                body = f"{str(row[t_col]).strip()}\n\n{body}"
    else:
        parts = [f"{k}: {v}" for k, v in row.items() if k not in {id_key, grp_key} and v not in (None, "")]
        body = "\n".join(parts).strip() or f"Record {card_id}"

    claim_val = str(row[claim_key]).strip() if claim_key and row.get(claim_key) else None
    t_type = TaskType.QUOTE_VERIFICATION if claim_val else TaskType.TEXT_CLASSIFICATION
    return TaskCard(
        card_id=card_id,
        group_id=group_id,
        task_type=t_type,
        prompt=prompt or ("Does the text support the claim?" if claim_val else "Classify this item."),
        text=body,
        claim=claim_val,
        highlights=list(highlights or []),
        choices=choices,
        metadata=extra_meta,
    )


def _derive_image_group(img_path: Path, root_dir: Path) -> str:
    rel = img_path.relative_to(root_dir)
    if len(rel.parts) > 1:
        return rel.parts[0]
    stem = img_path.stem
    m = re.match(r"^([A-Za-z0-9-]+?)(?:_frame|_img|_tile|_slice|-\d+|\d{4,})", stem)
    return m.group(1) if m else stem


def ingest_any_data(
    source: str | Path,
    *,
    prompt: str = "",
    labels: str | list[str] | None = None,
    text_col: str | None = None,
    id_col: str | None = None,
    group_col: str | None = None,
    claim_col: str | None = None,
    option_a_col: str | None = None,
    option_b_col: str | None = None,
    image_col: str | None = None,
    highlights: list[str] | None = None,
) -> list[TaskCard]:
    """Ingest a CSV, TSV, JSON, JSONL, TXT file, or folder of images into `TaskCard`s."""
    src_path = Path(source)
    if not src_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {src_path}")

    choices = parse_labels_spec(labels)

    # 1. Directory of images
    if src_path.is_dir():
        images = sorted(
            p for p in src_path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not images:
            raise ValueError(f"No supported image files found inside directory: {src_path}")
        cards: list[TaskCard] = []
        for idx, img in enumerate(images, start=1):
            rel_str = img.relative_to(src_path).as_posix()
            cards.append(
                TaskCard(
                    card_id=f"img_{idx:05d}_{re.sub(r'[^A-Za-z0-9_.-]+', '_', img.stem)}",
                    group_id=_derive_image_group(img, src_path),
                    task_type=TaskType.VISION_CARD,
                    prompt=prompt or "Classify this image.",
                    text=rel_str,
                    image_path=str(img.resolve()),
                    highlights=list(highlights or []),
                    choices=choices,
                    metadata={"filename": img.name, "relative_path": rel_str},
                )
            )
        return cards

    suffix = src_path.suffix.lower()

    # 2. CSV / TSV spreadsheet
    if suffix in {".csv", ".tsv"}:
        raw_text = src_path.read_text(encoding="utf-8-sig")
        sample = raw_text[:4096]
        if suffix == ".tsv":
            delim = "\t"
        else:
            try:
                delim = csv.Sniffer().sniff(sample, delimiters=",\t;|").delimiter
            except csv.Error:
                delim = ","
        reader = csv.DictReader(raw_text.splitlines(), delimiter=delim)
        rows = [r for r in reader if any(v and str(v).strip() for v in r.values())]
        if not rows:
            raise ValueError(f"No non-empty rows found in {src_path}")
        return [
            _row_to_card(
                r,
                idx,
                prompt=prompt,
                choices=choices,
                text_col=text_col,
                id_col=id_col,
                group_col=group_col,
                claim_col=claim_col,
                option_a_col=option_a_col,
                option_b_col=option_b_col,
                image_col=image_col,
                highlights=highlights,
            )
            for idx, r in enumerate(rows, start=1)
        ]

    # 3. Plain text (.txt — one item per non-empty line)
    if suffix == ".txt":
        lines = [ln.strip() for ln in src_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            raise ValueError(f"No non-empty lines found in {src_path}")
        return [
            TaskCard(
                card_id=f"line_{idx:05d}",
                group_id=f"line_{idx:05d}",
                task_type=TaskType.TEXT_CLASSIFICATION,
                prompt=prompt or "Classify this text.",
                text=line,
                highlights=list(highlights or []),
                choices=choices,
            )
            for idx, line in enumerate(lines, start=1)
        ]

    # 4. JSON or JSONL (either already TaskCard-shaped OR arbitrary dicts/strings!)
    if suffix in {".json", ".jsonl"}:
        if not any((prompt, choices, text_col, id_col, group_col, claim_col, option_a_col, option_b_col, image_col)):
            try:
                return load_cards(src_path)
            except Exception:  # noqa: BLE001
                pass

        raw_txt = src_path.read_text(encoding="utf-8").strip()
        if suffix == ".json" or raw_txt.startswith(("[", "{")) and "\n" not in raw_txt:
            parsed = json.loads(raw_txt)
            if isinstance(parsed, dict):
                items = parsed.get("cards") or parsed.get("items") or parsed.get("rows") or parsed.get("data")
                if not isinstance(items, list):
                    items = [parsed]
            elif isinstance(parsed, list):
                items = parsed
            else:
                raise ValueError(f"Unsupported JSON root type in {src_path}")
        else:
            # Handle pretty-printed JSON vs JSONL
            try:
                parsed = json.loads(raw_txt)
                items = parsed.get("cards") or parsed.get("items") or parsed.get("data") if isinstance(parsed, dict) else parsed
            except json.JSONDecodeError:
                items = [json.loads(ln) for ln in raw_txt.splitlines() if ln.strip()]

        cards_out: list[TaskCard] = []
        for idx, item in enumerate(items, start=1):
            if isinstance(item, str):
                item = {"text": item}
            cards_out.append(
                _row_to_card(
                    item,
                    idx,
                    prompt=prompt,
                    choices=choices,
                    text_col=text_col,
                    id_col=id_col,
                    group_col=group_col,
                    claim_col=claim_col,
                    option_a_col=option_a_col,
                    option_b_col=option_b_col,
                    image_col=image_col,
                    highlights=highlights,
                )
            )
        return cards_out

    raise ValueError(
        f"Unsupported input format '{suffix}'. Pass a .csv, .tsv, .jsonl, .json, .txt file, or a directory of images."
    )
