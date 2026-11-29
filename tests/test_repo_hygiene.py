"""Open-source release hygiene tests: zero secrets, zero local paths, semver sync, full URLs."""

from __future__ import annotations

from pathlib import Path
import re

import conducttraining

_SECRET_PATTERNS = [
    re.compile(r"\bsk-[A-Za-z0-9]{20,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"\bAIza[0-9A-Za-z\-_]{30,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"C:\\\\Users\\\\", re.IGNORECASE),
    re.compile(r"C:/Users/", re.IGNORECASE),
    re.compile(r"\b(?:192\.168|10\.\d{1,3}|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7]))\.\d{1,3}\.\d{1,3}\b"),
]

_SKIP_DIRS = {".git", ".pytest_cache", "__pycache__", "build", "dist", "work", "outputs"}


def _iter_repo_text_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for p in root.rglob("*"):
        if any(part in _SKIP_DIRS or part.endswith(".egg-info") for part in p.parts):
            continue
        if p.is_file() and p.suffix.lower() in {
            ".py",
            ".md",
            ".toml",
            ".json",
            ".jsonl",
            ".html",
            ".svg",
            "",
        }:
            files.append(p)
    return files


def test_version_changelog_and_style_guide_sync() -> None:
    root = Path(__file__).resolve().parent.parent
    version_txt = (root / "VERSION").read_text(encoding="utf-8").strip()
    assert version_txt == "0.2.0"
    assert conducttraining.__version__ == version_txt
    assert f"## [{version_txt}]" in (root / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "Version **1.0.0**" in (root / "STYLE_GUIDE.md").read_text(encoding="utf-8")
    assert (root / "docs" / "COMPETITIVE_LANDSCAPE.md").exists()
    cff = (root / "CITATION.cff").read_text(encoding="utf-8")
    assert f"version: {version_txt}" in cff
    assert "https://orcid.org/0000-0002-9902-5077" in cff
    assert "https://github.com/ConductScience-Foundation/conducttraining" in cff


def test_no_secrets_local_paths_or_private_ips() -> None:
    root = Path(__file__).resolve().parent.parent
    this_file = Path(__file__).resolve()
    for file_path in _iter_repo_text_files(root):
        if file_path.resolve() == this_file:
            continue
        text = file_path.read_text(encoding="utf-8")
        for rx in _SECRET_PATTERNS:
            match = rx.search(text)
            assert match is None, f"Forbidden pattern '{match.group(0)}' found in {file_path}"
