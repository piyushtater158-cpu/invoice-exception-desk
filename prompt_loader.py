"""Loader for prompts/*.md. Keeps prompt text in versioned files, not hardcoded
strings in .py modules, so prompt iteration (v1 -> v2 -> v3) means editing a
markdown file and is visible in prompts/CHANGELOG.md — not buried in a diff."""
from __future__ import annotations

from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


def load_prompt(name: str) -> str:
    path = PROMPTS_DIR / f"{name}.md"
    if not path.exists():
        raise FileNotFoundError(f"No prompt file at {path}")
    return path.read_text(encoding="utf-8").strip()
