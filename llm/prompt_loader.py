"""Loader for prompts/*.md. Keeps prompt text in versioned files, not hardcoded
strings in .py modules, so prompt iteration (v1 -> v2 -> ... -> v5) means
editing a markdown file and is visible in prompts/CHANGELOG.md — not buried
in a diff."""
from __future__ import annotations

from pathlib import Path

from paths import PROMPTS_DIR


def prompt_path(name: str) -> Path:
    """The one place `name -> prompts/{name}.md` is spelled out -- also used
    by config/seed_snapshot.py to hash the same files this loader reads."""
    return PROMPTS_DIR / f"{name}.md"


def load_prompt(name: str) -> str:
    # read_text already raises FileNotFoundError naming this exact path --
    # an extra exists() check before it would only add a TOCTOU-prone stat.
    return prompt_path(name).read_text(encoding="utf-8").strip()
