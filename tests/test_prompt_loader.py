"""Tests for the prompts/ loader and the fact that extraction.py/explainer.py
actually read their prompt text from files, not hardcoded strings (T5)."""
from pathlib import Path

from prompt_loader import load_prompt


def test_load_prompt_reads_extraction_v1():
    text = load_prompt("extraction_v1")
    assert "invoice field extractor" in text


def test_load_prompt_strips_trailing_whitespace():
    text = load_prompt("extraction_v1")
    assert text == text.strip()


def test_load_prompt_missing_file_raises_clear_error():
    import pytest

    with pytest.raises(FileNotFoundError):
        load_prompt("does_not_exist_v99")


def test_extraction_module_prompt_comes_from_the_file():
    import extraction

    # v2 is the live default since 2026-12-23 (prompts/CHANGELOG.md): a real
    # extraction defect was found and fixed (ambiguous DD-MM vs MM-DD dates).
    assert extraction.EXTRACTION_SYSTEM_PROMPT == load_prompt("extraction_v2")


def test_explainer_module_prompt_comes_from_the_file():
    import explainer

    assert explainer.EXPLAINER_SYSTEM_PROMPT == load_prompt("explainer_v1")
