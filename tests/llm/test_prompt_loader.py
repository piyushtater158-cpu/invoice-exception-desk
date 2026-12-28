"""Tests for the prompts/ loader and the fact that extraction.py/explainer.py
actually read their prompt text from files, not hardcoded strings (T5)."""
from llm.prompt_loader import load_prompt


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
    from core import extraction

    # v5 is the live default since 2026-12-28 (prompts/CHANGELOG.md): v4's
    # toolkit-JSON prompt with the tax-rate percentage convention restored.
    assert load_prompt("extraction_v5") == extraction.EXTRACTION_SYSTEM_PROMPT
    assert "18.0 for 18%" in extraction.EXTRACTION_SYSTEM_PROMPT


def test_explainer_module_prompt_comes_from_the_file():
    from core import explainer

    assert load_prompt("explainer_v1") == explainer.EXPLAINER_SYSTEM_PROMPT
