"""Tests for json_response.py's shared model-output unwrap (moved here from
tests/evaluation/test_eval_local.py -- this module has no eval dependency)."""
import pytest

from llm.json_response import parse_json_object


def test_parse_json_object_strips_fences_and_thinking():
    raw = '<think>plan</think>\n```json\n{"vendor": "Acme"}\n```'
    assert parse_json_object(raw) == {"vendor": "Acme"}


def test_parse_json_object_works_without_any_wrapping():
    assert parse_json_object('{"vendor": "Acme"}') == {"vendor": "Acme"}


def test_parse_json_object_rejects_non_string_input():
    with pytest.raises(ValueError, match="not text"):
        parse_json_object(None)


def test_parse_json_object_rejects_a_bare_json_array_with_no_object_braces():
    """No {...} in the text at all -- never reaches json.loads."""
    with pytest.raises(ValueError, match="did not contain a JSON object"):
        parse_json_object("[1, 2, 3]")


def test_parse_json_object_handles_an_array_nested_inside_the_object():
    assert parse_json_object('{"items": [1, 2, 3]}') == {"items": [1, 2, 3]}


def test_parse_json_object_rejects_text_with_no_braces_at_all():
    with pytest.raises(ValueError, match="did not contain a JSON object"):
        parse_json_object("no json here")


def test_parse_json_object_rejects_an_unclosed_thinking_block():
    with pytest.raises(ValueError, match="never closed"):
        parse_json_object('<think>{"vendor": "HALLUCINATED", "invoice_number": "X"}')
