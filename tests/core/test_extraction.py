"""Tests for extraction.py. Written before the implementation (TDD)."""
import json

import pytest

from core.extraction import (
    REQUIRED_FIELDS,
    ExtractionError,
    InvoiceFields,
    extract_fields,
    extract_with_routing,
    parse_flexible_date,
)
from llm.llm_client import FakeLLMClient, LLMCallError

VALID_LLM_JSON = json.dumps({
    "vendor": "Anand Steel Traders",
    "invoice_number": "INV-2219",
    "invoice_date": "2026-11-20",
    "po_reference": "PO-4402",
    "quantity": 280,
    "unit_price": 444.64,
    "tax_rate": 18.0,
})


def test_required_fields_derive_from_the_schema_not_a_hand_copied_list():
    """Regression test for the D2 hand-synced-list fix: REQUIRED_FIELDS must be
    computed from InvoiceFields.model_fields, never typed out separately."""
    assert set(InvoiceFields.model_fields.keys()) == REQUIRED_FIELDS
    assert {
        "vendor", "invoice_number", "invoice_date",
        "po_reference", "quantity", "unit_price", "tax_rate",
    } == REQUIRED_FIELDS


def test_parse_flexible_date_maps_ocr_avg_to_august():
    assert parse_flexible_date("Avg 31, 2013").strftime("%Y-%m-%d") == "2013-08-31"
    assert parse_flexible_date("31 Avg 2013").strftime("%Y-%m-%d") == "2013-08-31"


def test_parse_flexible_date_accepts_a_comma_after_the_day():
    assert parse_flexible_date("Aug 31, 2013").strftime("%Y-%m-%d") == "2013-08-31"


def test_extract_fields_happy_path():
    client = FakeLLMClient(response=VALID_LLM_JSON)
    fields = extract_fields(raw_text="some invoice text", llm=client)
    assert fields.vendor == "Anand Steel Traders"
    assert fields.quantity == 280
    assert len(client.calls) == 1
    assert client.calls[0]["json_schema"]["title"] == "InvoiceFields"


def test_extract_fields_accepts_fenced_json():
    client = FakeLLMClient(response=f"```json\n{VALID_LLM_JSON}\n```")
    fields = extract_fields(raw_text="some invoice text", llm=client)
    assert fields.invoice_number == "INV-2219"


def test_extract_fields_raises_on_malformed_json():
    client = FakeLLMClient(response="not json at all")
    with pytest.raises(ExtractionError):
        extract_fields(raw_text="some invoice text", llm=client)


def test_extract_fields_raises_on_missing_required_field():
    incomplete = json.dumps({"vendor": "X"})  # missing 6 required fields
    client = FakeLLMClient(response=incomplete)
    with pytest.raises(ExtractionError):
        extract_fields(raw_text="some invoice text", llm=client)


# ---- confidence-threshold routing (Match Tolerances: Unreadable scan rule) ----


def test_routing_proceeds_to_match_when_confidence_high_and_no_error():
    client = FakeLLMClient(response=VALID_LLM_JSON)
    confidence = {f: 0.95 for f in REQUIRED_FIELDS}
    result = extract_with_routing(raw_text="clean text", llm=client, confidence=confidence)
    assert result.routed_to == "match"
    assert result.fields is not None
    assert result.confidence == confidence


def test_routing_sends_to_manual_entry_when_average_confidence_below_half():
    client = FakeLLMClient(response=VALID_LLM_JSON)
    confidence = {
        "vendor": 0.40, "invoice_number": 0.38, "invoice_date": 0.35,
        "po_reference": 0.15, "quantity": 0.30, "unit_price": 0.25, "tax_rate": 0.20,
    }
    result = extract_with_routing(raw_text="degraded scan text", llm=client, confidence=confidence)
    assert result.routed_to == "manual_entry"
    assert result.reason == "low_confidence"


def test_routing_sends_to_manual_entry_on_extraction_exception_never_crashes():
    client = FakeLLMClient(response="garbage, not json")
    confidence = {f: 0.99 for f in REQUIRED_FIELDS}  # high confidence, but parsing still fails
    result = extract_with_routing(raw_text="whatever", llm=client, confidence=confidence)
    assert result.routed_to == "manual_entry"
    assert result.reason == "parse_exception"
    assert result.fields is None


def test_routing_sends_to_manual_entry_on_llm_call_failure_never_crashes():
    client = FakeLLMClient(response="", raise_error=LLMCallError("provider down"))
    confidence = {f: 0.99 for f in REQUIRED_FIELDS}
    result = extract_with_routing(raw_text="whatever", llm=client, confidence=confidence)
    assert result.routed_to == "manual_entry"
    assert result.reason == "parse_exception"


def test_routing_defaults_to_full_confidence_when_none_given():
    """No OCR confidence supplied (Docling considered the scan fully readable) ->
    default to 1.0 per field, which safely clears the 0.5 threshold."""
    client = FakeLLMClient(response=VALID_LLM_JSON)
    result = extract_with_routing(raw_text="clean text", llm=client, confidence=None)
    assert result.routed_to == "match"
    assert all(v == 1.0 for v in result.confidence.values())


def test_routing_confidence_threshold_is_exactly_half_inclusive_at_boundary():
    client = FakeLLMClient(response=VALID_LLM_JSON)
    confidence = {f: 0.5 for f in REQUIRED_FIELDS}  # average exactly 0.5
    result = extract_with_routing(raw_text="borderline", llm=client, confidence=confidence)
    assert result.routed_to == "match", "average == 0.5 must clear the threshold (>= 0.5, not > 0.5)"


# ---- real-document findings (prompts/CHANGELOG.md's extraction_v2->v3 entry) ----
# Found by running real, non-synthetic invoice samples through the live local
# model: every golden/hard case always states an explicit PO reference and tax
# rate and is a single line item, so none of these three failure modes were
# ever exercised before.


def test_routing_sends_a_tax_rate_free_extraction_to_manual_entry_not_to_match():
    """A real invoice with no tax/GST line at all made a local model invent 18%
    (India's common GST rate) rather than report it couldn't find one. The v3
    prompt now asks for null instead of a guess; this is the code-side half of
    that fix -- a null tax_rate must never reach three_way_match, which has no
    way to compare a guessed number against the PO's tax schedule safely."""
    response = json.dumps({**json.loads(VALID_LLM_JSON), "tax_rate": None})
    client = FakeLLMClient(response=response)
    result = extract_with_routing(raw_text="invoice with no tax line", llm=client, confidence=None)
    assert result.routed_to == "manual_entry"
    assert result.reason == "incomplete_extraction"
    assert result.fields is not None  # still shown to the reviewer, just not matched


@pytest.mark.parametrize("placeholder", ["Not provided", "N/A", "none", "Unknown", "not stated"])
def test_po_reference_placeholder_phrases_normalize_to_empty_string(placeholder):
    """A local model was observed returning the v3 prompt's requested "" on one
    real invoice and a prose placeholder on another, same prompt, same run --
    the model's wording choice must not change the stored value's meaning."""
    response = json.dumps({**json.loads(VALID_LLM_JSON), "po_reference": placeholder})
    fields = extract_fields(raw_text="whatever", llm=FakeLLMClient(response=response))
    assert fields.po_reference == ""


def test_routing_accepts_an_empty_po_reference_as_a_legitimate_missing_po_signal():
    """A real invoice frequently cites no PO at all (not malformed -- just
    absent). The v3 prompt asks for "" rather than a prose placeholder like
    "Not provided", so three_way_match's PO lookup fails predictably instead of
    by accident on whatever wording the model chose."""
    response = json.dumps({**json.loads(VALID_LLM_JSON), "po_reference": ""})
    client = FakeLLMClient(response=response)
    result = extract_with_routing(raw_text="invoice with no PO cited", llm=client, confidence=None)
    assert result.routed_to == "match"
    assert result.fields.po_reference == ""


@pytest.mark.parametrize(
    ("raw_date", "expected_iso"),
    [
        ("2026-11-20", "2026-11-20"),
        ("20 Nov 2026", "2026-11-20"),
        ("20 November 2026", "2026-11-20"),
        ("04-12-2026", "2026-12-04"),  # day-first, not month-first
        ("12/06/2023", "2023-06-12"),  # a real sample invoice returned this un-normalized
    ],
)
def test_invoice_date_normalizes_every_known_format_to_iso(raw_date, expected_iso):
    response = json.dumps({**json.loads(VALID_LLM_JSON), "invoice_date": raw_date})
    fields = extract_fields(raw_text="whatever", llm=FakeLLMClient(response=response))
    assert fields.invoice_date == expected_iso


def test_invoice_date_unparseable_is_treated_as_an_extraction_failure():
    response = json.dumps({**json.loads(VALID_LLM_JSON), "invoice_date": "not a date"})
    client = FakeLLMClient(response=response)
    result = extract_with_routing(raw_text="whatever", llm=client, confidence=None)
    assert result.routed_to == "manual_entry"
    assert result.reason == "parse_exception"


def test_po_reference_trailing_space_is_stripped():
    response = json.dumps({**json.loads(VALID_LLM_JSON), "po_reference": "PO-4402 "})
    fields = extract_fields(raw_text="whatever", llm=FakeLLMClient(response=response))
    assert fields.po_reference == "PO-4402"


def test_unit_price_is_rounded_to_currency_precision():
    """A real multi-line-item invoice made a local model return a blended unit
    price with 14 decimal digits (895 / 17 ...). Currency has 2."""
    response = json.dumps({**json.loads(VALID_LLM_JSON), "unit_price": 55.294117647058825})
    fields = extract_fields(raw_text="whatever", llm=FakeLLMClient(response=response))
    assert fields.unit_price == 55.29
