"""Tests for extraction.py. Written before the implementation (TDD)."""
import json

import pytest

from core.extraction import (
    InvoiceFields,
    ExtractionError,
    extract_fields,
    extract_with_routing,
    REQUIRED_FIELDS,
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
    assert REQUIRED_FIELDS == set(InvoiceFields.model_fields.keys())
    assert REQUIRED_FIELDS == {
        "vendor", "invoice_number", "invoice_date",
        "po_reference", "quantity", "unit_price", "tax_rate",
    }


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
    assert result.reason == "extraction_exception"
    assert result.fields is None


def test_routing_sends_to_manual_entry_on_llm_call_failure_never_crashes():
    client = FakeLLMClient(response="", raise_error=LLMCallError("provider down"))
    confidence = {f: 0.99 for f in REQUIRED_FIELDS}
    result = extract_with_routing(raw_text="whatever", llm=client, confidence=confidence)
    assert result.routed_to == "manual_entry"
    assert result.reason == "extraction_exception"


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
