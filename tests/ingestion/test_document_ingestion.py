"""Tests for document_ingestion.py — the shared extract->confidence->route
pipeline extracted from extraction.py (Approach C2 in the design doc) so
purchase orders and goods receipts reuse it instead of duplicating it.

Uses PurchaseOrder (match.py) as the test schema specifically because it is a
DIFFERENT pydantic model than InvoiceFields — proving this module is actually
generic, not invoice logic with the serial numbers filed off.
"""
import json

import pytest

from core.match import PurchaseOrder
from ingestion.document_ingestion import IngestionError, average_confidence, ingest_fields, ingest_with_routing
from llm.llm_client import FakeLLMClient, LLMCallError


def test_average_confidence_on_an_empty_dict_is_zero_not_a_crash():
    assert average_confidence({}) == 0.0


def test_average_confidence_of_several_fields():
    assert average_confidence({"a": 1.0, "b": 0.5}) == 0.75


def test_average_confidence_treats_nan_as_zero():
    assert average_confidence({"document": float("nan")}) == 0.0


def test_partial_per_field_confidence_does_not_route_ready():
    client = FakeLLMClient(response=VALID_PO_JSON)
    result = ingest_with_routing(
        "clean text", client, PurchaseOrder, PO_SYSTEM_PROMPT, {"po_number": 0.99}, required_fields=PO_REQUIRED_FIELDS
    )
    assert result.status == "unverified"
    assert result.reason == "low_confidence"


def test_document_level_confidence_still_routes_ready():
    client = FakeLLMClient(response=VALID_PO_JSON)
    result = ingest_with_routing(
        "clean text", client, PurchaseOrder, PO_SYSTEM_PROMPT, {"document": 0.9}, required_fields=PO_REQUIRED_FIELDS
    )
    assert result.status == "ready"

PO_SYSTEM_PROMPT = "Extract PO fields as JSON."
PO_REQUIRED_FIELDS = frozenset(PurchaseOrder.model_fields.keys()) - {"confidence"}

VALID_PO_JSON = json.dumps({
    "po_number": "PO-9001",
    "vendor": "Test Vendor",
    "quantity": 10,
    "unit_price": 99.5,
    "tax_rate": 18.0,
})


def test_ingest_fields_happy_path_with_a_non_invoice_schema():
    client = FakeLLMClient(response=VALID_PO_JSON)
    po = ingest_fields("some PO text", client, PurchaseOrder, PO_SYSTEM_PROMPT)
    assert isinstance(po, PurchaseOrder)
    assert po.po_number == "PO-9001"
    assert client.calls[0]["json_schema"]["title"] == "PurchaseOrder"


def test_ingest_fields_raises_ingestion_error_on_malformed_json():
    client = FakeLLMClient(response="not json at all")
    with pytest.raises(IngestionError):
        ingest_fields("some PO text", client, PurchaseOrder, PO_SYSTEM_PROMPT)


def test_ingest_fields_raises_ingestion_error_on_missing_required_field():
    client = FakeLLMClient(response=json.dumps({"po_number": "PO-9001"}))
    with pytest.raises(IngestionError):
        ingest_fields("some PO text", client, PurchaseOrder, PO_SYSTEM_PROMPT)


def test_ingest_with_routing_ready_when_confidence_high():
    client = FakeLLMClient(response=VALID_PO_JSON)
    confidence = {f: 0.9 for f in PO_REQUIRED_FIELDS}
    result = ingest_with_routing("clean text", client, PurchaseOrder, PO_SYSTEM_PROMPT, confidence, required_fields=PO_REQUIRED_FIELDS)
    assert result.status == "ready"
    assert result.fields is not None
    assert result.reason is None


def test_ingest_with_routing_unverified_on_low_confidence():
    client = FakeLLMClient(response=VALID_PO_JSON)
    confidence = {f: 0.2 for f in PO_REQUIRED_FIELDS}
    result = ingest_with_routing("garbled text", client, PurchaseOrder, PO_SYSTEM_PROMPT, confidence, required_fields=PO_REQUIRED_FIELDS)
    assert result.status == "unverified"
    assert result.reason == "low_confidence"
    assert result.fields is not None  # parsed fine, just not trusted automatically


def test_ingest_with_routing_unverified_on_parse_exception_never_raises():
    client = FakeLLMClient(response="garbage")
    confidence = {f: 0.99 for f in PO_REQUIRED_FIELDS}  # high confidence, parse still fails
    result = ingest_with_routing("whatever", client, PurchaseOrder, PO_SYSTEM_PROMPT, confidence, required_fields=PO_REQUIRED_FIELDS)
    assert result.status == "unverified"
    assert result.reason == "parse_exception"
    assert result.fields is None


def test_ingest_with_routing_unverified_on_llm_call_failure_never_raises():
    client = FakeLLMClient(response="", raise_error=LLMCallError("provider down"))
    confidence = {f: 0.99 for f in PO_REQUIRED_FIELDS}
    result = ingest_with_routing("whatever", client, PurchaseOrder, PO_SYSTEM_PROMPT, confidence, required_fields=PO_REQUIRED_FIELDS)
    assert result.status == "unverified"
    assert result.reason == "parse_exception"


def test_ingest_with_routing_defaults_to_full_confidence_when_none_given():
    client = FakeLLMClient(response=VALID_PO_JSON)
    result = ingest_with_routing("clean text", client, PurchaseOrder, PO_SYSTEM_PROMPT, None, required_fields=PO_REQUIRED_FIELDS)
    assert result.status == "ready"
    assert all(v == 1.0 for v in result.confidence.values())


def test_ingest_with_routing_threshold_is_configurable():
    client = FakeLLMClient(response=VALID_PO_JSON)
    confidence = {f: 0.6 for f in PO_REQUIRED_FIELDS}
    result = ingest_with_routing("text", client, PurchaseOrder, PO_SYSTEM_PROMPT, confidence, required_fields=PO_REQUIRED_FIELDS, threshold=0.7)
    assert result.status == "unverified", "0.6 average must fail a 0.7 threshold even though it would pass the 0.5 default"
