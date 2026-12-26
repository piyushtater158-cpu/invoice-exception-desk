"""Tests for document_types.py -- the doc_type registry (Approach C) that
dispatches real document intake to the right schema/prompt and, on a "ready"
result, merges it into live app state (pos/grns dicts, or the real invoice
queue). Written before the implementation (TDD).
"""
import json
from types import SimpleNamespace

from core.match import GoodsReceipt, PurchaseOrder
from core.storage import Storage
from ingestion.document_types import DOCUMENT_TYPES, ingest_and_merge
from llm.llm_client import FakeLLMClient


def _fake_app_state(tmp_path):
    storage = Storage(invoices_path=tmp_path / "invoices.json", audit_log_path=tmp_path / "audit_log.json")
    storage.seed(invoices=[], audit_log=[])
    return SimpleNamespace(pos={}, grns={}, storage=storage)


def test_registry_has_invoice_po_and_grn():
    assert set(DOCUMENT_TYPES.keys()) == {"invoice", "po", "grn"}


def test_ready_po_merges_into_the_live_pos_dict(tmp_path):
    app_state = _fake_app_state(tmp_path)
    response_json = json.dumps({"po_number": "PO-NEW-01", "vendor": "New Vendor", "quantity": 5, "unit_price": 10.0, "tax_rate": 18.0})
    llm = FakeLLMClient(response=response_json)
    confidence = {"po_number": 0.9, "vendor": 0.9, "quantity": 0.9, "unit_price": 0.9, "tax_rate": 0.9}

    result = ingest_and_merge("po", "raw po text", llm=llm, confidence=confidence, app_state=app_state)

    assert result["status"] == "ready"
    assert result["merged"] is True
    assert "PO-NEW-01" in app_state.pos
    assert app_state.pos["PO-NEW-01"].vendor == "New Vendor"


def test_unverified_po_never_touches_live_state(tmp_path):
    app_state = _fake_app_state(tmp_path)
    response_json = json.dumps({"po_number": "PO-NEW-02", "vendor": "Shaky Vendor", "quantity": 5, "unit_price": 10.0, "tax_rate": 18.0})
    llm = FakeLLMClient(response=response_json)
    confidence = {"po_number": 0.2, "vendor": 0.2, "quantity": 0.2, "unit_price": 0.2, "tax_rate": 0.2}

    result = ingest_and_merge("po", "garbled po text", llm=llm, confidence=confidence, app_state=app_state)

    assert result["status"] == "unverified"
    assert result["merged"] is False
    assert "PO-NEW-02" not in app_state.pos


def test_ready_grn_merges_into_the_live_grns_dict(tmp_path):
    app_state = _fake_app_state(tmp_path)
    response_json = json.dumps({"grn_number": "GRN-NEW-01", "po_number": "PO-NEW-01", "quantity_received": 5})
    llm = FakeLLMClient(response=response_json)
    confidence = {"grn_number": 0.9, "po_number": 0.9, "quantity_received": 0.9}

    result = ingest_and_merge("grn", "raw grn text", llm=llm, confidence=confidence, app_state=app_state)

    assert result["status"] == "ready"
    assert result["merged"] is True
    assert "PO-NEW-01" in app_state.grns
    assert app_state.grns["PO-NEW-01"].quantity_received == 5


def test_ready_invoice_runs_the_real_three_way_match_and_lands_in_the_queue(tmp_path):
    app_state = _fake_app_state(tmp_path)
    app_state.pos["PO-EXIST-01"] = PurchaseOrder(po_number="PO-EXIST-01", vendor="Known Vendor", quantity=5, unit_price=10.0, tax_rate=18.0)
    app_state.grns["PO-EXIST-01"] = GoodsReceipt(grn_number="GRN-EXIST-01", po_number="PO-EXIST-01", quantity_received=5)

    response_json = json.dumps({
        "vendor": "Known Vendor", "invoice_number": "INV-SUBMIT-01", "invoice_date": "2026-12-23",
        "po_reference": "PO-EXIST-01", "quantity": 5, "unit_price": 10.0, "tax_rate": 18.0,
    })
    llm = FakeLLMClient(response=response_json)
    confidence = {f: 0.9 for f in ("vendor", "invoice_number", "invoice_date", "po_reference", "quantity", "unit_price", "tax_rate")}

    result = ingest_and_merge("invoice", "raw invoice text", llm=llm, confidence=confidence, app_state=app_state)

    assert result["status"] == "ready"
    assert result["merged"] is True
    invoices = app_state.storage.list_invoices()
    assert any(inv["invoice_number"] == "INV-SUBMIT-01" and inv["status"] == "clean" for inv in invoices)


def test_unverified_invoice_never_touches_storage(tmp_path):
    app_state = _fake_app_state(tmp_path)
    response_json = json.dumps({
        "vendor": "Shaky Vendor", "invoice_number": "INV-SUBMIT-02", "invoice_date": "2026-12-23",
        "po_reference": "PO-GHOST", "quantity": 5, "unit_price": 10.0, "tax_rate": 18.0,
    })
    llm = FakeLLMClient(response=response_json)
    confidence = {f: 0.1 for f in ("vendor", "invoice_number", "invoice_date", "po_reference", "quantity", "unit_price", "tax_rate")}

    result = ingest_and_merge("invoice", "garbled invoice text", llm=llm, confidence=confidence, app_state=app_state)

    assert result["status"] == "unverified"
    assert result["merged"] is False
    assert app_state.storage.list_invoices() == []


def test_ready_po_carries_its_ingestion_confidence_onto_the_merged_model(tmp_path):
    # Regression test for the bug where a "ready" PO merged with
    # confidence=None ("fully trusted", match.py:60) regardless of how it
    # actually scored, because document_types.py never stamped
    # IngestionResult.confidence onto the model before merging. Fails on
    # the pre-fix code.
    app_state = _fake_app_state(tmp_path)
    response_json = json.dumps({"po_number": "PO-NEW-03", "vendor": "New Vendor", "quantity": 5, "unit_price": 10.0, "tax_rate": 18.0})
    llm = FakeLLMClient(response=response_json)
    confidence = {"document": 0.9}

    ingest_and_merge("po", "raw po text", llm=llm, confidence=confidence, app_state=app_state)

    assert app_state.pos["PO-NEW-03"].confidence == {"document": 0.9}


def test_ready_grn_carries_its_ingestion_confidence_onto_the_merged_model(tmp_path):
    app_state = _fake_app_state(tmp_path)
    response_json = json.dumps({"grn_number": "GRN-NEW-02", "po_number": "PO-NEW-03", "quantity_received": 5})
    llm = FakeLLMClient(response=response_json)
    confidence = {"document": 0.9}

    ingest_and_merge("grn", "raw grn text", llm=llm, confidence=confidence, app_state=app_state)

    assert app_state.grns["PO-NEW-03"].confidence == {"document": 0.9}


def test_merged_po_confidence_actually_reaches_the_three_way_match_gate(tmp_path, monkeypatch):
    # End-to-end proof: a PO ingested just above ingest_with_routing's
    # threshold but below match.py's own PO_GRN_CONFIDENCE_THRESHOLD (once
    # that threshold is tuned independently) must cause a later invoice
    # against it to come back po_unverified -- not silently compared as
    # fully trusted. This is the test that would have caught the bug;
    # tests/test_match.py's PO_UNVERIFIED tests construct PurchaseOrder
    # directly and never exercise this merge path.
    from core import match

    monkeypatch.setattr(match, "PO_GRN_CONFIDENCE_THRESHOLD", 0.6)

    app_state = _fake_app_state(tmp_path)
    po_response = json.dumps({"po_number": "PO-NEW-04", "vendor": "Known Vendor", "quantity": 5, "unit_price": 10.0, "tax_rate": 18.0})
    ingest_and_merge("po", "raw po text", llm=FakeLLMClient(response=po_response), confidence={"document": 0.55}, app_state=app_state)
    assert "PO-NEW-04" in app_state.pos  # cleared ingest_with_routing's own 0.5 threshold

    app_state.grns["PO-NEW-04"] = GoodsReceipt(grn_number="GRN-EXIST-02", po_number="PO-NEW-04", quantity_received=5)
    invoice_response = json.dumps({
        "vendor": "Known Vendor", "invoice_number": "INV-SUBMIT-03", "invoice_date": "2026-12-23",
        "po_reference": "PO-NEW-04", "quantity": 5, "unit_price": 10.0, "tax_rate": 18.0,
    })
    confidence = {f: 0.9 for f in ("vendor", "invoice_number", "invoice_date", "po_reference", "quantity", "unit_price", "tax_rate")}
    result = ingest_and_merge("invoice", "raw invoice text", llm=FakeLLMClient(response=invoice_response), confidence=confidence, app_state=app_state)

    invoices = app_state.storage.list_invoices()
    submitted = next(inv for inv in invoices if inv["invoice_number"] == "INV-SUBMIT-03")
    assert submitted["exception_type"] == "po_unverified"


def test_confidence_unavailable_never_merges_even_with_parseable_fields(tmp_path):
    # Docling reported nothing (e.g. a DOCX) -- even a perfectly valid LLM
    # response and a confidence dict that would otherwise clear the
    # threshold must still route to unverified, never "ready".
    app_state = _fake_app_state(tmp_path)
    response_json = json.dumps({"po_number": "PO-NEW-05", "vendor": "New Vendor", "quantity": 5, "unit_price": 10.0, "tax_rate": 18.0})
    llm = FakeLLMClient(response=response_json)

    result = ingest_and_merge(
        "po", "raw po text", llm=llm, confidence={"document": 0.99}, app_state=app_state, confidence_unavailable=True
    )

    assert result["status"] == "unverified"
    assert result["reason"] == "confidence_unavailable"
    assert result["merged"] is False
    assert app_state.pos == {}
