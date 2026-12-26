"""Tests for ingestion_demo.py — the /documents page's live demonstration of
document_ingestion.py's shared pipeline (Approach C2) against sample PO/GRN
documents. Written before the implementation (TDD).
"""
from llm.llm_client import FixtureLLMClient

from ingestion.ingestion_demo import (
    build_demo_fixture_responses,
    load_demo_cases,
    run_demo_ingestion,
)


def test_loads_four_demo_cases():
    cases = load_demo_cases()
    assert len(cases) == 4
    assert {c.id for c in cases} == {"demo-po-clean", "demo-po-garbled", "demo-grn-clean", "demo-grn-garbled"}


def test_demo_cases_cover_both_doc_types():
    cases = load_demo_cases()
    doc_types = {c.doc_type for c in cases}
    assert doc_types == {"po", "grn"}


def _fixture_llm():
    return FixtureLLMClient(responses=build_demo_fixture_responses())


def test_clean_po_routes_ready():
    records = run_demo_ingestion(_fixture_llm())
    rec = next(r for r in records if r["id"] == "demo-po-clean")
    assert rec["status"] == "ready"
    assert rec["doc_type"] == "po"
    assert rec["fields"]["po_number"] == "PO-9900"
    assert rec["fields"]["vendor"] == "Bluewave Components"


def test_garbled_po_routes_unverified():
    records = run_demo_ingestion(_fixture_llm())
    rec = next(r for r in records if r["id"] == "demo-po-garbled")
    assert rec["status"] == "unverified"
    assert rec["reason"] == "low_confidence"


def test_clean_grn_routes_ready():
    records = run_demo_ingestion(_fixture_llm())
    rec = next(r for r in records if r["id"] == "demo-grn-clean")
    assert rec["status"] == "ready"
    assert rec["doc_type"] == "grn"
    assert rec["fields"]["grn_number"] == "GRN-9900"


def test_garbled_grn_routes_unverified():
    records = run_demo_ingestion(_fixture_llm())
    rec = next(r for r in records if r["id"] == "demo-grn-garbled")
    assert rec["status"] == "unverified"
    assert rec["reason"] == "low_confidence"


def test_every_record_carries_its_confidence_dict_for_display():
    records = run_demo_ingestion(_fixture_llm())
    for rec in records:
        assert rec["confidence"]
        assert all(isinstance(v, float) for v in rec["confidence"].values())


def test_build_demo_fixture_responses_covers_every_case():
    cases = load_demo_cases()
    responses = build_demo_fixture_responses()
    for case in cases:
        assert case.raw_text in responses
