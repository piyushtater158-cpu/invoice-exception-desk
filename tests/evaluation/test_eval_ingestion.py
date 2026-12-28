"""Tests for evaluation/eval_ingestion.py. Conversion and the LLM are faked;
the live OCR path is covered by tests/ingestion/test_docling_adapter.py."""
import json

from evaluation.eval_ingestion import (
    evaluate_sample,
    load_real_sample_cases,
    render_markdown,
    score_labeled_fields,
)
from ingestion.docling_adapter import ConvertedDocument, DocumentConversionError
from llm.llm_client import FakeLLMClient
from paths import REAL_SAMPLES_DIR


def test_loads_five_real_sample_cases():
    cases = load_real_sample_cases()
    assert [case.id for case in cases] == ["real-in1", "real-in2", "real-po1", "real-po2", "real-po3"]
    for case in cases:
        assert (REAL_SAMPLES_DIR / case.filename).is_file()


def test_in1_ground_truth_records_absent_tax_and_po():
    case = next(c for c in load_real_sample_cases() if c.id == "real-in1")
    assert case.expected["tax_rate"] is None
    assert case.expected["po_reference"] == ""
    assert case.expected_ingest_reason == "incomplete_extraction"
    assert "quantity" not in case.expected


def test_score_labeled_fields_only_compares_labeled_keys():
    scored = score_labeled_fields(
        {"vendor": "Fountainhead A+E", "tax_rate": None, "quantity": 99},
        {"vendor": "fountainhead a+e", "tax_rate": None},
    )
    assert scored["field_correct"] == {"vendor": True, "tax_rate": True}
    assert scored["overall_score"] == 1.0


def test_score_labeled_fields_treats_null_tax_as_wrong_against_a_stated_rate():
    scored = score_labeled_fields({"tax_rate": None}, {"tax_rate": 10.0})
    assert scored["field_correct"]["tax_rate"] is False


def test_evaluate_sample_records_conversion_failure_without_calling_the_llm():
    case = load_real_sample_cases()[0]
    llm = FakeLLMClient(response="{}")

    def _boom(_path):
        raise DocumentConversionError("ocr failed")

    row = evaluate_sample(case, llm=llm, convert=_boom)
    assert row["converted"] is False
    assert "ocr failed" in row["conversion_error"]
    assert llm.calls == []


def test_evaluate_sample_routes_a_tax_free_invoice_to_incomplete_extraction():
    case = next(c for c in load_real_sample_cases() if c.id == "real-in1")
    llm = FakeLLMClient(
        response=json.dumps(
            {
                "vendor": "Fountainhead A+E",
                "invoice_number": "GALT-009",
                "invoice_date": "2013-08-31",
                "po_reference": "",
                "quantity": 1,
                "unit_price": 11812.50,
                "tax_rate": None,
            }
        )
    )

    def _convert(_path):
        return ConvertedDocument(
            text="INVOICE NUMBER GALT-009 BALANCE DUE $11,812.50 Fountainhead A+E extra recovered text",
            confidence=0.72,
            mean_confidence=0.81,
            grade="fair",
        )

    row = evaluate_sample(case, llm=llm, convert=_convert)
    assert row["converted"] is True
    assert row["ocr_ok"] is True
    assert row["ingest_status"] == "unverified"
    assert row["ingest_reason"] == "incomplete_extraction"
    assert row["routing_agreed"] is True
    assert row["extraction_score"] == 1.0


def test_render_markdown_states_this_is_not_the_golden_set():
    report = {
        "generated_at": "2026-12-26T00:00:00Z",
        "model": "fake",
        "summary": {
            "n_cases": 1,
            "converted": 1,
            "ocr_ok": 1,
            "parsed": 1,
            "routing_hits": 1,
            "mean_extraction": 1.0,
            "cases": [
                {
                    "id": "real-in1",
                    "converted": True,
                    "ocr_ok": True,
                    "extraction_score": 1.0,
                    "routing_agreed": True,
                    "ingest_status": "unverified",
                    "ingest_reason": "incomplete_extraction",
                }
            ],
        },
    }
    text = render_markdown(report)
    assert "not golden-set 14/14" in text
    assert "real-in1" in text
