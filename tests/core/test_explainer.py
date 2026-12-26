"""Tests for explainer.py. Written before the implementation (TDD)."""
import pytest

from core.explainer import explain_exception, ExplanationResult, FALLBACK_MESSAGE
from core.extraction import InvoiceFields
from core.match import MatchResult, ExceptionType
from llm.llm_client import FakeLLMClient, LLMCallError


FIELDS = InvoiceFields(
    vendor="Kaveri Auto Components",
    invoice_number="INV-2231",
    invoice_date="2026-12-01",
    po_reference="PO-4471",
    quantity=500,
    unit_price=176.40,
    tax_rate=18.0,
)

FLAGGED_RESULT = MatchResult(
    status="flagged",
    exception_type=ExceptionType.PRICE_MISMATCH,
    detail="Invoice unit price 176.4 deviates 5.0% from PO price 168.0 (tolerance 2%).",
)


def test_explain_exception_happy_path_returns_llm_note():
    llm = FakeLLMClient(response="The invoice overcharges by 5%. Request a correction.")
    result = explain_exception(FLAGGED_RESULT, FIELDS, llm=llm)
    assert result.success is True
    assert result.note == "The invoice overcharges by 5%. Request a correction."


def test_explain_exception_includes_match_detail_in_the_prompt():
    llm = FakeLLMClient(response="ok")
    explain_exception(FLAGGED_RESULT, FIELDS, llm=llm)
    assert len(llm.calls) == 1
    assert "5.0%" in llm.calls[0]["user"]
    assert "price_mismatch" in llm.calls[0]["user"]


def test_explain_exception_falls_back_on_llm_call_error_never_raises():
    llm = FakeLLMClient(response="", raise_error=LLMCallError("provider outage"))
    result = explain_exception(FLAGGED_RESULT, FIELDS, llm=llm)
    assert result.success is False
    assert result.note == FALLBACK_MESSAGE


def test_explain_exception_rejects_a_clean_match_result():
    clean_result = MatchResult(status="clean", exception_type=None, detail="Matched within tolerance.")
    with pytest.raises(ValueError):
        explain_exception(clean_result, FIELDS, llm=FakeLLMClient(response="x"))
