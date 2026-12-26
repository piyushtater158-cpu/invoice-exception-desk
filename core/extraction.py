"""Field extraction: LLM parses invoice text into structured fields; Docling
(simulated via supplied confidence until real PDF/OCR input exists — see the
design doc's Dependencies) supplies per-field confidence. The LLM never reports
its own confidence (decided: D5) — confidence is a property of how clearly the
document was scanned, not the model's self-assessed certainty.

This module implements state machine #2 from STATE_MACHINES.md (Extraction
Confidence Routing): extract -> confidence computed -> route to match or
manual_entry. It never raises out of extract_with_routing — a parse failure or
provider outage is caught and routed to manual_entry, never left to crash the
batch run (Match Tolerances: Unreadable scan).

Retrofit onto the shared document_ingestion.py pipeline (Approach C2 in the
design doc) so purchase orders and goods receipts reuse this exact
extract->confidence->route shape instead of duplicating it.
"""
from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel

from ingestion.document_ingestion import IngestionError, ingest_fields, ingest_with_routing
from llm.llm_client import LLMClient
from llm.prompt_loader import load_prompt

CONFIDENCE_THRESHOLD = 0.5


class InvoiceFields(BaseModel):
    """The 7 required extracted fields. Single source of truth: every other
    module (golden_set.py's ground truth, eval_prompts.py's scoring categories)
    derives its field list from this schema, never a hand-copied list (D2)."""

    vendor: str
    invoice_number: str
    invoice_date: str
    po_reference: str
    quantity: int
    unit_price: float
    tax_rate: float


REQUIRED_FIELDS: frozenset[str] = frozenset(InvoiceFields.model_fields.keys())


class ExtractionError(IngestionError):
    """Raised when the LLM's response can't be parsed into InvoiceFields —
    malformed JSON, missing fields, or wrong types. Caught by extract_with_routing
    and treated as confidence 0 (routed to manual_entry), never propagated."""


EXTRACTION_SYSTEM_PROMPT = load_prompt("extraction_v2")


def extract_fields(raw_text: str, llm: LLMClient) -> InvoiceFields:
    """Call the LLM once and parse its response. Raises ExtractionError on any
    parse/validation failure — callers that want graceful degradation should use
    extract_with_routing instead of calling this directly. Thin wrapper over the
    shared document_ingestion.ingest_fields: re-raises the generic IngestionError
    as the invoice-specific ExtractionError so existing `except ExtractionError`
    callers keep working unchanged after this retrofit."""
    try:
        return ingest_fields(raw_text, llm, InvoiceFields, EXTRACTION_SYSTEM_PROMPT)
    except IngestionError as e:
        raise ExtractionError(str(e)) from e


@dataclass
class RoutingResult:
    routed_to: str  # "match" | "manual_entry"
    fields: InvoiceFields | None
    confidence: dict[str, float]
    reason: str | None = None  # "low_confidence" | "extraction_exception" when manual_entry


def extract_with_routing(
    raw_text: str,
    llm: LLMClient,
    confidence: dict[str, float] | None,
) -> RoutingResult:
    """Implements the Unreadable-scan routing rule: a caught extraction exception
    (hard parse failure or provider outage) is treated as equivalent to confidence
    0 and routed to manual_entry, exactly like a genuinely low-confidence scan —
    this function must never raise. Thin wrapper over the shared
    document_ingestion.ingest_with_routing: translates its generic
    "ready"/"unverified" status into this module's existing "match"/"manual_entry"
    RoutingResult so every existing caller/test is unaffected by the retrofit."""
    result = ingest_with_routing(
        raw_text,
        llm,
        InvoiceFields,
        EXTRACTION_SYSTEM_PROMPT,
        confidence,
        required_fields=REQUIRED_FIELDS,
        threshold=CONFIDENCE_THRESHOLD,
    )
    if result.status == "unverified":
        reason = "low_confidence" if result.reason == "low_confidence" else "extraction_exception"
        return RoutingResult(routed_to="manual_entry", fields=result.fields, confidence=result.confidence, reason=reason)
    return RoutingResult(routed_to="match", fields=result.fields, confidence=result.confidence)
