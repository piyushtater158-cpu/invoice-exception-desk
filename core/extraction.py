"""Field extraction: LLM parses invoice text into structured fields. Real
/documents uploads get document-level Docling confidence; the 15-invoice
golden set still uses simulated per-field confidence. The LLM never reports
its own confidence (decided: D5) — confidence is a property of how clearly
the document was scanned, not the model's self-assessed certainty.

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
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, field_validator

from ingestion.document_ingestion import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    IngestionError,
    ingest_fields,
    ingest_with_routing,
)
from llm.llm_client import LLMClient
from llm.prompt_loader import load_prompt

# Same bar ingest_with_routing defaults to for any document type; named here
# too (rather than passed as the bare import) so this module's own 0.5-ness
# reads as a decision, not an accident, and stays a single monkeypatchable
# constant for tests.
CONFIDENCE_THRESHOLD = DEFAULT_CONFIDENCE_THRESHOLD

# Every format this app's invoices are known to use, tried in order, ISO first.
# A bare numeric date with no month name (e.g. "04-12-2026") is always
# DD-MM-YYYY -- the convention these Indian-GST invoices use throughout --
# never MM-DD-YYYY (prompts/CHANGELOG.md's extraction_v1->v2 entry found and
# fixed exactly this ambiguity against a real model run).
_DATE_FORMATS = ("%Y-%m-%d", "%d %b %Y", "%d %B %Y", "%b %d %Y", "%B %d %Y", "%d-%m-%Y", "%d/%m/%Y")
# RapidOCR on IN1.png reads "Aug" as "Avg". Mapped only when the rest of
# the token is a day-month-year date this parser already understands.
_OCR_MONTH_ALIASES = {"avg": "Aug", "auq": "Aug"}


def parse_flexible_date(value: str) -> datetime:
    """Parses a date string in any of this app's known formats. Shared by
    InvoiceFields' own normalization (below) and eval_prompts.py's scoring, so
    the two never drift onto different rules. Raises ValueError if nothing matches."""
    candidate = value.strip()
    parts = candidate.replace(",", " ").split()
    if len(parts) >= 3 and parts[0].lower() in _OCR_MONTH_ALIASES:
        candidate = " ".join([_OCR_MONTH_ALIASES[parts[0].lower()], *parts[1:]])
    elif len(parts) >= 3 and parts[1].lower() in _OCR_MONTH_ALIASES:
        candidate = " ".join([parts[0], _OCR_MONTH_ALIASES[parts[1].lower()], *parts[2:]])
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(candidate, fmt)
        except ValueError:
            continue
    raise ValueError(f"Unrecognized date format: {value!r}")


class InvoiceFields(BaseModel):
    """The 7 required extracted fields. Single source of truth: every other
    module (golden_set.py's ground truth, eval_prompts.py's scoring categories)
    derives its field list from this schema, never a hand-copied list (D2).

    tax_rate is nullable: a real invoice sometimes states no tax/GST rate at
    all, and the extraction prompt is told to return null rather than guess a
    plausible-looking one (a local model observed inventing 18% — India's
    common GST rate — when no rate was present in the source text at all;
    verified by hand against the live model, prompts/CHANGELOG.md's
    extraction_v2->v3 entry). extract_with_routing (below) treats a null
    tax_rate on an otherwise-successful extraction as incomplete and routes it
    to manual_entry rather than letting a guessed number reach three_way_match."""

    vendor: str
    invoice_number: str
    invoice_date: str
    po_reference: str
    quantity: int
    unit_price: float
    tax_rate: float | None = None

    @field_validator("po_reference")
    @classmethod
    def _normalize_absent_po_reference(cls, value: str) -> str:
        """Real invoices often cite no PO at all; the v3 prompt asks for "" in
        that case, but a local model observed complying with that wording on
        one invoice and reverting to a prose placeholder ("Not provided") on
        another, same prompt, same run. Rather than depend on wording
        compliance, treat every common "nothing here" phrase as the same
        signal the rest of the app already expects: an empty string, which
        three_way_match's PO lookup already treats as "missing" either way --
        this only makes the stored/displayed value consistent."""
        if value.strip().lower() in {"not provided", "n/a", "na", "none", "none stated", "not stated", "not specified", "unknown"}:
            return ""
        return value.strip()

    @field_validator("invoice_date")
    @classmethod
    def _normalize_invoice_date(cls, value: str) -> str:
        """Canonicalizes to YYYY-MM-DD regardless of which of parse_flexible_date's
        formats the model actually returned -- observed by hand to vary between
        calls even with the prompt's explicit YYYY-MM-DD instruction (one real
        invoice came back correctly normalized, another did not, same prompt).
        An unparseable value raises here, which pydantic turns into a
        ValidationError -- already routed to manual_entry like any other parse
        failure, so no new error-handling path is needed for this."""
        return parse_flexible_date(value).strftime("%Y-%m-%d")

    @field_validator("unit_price")
    @classmethod
    def _round_unit_price(cls, value: float) -> float:
        """A multi-line-item invoice has no single real unit price -- the
        extraction prompt asks the model to blend one (total amount / total
        quantity) and a local model run returned it unrounded to 14 decimal
        places. Currency has no more than 2 decimal places; this is the floor
        under the prompt's own rounding instruction, not a replacement for it."""
        return round(value, 2)

    @field_validator("tax_rate")
    @classmethod
    def _round_tax_rate(cls, value: float | None) -> float | None:
        return round(value, 2) if value is not None else None


REQUIRED_FIELDS: frozenset[str] = frozenset(InvoiceFields.model_fields.keys())


def invoice_is_complete(fields: InvoiceFields) -> bool:
    """False when a field came back null even though extraction otherwise
    succeeded (currently: tax_rate — see InvoiceFields' docstring). Shared by
    extract_with_routing below (the golden-case/seed path) and
    ingestion/document_types.py's DOCUMENT_TYPES registry (the real
    /documents/submit upload path), so an incomplete invoice is caught before
    it reaches three_way_match no matter which path it came in through."""
    return fields.tax_rate is not None


class ExtractionError(IngestionError):
    """Raised when the LLM's response can't be parsed into InvoiceFields —
    malformed JSON, missing fields, or wrong types. Caught by extract_with_routing
    and treated as confidence 0 (routed to manual_entry), never propagated."""


EXTRACTION_SYSTEM_PROMPT = load_prompt("extraction_v4")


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
    routed_to: Literal["match", "manual_entry"]
    fields: InvoiceFields | None
    confidence: dict[str, float]
    reason: Literal[
        "low_confidence",
        "parse_exception",
        "confidence_unavailable",
        "incomplete_extraction",
    ] | None = None


def extract_with_routing(
    raw_text: str,
    llm: LLMClient,
    confidence: dict[str, float] | None,
) -> RoutingResult:
    """Implements the Unreadable-scan routing rule: a caught extraction exception
    (hard parse failure or provider outage) is treated as equivalent to confidence
    0 and routed to manual_entry, exactly like a genuinely low-confidence scan —
    this function must never raise. Thin wrapper over the shared
    document_ingestion.ingest_with_routing: translates its generic "ready"/
    "unverified" status into this module's "match"/"manual_entry" vocabulary,
    passing its reason through unchanged ("low_confidence" | "parse_exception" |
    "confidence_unavailable") rather than collapsing the latter two into one
    string, so a caller can no longer mistake "Docling never scored this
    format" for "the model's response didn't parse"."""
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
        return RoutingResult(
            routed_to="manual_entry", fields=result.fields, confidence=result.confidence, reason=result.reason
        )
    if result.fields is not None and not invoice_is_complete(result.fields):
        # Extraction succeeded and confidence was fine, but a required field
        # came back null (see invoice_is_complete). Too incomplete to hand to
        # three_way_match, which assumes every required field is present.
        return RoutingResult(
            routed_to="manual_entry",
            fields=result.fields,
            confidence=result.confidence,
            reason="incomplete_extraction",
        )
    return RoutingResult(routed_to="match", fields=result.fields, confidence=result.confidence)
