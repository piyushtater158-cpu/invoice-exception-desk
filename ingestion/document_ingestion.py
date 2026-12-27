"""Shared ingestion pipeline: LLM parses raw document text into a structured
schema; a confidence dict decides whether the result is trustworthy enough
to use automatically. Real /documents uploads pass Docling's document-level
score; the 15-invoice golden set still uses simulated per-field values.

Extracted from extraction.py's invoice-specific extract->confidence->route logic
(D5 / Approach C2 in the design doc) so purchase orders and goods receipts get
the same rigor invoices already had, through one implementation instead of
three near-duplicate copies — the exact "two ways to do one task" anti-pattern
this project's own Section 1/D2 review already caught and fixed once, for
storage.py's JSON ownership. extraction.py retrofits onto this module; it does
not duplicate it.

Generic status/reason vocabulary ("ready"/"unverified", "low_confidence"/
"parse_exception") stays document-type-agnostic here — callers translate it
into their own domain vocabulary (e.g. extraction.py's "match"/"manual_entry").
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ValidationError

from llm.json_response import parse_json_object
from llm.llm_client import LLMCallError, LLMClient

DEFAULT_CONFIDENCE_THRESHOLD = 0.5


def average_confidence(confidence: dict[str, float]) -> float:
    """The one place this average is computed -- core/match.py (checking a
    PO/GRN's own ingestion confidence) and core/pipeline.py (an unreadable-scan
    citation's OCR confidence) both call this instead of each re-deriving it.
    An empty dict is unlikely in practice (required_fields is never empty) but
    is guarded here rather than left to raise, so every caller gets the same
    answer for that edge case too."""
    if not confidence:
        return 0.0
    values = list(confidence.values())
    if any(math.isnan(v) for v in values):
        return 0.0
    return sum(values) / len(values)


class IngestionError(Exception):
    """Raised when an LLM response can't be parsed into the given schema —
    malformed JSON, missing fields, or wrong types. Callers that want graceful
    degradation should use ingest_with_routing instead of calling ingest_fields
    directly. Document-type-specific errors (e.g. extraction.py's ExtractionError)
    subclass this so existing `except <SpecificError>` call sites keep working
    unchanged after a retrofit onto this shared module."""


@dataclass
class IngestionResult:
    status: Literal["ready", "unverified"]
    fields: BaseModel | None
    confidence: dict[str, float]
    reason: Literal[
        "low_confidence",
        "parse_exception",
        "confidence_unavailable",
        "incomplete_extraction",
        "inconsistent_extraction",
    ] | None = None


def ingest_fields(raw_text: str, llm: LLMClient, schema: type[BaseModel], system_prompt: str) -> BaseModel:
    """Call the LLM once and parse its response into `schema`. Raises
    IngestionError on any parse/validation failure — callers that want graceful
    degradation should use ingest_with_routing instead of calling this directly."""
    response = llm.complete(system=system_prompt, user=raw_text, json_schema=schema.model_json_schema())
    try:
        data = parse_json_object(response)
    except (ValueError, TypeError) as e:
        raise IngestionError(f"LLM response was not valid JSON: {e}") from e
    try:
        return schema.model_validate(data)
    except ValidationError as e:
        raise IngestionError(f"LLM response missing/invalid required fields: {e}") from e


def ingest_with_routing(
    raw_text: str,
    llm: LLMClient,
    schema: type[BaseModel],
    system_prompt: str,
    confidence: dict[str, float] | None,
    required_fields: frozenset[str],
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    confidence_unavailable: bool = False,
) -> IngestionResult:
    """A caught parse/validation exception (hard failure or provider outage) is
    treated as equivalent to confidence 0 and routed to "unverified", exactly
    like a genuinely low-confidence document — this function must never raise.

    confidence_unavailable=True means the caller's confidence source (e.g.
    Docling, for a non-PDF/image format that its SimplePipeline never scores)
    reported NaN/nothing, not a low number. This is NOT the same as a low
    confidence dict: `average < threshold` is False for an all-NaN-derived
    dict that got coerced to a number, which would silently default to
    "ready" — exactly the failure mode this flag exists to prevent. When set,
    the LLM still runs (so the caller can show what was extracted), but the
    result is always forced to "unverified", never "ready"."""
    resolved_confidence = confidence if confidence is not None else {f: 1.0 for f in required_fields}

    try:
        fields = ingest_fields(raw_text, llm, schema, system_prompt)
    except (IngestionError, LLMCallError):
        return IngestionResult(status="unverified", fields=None, confidence=resolved_confidence, reason="parse_exception")

    if confidence_unavailable:
        return IngestionResult(status="unverified", fields=fields, confidence=resolved_confidence, reason="confidence_unavailable")

    # Real uploads carry one document-level score (`{"document": 0.84}`), not
    # per-field keys. Only fill missing required fields with 0 when the dict
    # is actually a per-field map; otherwise a ready upload would score 0.
    if any(field in resolved_confidence for field in required_fields):
        scored = {field: resolved_confidence.get(field, 0.0) for field in required_fields}
    else:
        scored = resolved_confidence
    if average_confidence(scored) < threshold:
        return IngestionResult(status="unverified", fields=fields, confidence=resolved_confidence, reason="low_confidence")

    return IngestionResult(status="ready", fields=fields, confidence=resolved_confidence)
