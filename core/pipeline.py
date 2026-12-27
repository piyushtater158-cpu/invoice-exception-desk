"""Orchestration: GoldenCase -> extract_with_routing -> three_way_match ->
explain_exception -> a stored invoice record. This is the glue app.py's
_build_app() calls on live seed; kept separate from app.py so it's testable
without spinning up FastAPI's TestClient for every case.

Implements the full STATE_MACHINES.md #1 transition for one invoice: extracted
-> (manual_entry | clean | flagged[+explained]).
"""
from __future__ import annotations

import json
import tempfile
from collections.abc import Callable
from pathlib import Path

from core.explainer import build_explainer_prompt, explain_exception
from core.extraction import RoutingResult, extract_with_routing
from core.match import ExceptionType, GoodsReceipt, PurchaseOrder, three_way_match
from core.storage import AuditLogEntry, Storage
from evaluation.eval_prompts import JudgeError, judge_explanation_quality, score_explanation_quality
from evaluation.golden_set import GoldenCase, load_goods_receipts, load_purchase_orders, load_seed_audit_log
from ingestion.document_ingestion import average_confidence


def build_invoice_record(
    *,
    record_id: str,
    vendor: str,
    invoice_number: str,
    status: str,
    exception_type: ExceptionType | None,
    detail: str,
    source_ref: str,
    confidence: dict[str, float],
    fields: dict | None,
) -> dict:
    """The invoice record's one shape, built in exactly one place. Every
    consumer (app.py, templates/*.html, storage.py) relies on this exact key
    set; explanation/explanation_source/explanation_quality_score start None
    and are filled in by the caller only for a flagged match."""
    return {
        "id": record_id,
        "vendor": vendor,
        "invoice_number": invoice_number,
        "status": status,
        "exception_type": exception_type.value if exception_type else None,
        "detail": detail,
        "explanation": None,
        "explanation_source": None,
        "explanation_quality_score": None,
        "source_ref": source_ref,
        "confidence": confidence,
        "fields": fields,
    }


def _scanned_page_ref(case: GoldenCase, suffix: str) -> str:
    return f"Scanned PDF, page {case.source_page or 1} ({suffix})"


# One row per RoutingResult.reason this module ever receives for a
# manual_entry invoice: (exception_type, detail, source_ref builder). A new
# reason is one row here, not a new if/elif alongside the existing ones.
_ManualEntryRow = tuple[ExceptionType | None, str, Callable[[GoldenCase, RoutingResult], str]]
_MANUAL_ENTRY_REASONS: dict[str, _ManualEntryRow] = {
    "low_confidence": (
        ExceptionType.UNREADABLE_SCAN,
        "Extraction confidence below threshold",
        lambda case, routing: _scanned_page_ref(case, f"OCR confidence {average_confidence(routing.confidence):.2f} avg"),
    ),
    "confidence_unavailable": (
        ExceptionType.UNREADABLE_SCAN,
        "Docling could not measure confidence for this document format",
        lambda case, routing: _scanned_page_ref(case, "confidence unavailable"),
    ),
    "incomplete_extraction": (
        ExceptionType.INCOMPLETE_EXTRACTION,
        "A required field was not stated anywhere in the source document",
        lambda case, routing: "Source document — a required field (e.g. tax rate) was never stated",
    ),
    "parse_exception": (
        ExceptionType.UNREADABLE_SCAN,
        "Extraction could not parse a usable invoice from this document",
        lambda case, routing: _scanned_page_ref(
            case,
            f"OCR confidence {average_confidence(routing.confidence):.2f} avg"
            if routing.confidence
            else "parse failed",
        ),
    ),
}
# Any future reason this table doesn't name.
_DEFAULT_MANUAL_ENTRY_ROW = (None, "Extraction raised an exception", lambda case, routing: "Extraction failed — no readable source")


def process_invoice(
    case: GoldenCase,
    llm,
    pos: dict[str, PurchaseOrder],
    grns: dict[str, GoodsReceipt],
    storage: Storage,
) -> dict:
    routing = extract_with_routing(case.raw_text, llm=llm, confidence=case.simulated_confidence)

    if routing.routed_to == "manual_entry":
        exception_type, detail, build_source_ref = _MANUAL_ENTRY_REASONS.get(routing.reason, _DEFAULT_MANUAL_ENTRY_ROW)
        # case already has the ground-truth vendor/invoice_number, used as a
        # label even when extraction failed to produce them itself.
        record = build_invoice_record(
            record_id=case.id,
            vendor=case.expected.vendor,
            invoice_number=case.expected.invoice_number,
            status="manual_entry",
            exception_type=exception_type,
            detail=detail,
            source_ref=build_source_ref(case, routing),
            confidence=routing.confidence,
            fields=routing.fields.model_dump() if routing.fields else None,
        )
        storage.append_audit_log(AuditLogEntry(vendor=record["vendor"], invoice_number=record["invoice_number"], event="manual_entry", detail=case.id))
        return record

    fields = routing.fields
    po = pos.get(fields.po_reference)
    grn = grns.get(fields.po_reference)
    match_result = three_way_match(fields, po=po, grn=grn, storage=storage)

    record = build_invoice_record(
        record_id=case.id,
        vendor=fields.vendor,
        invoice_number=fields.invoice_number,
        status=match_result.status,
        exception_type=match_result.exception_type,
        detail=match_result.detail,
        source_ref=match_result.source_ref,
        confidence=routing.confidence,
        fields=fields.model_dump(),
    )

    if match_result.status == "flagged":
        explanation = explain_exception(match_result, fields, llm=llm)
        record["explanation"] = explanation.note
        record["explanation_source"] = "fixture" if llm.is_fixture else "llm"

        # Judge the real explanation against the rubric — skipped in fixture
        # mode (nothing real to judge, and FixtureLLMClient has no response
        # registered for the judge's prompt anyway) and skipped if the
        # explainer call itself already failed (nothing was generated to grade).
        if explanation.success and not llm.is_fixture:
            try:
                rubric = judge_explanation_quality(explanation.note, match_result.detail, llm=llm, source_ref=match_result.source_ref)
                record["explanation_quality_score"] = score_explanation_quality(rubric)
            except JudgeError:
                record["explanation_quality_score"] = None

    storage.append_audit_log(AuditLogEntry(vendor=fields.vendor, invoice_number=fields.invoice_number, event=match_result.status, detail=case.id))
    return record


def seed_all(
    cases: list[GoldenCase],
    llm,
    pos: dict[str, PurchaseOrder],
    grns: dict[str, GoodsReceipt],
    storage: Storage,
) -> None:
    """Processes every case in order (sequential — STATE_MACHINES.md #4) and
    stores each resulting record. storage must already be seeded (audit log
    history) before this runs."""
    for case in cases:
        record = process_invoice(case, llm=llm, pos=pos, grns=grns, storage=storage)
        storage.add_invoice(record)


def build_throwaway_storage() -> Storage:
    """A disposable Storage seeded with the real audit log history but no
    invoices -- for running three_way_match's duplicate-invoice check against
    (fixture-response generation here, and the model-sweep CLI's per-model
    scoring loop in evaluation/eval_local.py) without touching the live
    invoices.json/audit_log.json files. One temp directory, cleaned up by the
    OS's normal temp-file lifecycle like every other tempfile.mkdtemp() use in
    this codebase -- not held open past this function's caller's own scope."""
    tmp = tempfile.TemporaryDirectory()
    tmp_dir = Path(tmp.name)
    storage = Storage(invoices_path=tmp_dir / "invoices.json", audit_log_path=tmp_dir / "audit_log.json")
    storage.seed(invoices=[], audit_log=[e.model_dump() for e in load_seed_audit_log()])
    storage._tmpdir = tmp  # keep the directory alive for as long as this Storage is used
    return storage


def build_fixture_responses(cases: list[GoldenCase]) -> dict[str, str]:
    """Builds the exact-match prompt->response table FixtureLLMClient needs to
    run the real pipeline offline. One extraction response per case; one
    explainer response per flagged/manual-entry-eligible case, computed by
    actually running match.py (deterministic, no LLM) against a throwaway
    storage seeded the same way the real run will be."""
    responses: dict[str, str] = {}

    throwaway = build_throwaway_storage()
    pos = {po.po_number: po for po in load_purchase_orders()}
    grns = {grn.po_number: grn for grn in load_goods_receipts()}

    for case in cases:
        responses[case.raw_text] = json.dumps(case.expected.model_dump())

        if case.exception_type.value == "unreadable_scan":
            continue  # never reaches match.py/explainer.py — routed to manual_entry first

        match_result = three_way_match(case.expected, po=pos.get(case.expected.po_reference), grn=grns.get(case.expected.po_reference), storage=throwaway)
        if match_result.status == "flagged":
            explainer_prompt = build_explainer_prompt(match_result, case.expected)
            responses[explainer_prompt] = (
                f"This invoice was flagged for {match_result.exception_type.value.replace('_', ' ')}. "
                f"{match_result.detail} Suggested action: route to an accountant for review. "
                f"(fixture-mode note — not LLM-generated)"
            )

    return responses
