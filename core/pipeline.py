"""Orchestration: GoldenCase -> extract_with_routing -> three_way_match ->
explain_exception -> a stored invoice record. This is the glue app.py's startup
hook calls; kept separate from app.py so it's testable without spinning up
FastAPI's TestClient for every case.

Implements the full STATE_MACHINES.md #1 transition for one invoice: extracted
-> (manual_entry | clean | flagged[+explained]).
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from core.explainer import explain_exception
from core.extraction import extract_with_routing
from core.match import three_way_match, PurchaseOrder, GoodsReceipt
from core.storage import Storage, AuditLogEntry
from evaluation.eval_prompts import judge_explanation_quality, score_explanation_quality, JudgeError
from evaluation.golden_set import GoldenCase, load_seed_audit_log, load_purchase_orders, load_goods_receipts


def process_invoice(
    case: GoldenCase,
    llm,
    pos: dict[str, PurchaseOrder],
    grns: dict[str, GoodsReceipt],
    storage: Storage,
) -> dict:
    routing = extract_with_routing(case.raw_text, llm=llm, confidence=case.simulated_confidence)

    if routing.routed_to == "manual_entry":
        if routing.reason == "low_confidence":
            avg_confidence = sum(routing.confidence.values()) / len(routing.confidence) if routing.confidence else 0.0
            source_ref = f"Scanned PDF, page {case.source_page or 1} (OCR confidence {avg_confidence:.2f} avg)"
        else:
            source_ref = "Extraction failed — no readable source"
        record = {
            "id": case.id,
            "vendor": case.expected.vendor,  # case already has the ground-truth
            "invoice_number": case.expected.invoice_number,  # label even when extraction failed
            "status": "manual_entry",
            "exception_type": "unreadable_scan" if routing.reason == "low_confidence" else None,
            "detail": "Extraction confidence below threshold" if routing.reason == "low_confidence" else "Extraction raised an exception",
            "explanation": None,
            "explanation_source": None,
            "explanation_quality_score": None,
            "source_ref": source_ref,
            "confidence": routing.confidence,
            "fields": routing.fields.model_dump() if routing.fields else None,
        }
        storage.append_audit_log(AuditLogEntry(vendor=record["vendor"], invoice_number=record["invoice_number"], event="manual_entry", detail=case.id))
        return record

    fields = routing.fields
    po = pos.get(fields.po_reference)
    grn = grns.get(fields.po_reference)
    match_result = three_way_match(fields, po=po, grn=grn, storage=storage)

    record = {
        "id": case.id,
        "vendor": fields.vendor,
        "invoice_number": fields.invoice_number,
        "status": match_result.status,
        "exception_type": match_result.exception_type.value if match_result.exception_type else None,
        "detail": match_result.detail,
        "explanation": None,
        "explanation_source": None,
        "explanation_quality_score": None,
        "source_ref": match_result.source_ref,
        "confidence": routing.confidence,
        "fields": fields.model_dump(),
    }

    if match_result.status == "flagged":
        explanation = explain_exception(match_result, fields, llm=llm)
        record["explanation"] = explanation.note
        record["explanation_source"] = "fixture" if getattr(llm, "is_fixture", False) else "llm"

        # Judge the real explanation against the rubric — skipped in fixture
        # mode (nothing real to judge, and FixtureLLMClient has no response
        # registered for the judge's prompt anyway) and skipped if the
        # explainer call itself already failed (nothing was generated to grade).
        if explanation.success and not getattr(llm, "is_fixture", False):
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


def build_fixture_responses(cases: list[GoldenCase]) -> dict[str, str]:
    """Builds the exact-match prompt->response table FixtureLLMClient needs to
    run the real pipeline offline. One extraction response per case; one
    explainer response per flagged/manual-entry-eligible case, computed by
    actually running match.py (deterministic, no LLM) against a throwaway
    storage seeded the same way the real run will be."""
    responses: dict[str, str] = {}

    throwaway = Storage(invoices_path=_tmp_path("invoices"), audit_log_path=_tmp_path("audit_log"))
    throwaway.seed(invoices=[], audit_log=[e.model_dump() for e in load_seed_audit_log()])

    pos = {po.po_number: po for po in load_purchase_orders()}
    grns = {grn.po_number: grn for grn in load_goods_receipts()}

    for case in cases:
        responses[case.raw_text] = json.dumps(case.expected.model_dump())

        if case.exception_type.value == "unreadable_scan":
            continue  # never reaches match.py/explainer.py — routed to manual_entry first

        match_result = three_way_match(case.expected, po=pos.get(case.expected.po_reference), grn=grns.get(case.expected.po_reference), storage=throwaway)
        if match_result.status == "flagged":
            explainer_prompt = (
                f"Exception type: {match_result.exception_type.value}\n"
                f"Detail: {match_result.detail}\n"
                f"Source reference: {match_result.source_ref}\n"
                f"Invoice fields: {case.expected.model_dump_json()}"
            )
            responses[explainer_prompt] = (
                f"This invoice was flagged for {match_result.exception_type.value.replace('_', ' ')}. "
                f"{match_result.detail} Suggested action: route to an accountant for review. "
                f"(fixture-mode note — not LLM-generated)"
            )

    return responses


def _tmp_path(name: str) -> Path:
    return Path(tempfile.mkdtemp()) / f"{name}.json"
