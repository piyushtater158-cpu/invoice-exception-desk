"""Document-type registry (Approach C, design doc Document Intake section):
doc_type -> how to ingest it and what to do with a "ready" result. Adding a
real 4th document type later is a new DOCUMENT_TYPES entry, not new route
logic in app.py or a new if/elif branch.

A "ready" result really merges into live state (po/grn lookup dicts, or the
real invoice queue via three_way_match) -- an accepted extension of this
app's no-auth posture (D3): the user explicitly chose this over a sandboxed
demo-only page. An "unverified" result never touches live state.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel

from core.explainer import explain_exception
from core.extraction import EXTRACTION_SYSTEM_PROMPT, InvoiceFields, invoice_is_complete
from core.extraction import REQUIRED_FIELDS as INVOICE_REQUIRED_FIELDS
from core.match import GoodsReceipt, PurchaseOrder, three_way_match
from core.pipeline import build_invoice_record
from core.storage import AuditLogEntry
from ingestion.document_ingestion import ingest_with_routing
from ingestion.ingestion_demo import PO_GRN_SCHEMAS
from ingestion.toolkit_output import apply_doc_type, extraction_user_payload, finalize_extraction


def _merge_po(fields: PurchaseOrder, app_state) -> dict:
    app_state.pos[fields.po_number] = fields
    return {"merged": True, "detail": f"Added to the live PO feed as {fields.po_number}."}


def _merge_grn(fields: GoodsReceipt, app_state) -> dict:
    existing = app_state.grns.get(fields.po_number)
    seen = getattr(app_state, "seen_grns", None)
    if seen is None:
        seen = app_state.seen_grns = set()
    if existing is not None:
        seen.add((fields.po_number, existing.grn_number))
    key = (fields.po_number, fields.grn_number)
    if key in seen:
        return {
            "merged": False,
            "detail": f"Not merged: goods receipt {fields.grn_number} is already on file for PO {fields.po_number}.",
        }
    seen.add(key)
    if existing is not None:
        merged = existing.model_copy(
            update={"quantity_received": existing.quantity_received + fields.quantity_received}
        )
        app_state.grns[fields.po_number] = merged
        return {
            "merged": True,
            "detail": (
                f"Added {fields.quantity_received} units from {fields.grn_number} to the live GRN "
                f"feed for PO {fields.po_number} (now {merged.quantity_received} received)."
            ),
        }
    app_state.grns[fields.po_number] = fields
    return {"merged": True, "detail": f"Added to the live GRN feed for PO {fields.po_number}."}


def _submitted_invoice_id(fields: InvoiceFields, storage) -> str:
    # The id is a URL path segment (/invoice/{id}), so keep it URL-safe.
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", f"{fields.vendor}-{fields.invoice_number}").strip("-")
    base = f"submitted-{slug}"
    record_id = base
    suffix = 2
    while storage.get_invoice(record_id) is not None:
        record_id = f"{base}-{suffix}"
        suffix += 1
    return record_id


def _merge_invoice(fields: InvoiceFields, app_state, llm, confidence: dict[str, float] | None = None) -> dict:
    po = app_state.pos.get(fields.po_reference)
    grn = app_state.grns.get(fields.po_reference)
    match_result = three_way_match(fields, po=po, grn=grn, storage=app_state.storage)

    record = build_invoice_record(
        record_id=_submitted_invoice_id(fields, app_state.storage),
        vendor=fields.vendor,
        invoice_number=fields.invoice_number,
        status=match_result.status,
        exception_type=match_result.exception_type,
        detail=match_result.detail,
        source_ref=match_result.source_ref,
        confidence=confidence or {},
        fields=fields.model_dump(),
    )
    if match_result.status == "flagged":
        explanation = explain_exception(match_result, fields, llm=llm)
        record["explanation"] = explanation.note
        record["explanation_source"] = "fixture" if llm.is_fixture else "llm"

    app_state.storage.append_audit_log(
        AuditLogEntry(vendor=fields.vendor, invoice_number=fields.invoice_number, event=match_result.status, detail=record["id"])
    )
    app_state.storage.add_invoice(record)
    return {"merged": True, "detail": f"Added to the live queue, status: {match_result.status}.", "match_status": match_result.status}


@dataclass
class DocumentTypeConfig:
    schema: type[BaseModel]
    system_prompt: str
    required_fields: frozenset[str]
    merge_fn: Callable[..., dict]
    needs_llm_for_merge: bool = False
    # True means every required field is actually usable, not just present and
    # type-valid -- the hook that catches a nullable field like InvoiceFields.
    # tax_rate coming back None. Defaults to "always complete": PO/GRN have no
    # nullable fields today, so there is nothing for them to check.
    is_complete: Callable[[BaseModel], bool] = lambda fields: True


DOCUMENT_TYPES: dict[str, DocumentTypeConfig] = {
    "invoice": DocumentTypeConfig(
        schema=InvoiceFields,
        system_prompt=EXTRACTION_SYSTEM_PROMPT,
        required_fields=INVOICE_REQUIRED_FIELDS,
        merge_fn=_merge_invoice,
        needs_llm_for_merge=True,
        is_complete=invoice_is_complete,
    ),
    "po": DocumentTypeConfig(*PO_GRN_SCHEMAS["po"], merge_fn=_merge_po),
    "grn": DocumentTypeConfig(*PO_GRN_SCHEMAS["grn"], merge_fn=_merge_grn),
}


def extract_and_route(
    doc_type: str,
    raw_text: str,
    llm,
    confidence: dict[str, float],
    confidence_unavailable: bool = False,
    toolkit: dict | None = None,
) -> dict:
    """Shared extract -> overlay -> route path for a real upload and the
    ingestion eval. Golden/demo callers omit toolkit and keep passing
    fixture raw_text, so the 15-invoice seed and demo fixtures stay put."""
    config = DOCUMENT_TYPES[doc_type]
    toolkit = apply_doc_type(toolkit, doc_type) if toolkit else None
    payload = extraction_user_payload(raw_text, toolkit)
    result = ingest_with_routing(
        payload,
        llm,
        config.schema,
        config.system_prompt,
        confidence,
        required_fields=config.required_fields,
        confidence_unavailable=confidence_unavailable,
    )

    fields = result.fields
    issues: list[str] = []
    if fields is not None:
        fields, issues = finalize_extraction(doc_type, fields, toolkit)

    # Priority: parse/confidence gates from ingest_with_routing, then a
    # missing required field, then a consistency/role failure. IN1 stays
    # incomplete_extraction (no tax rate) even if a role issue is also
    # present after sanitize.
    status = result.status
    reason = result.reason
    if status == "ready" and fields is not None and not config.is_complete(fields):
        status = "unverified"
        reason = "incomplete_extraction"
    elif status == "ready" and issues:
        status = "unverified"
        reason = "inconsistent_extraction"

    return {
        "status": status,
        "reason": reason,
        "confidence": result.confidence,
        "fields": fields,
        "toolkit": toolkit,
        "consistency_issues": issues,
    }


def ingest_and_merge(
    doc_type: str,
    raw_text: str,
    llm,
    confidence: dict[str, float],
    app_state,
    confidence_unavailable: bool = False,
    toolkit: dict | None = None,
) -> dict:
    """Ingests raw_text (already Docling-converted by the caller) as doc_type,
    and merges a "ready" result into live state. Returns a display-ready
    record for the /documents page: status, reason, confidence, fields, and
    whether/how it merged.

    confidence_unavailable forces "unverified" regardless of `confidence` --
    see ingest_with_routing's docstring. Passed through, not defaulted here,
    so a caller that measured nothing (e.g. a non-PDF/image upload) can't
    accidentally merge on a fabricated number."""
    routed = extract_and_route(
        doc_type,
        raw_text,
        llm,
        confidence,
        confidence_unavailable=confidence_unavailable,
        toolkit=toolkit,
    )
    status = routed["status"]
    reason = routed["reason"]
    fields = routed["fields"]
    toolkit = routed["toolkit"]

    record = {
        "doc_type": doc_type,
        "status": status,
        "reason": reason,
        "confidence": routed["confidence"],
        "fields": fields.model_dump(exclude={"confidence"}) if fields else None,
        "merged": False,
        "toolkit": toolkit,
        "consistency_issues": routed["consistency_issues"],
    }

    if status == "ready":
        # Stamp the ingestion confidence onto the merged model itself, not
        # just the display record above -- otherwise it never reaches
        # match.py's check_po_unverified/check_grn_unverified, which read
        # PurchaseOrder.confidence/GoodsReceipt.confidence, not this
        # function's local `result.confidence`. Without this, a PO/GRN that
        # merely cleared ingest_with_routing's threshold is stored with
        # confidence=None -- "fully trusted (D5)" -- regardless of how it
        # actually scored, and the gate can never fire for a real upload.
        # Only applies to schemas that have a confidence field (PO/GRN);
        # InvoiceFields has none, so this is a no-op for invoices.
        fields_to_merge = fields
        if "confidence" in type(fields).model_fields:
            fields_to_merge = fields.model_copy(update={"confidence": routed["confidence"]})
        merge_kwargs = {"llm": llm, "confidence": routed["confidence"]} if DOCUMENT_TYPES[doc_type].needs_llm_for_merge else {}
        merge_info = DOCUMENT_TYPES[doc_type].merge_fn(fields_to_merge, app_state, **merge_kwargs)
        record.update(merge_info)

    return record
