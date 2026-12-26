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

from dataclasses import dataclass
from typing import Callable

from pydantic import BaseModel

from core.explainer import explain_exception
from core.extraction import EXTRACTION_SYSTEM_PROMPT, REQUIRED_FIELDS as INVOICE_REQUIRED_FIELDS, InvoiceFields
from core.match import GoodsReceipt, PurchaseOrder, three_way_match
from core.storage import AuditLogEntry
from ingestion.document_ingestion import ingest_with_routing
from ingestion.ingestion_demo import (
    GRN_REQUIRED_FIELDS,
    GRN_SYSTEM_PROMPT,
    PO_REQUIRED_FIELDS,
    PO_SYSTEM_PROMPT,
)


def _merge_po(fields: PurchaseOrder, app_state) -> dict:
    app_state.pos[fields.po_number] = fields
    return {"merged": True, "detail": f"Added to the live PO feed as {fields.po_number}."}


def _merge_grn(fields: GoodsReceipt, app_state) -> dict:
    app_state.grns[fields.po_number] = fields
    return {"merged": True, "detail": f"Added to the live GRN feed for PO {fields.po_number}."}


def _merge_invoice(fields: InvoiceFields, app_state, llm) -> dict:
    po = app_state.pos.get(fields.po_reference)
    grn = app_state.grns.get(fields.po_reference)
    match_result = three_way_match(fields, po=po, grn=grn, storage=app_state.storage)

    record = {
        "id": f"submitted-{fields.invoice_number}",
        "vendor": fields.vendor,
        "invoice_number": fields.invoice_number,
        "status": match_result.status,
        "exception_type": match_result.exception_type.value if match_result.exception_type else None,
        "detail": match_result.detail,
        "explanation": None,
        "explanation_source": None,
        "explanation_quality_score": None,
        "source_ref": match_result.source_ref,
        "confidence": {},
        "fields": fields.model_dump(),
    }
    if match_result.status == "flagged":
        explanation = explain_exception(match_result, fields, llm=llm)
        record["explanation"] = explanation.note
        record["explanation_source"] = "fixture" if getattr(llm, "is_fixture", False) else "llm"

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


DOCUMENT_TYPES: dict[str, DocumentTypeConfig] = {
    "invoice": DocumentTypeConfig(
        schema=InvoiceFields,
        system_prompt=EXTRACTION_SYSTEM_PROMPT,
        required_fields=INVOICE_REQUIRED_FIELDS,
        merge_fn=_merge_invoice,
        needs_llm_for_merge=True,
    ),
    "po": DocumentTypeConfig(
        schema=PurchaseOrder,
        system_prompt=PO_SYSTEM_PROMPT,
        required_fields=PO_REQUIRED_FIELDS,
        merge_fn=_merge_po,
    ),
    "grn": DocumentTypeConfig(
        schema=GoodsReceipt,
        system_prompt=GRN_SYSTEM_PROMPT,
        required_fields=GRN_REQUIRED_FIELDS,
        merge_fn=_merge_grn,
    ),
}


def ingest_and_merge(
    doc_type: str,
    raw_text: str,
    llm,
    confidence: dict[str, float],
    app_state,
    confidence_unavailable: bool = False,
) -> dict:
    """Ingests raw_text (already Docling-converted by the caller) as doc_type,
    and merges a "ready" result into live state. Returns a display-ready
    record for the /documents page: status, reason, confidence, fields, and
    whether/how it merged.

    confidence_unavailable forces "unverified" regardless of `confidence` --
    see ingest_with_routing's docstring. Passed through, not defaulted here,
    so a caller that measured nothing (e.g. a non-PDF/image upload) can't
    accidentally merge on a fabricated number."""
    config = DOCUMENT_TYPES[doc_type]
    result = ingest_with_routing(
        raw_text,
        llm,
        config.schema,
        config.system_prompt,
        confidence,
        required_fields=config.required_fields,
        confidence_unavailable=confidence_unavailable,
    )

    record = {
        "doc_type": doc_type,
        "status": result.status,
        "reason": result.reason,
        "confidence": result.confidence,
        "fields": result.fields.model_dump(exclude={"confidence"}) if result.fields else None,
        "merged": False,
    }

    if result.status == "ready":
        # Stamp the ingestion confidence onto the merged model itself, not
        # just the display record above -- otherwise it never reaches
        # match.py's PO_UNVERIFIED/GRN_UNVERIFIED gate (match.py:111,122),
        # which reads PurchaseOrder.confidence/GoodsReceipt.confidence, not
        # this function's local `result.confidence`. Without this, a PO/GRN
        # that merely cleared ingest_with_routing's threshold is stored with
        # confidence=None -- "fully trusted (D5)" -- regardless of how it
        # actually scored, and the gate can never fire for a real upload.
        # Only applies to schemas that have a confidence field (PO/GRN);
        # InvoiceFields has none, so this is a no-op for invoices.
        fields_to_merge = result.fields
        if "confidence" in type(result.fields).model_fields:
            fields_to_merge = result.fields.model_copy(update={"confidence": result.confidence})
        merge_kwargs = {"llm": llm} if config.needs_llm_for_merge else {}
        merge_info = config.merge_fn(fields_to_merge, app_state, **merge_kwargs)
        record.update(merge_info)

    return record
