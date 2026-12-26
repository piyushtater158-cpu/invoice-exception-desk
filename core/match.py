"""Deterministic three-way-match rules (Match Tolerances in the design doc).
Code decides here — never the model. Checks run in a fixed priority order so
that when more than one thing is wrong, the result is deterministic rather than
depending on dict/set iteration order: duplicate -> missing PO -> PO unverified
-> GRN unverified -> price -> quantity -> tax. (The golden set keeps one
exception type per invoice, but real invoices won't always cooperate.)

Implements part of STATE_MACHINES.md #1 (Invoice Lifecycle): the
extracted -> {clean | flagged} transition. The manual_entry branch is decided
upstream in extraction.py and never reaches this module.

PO/GRN confidence (Approach C2 in the design doc): a PurchaseOrder/GoodsReceipt
ingested through document_ingestion.py's shared pipeline carries a confidence
dict, same shape as InvoiceFields'. confidence=None (every CSV-loaded PO/GRN
today) means "fully trusted" — skips the new checks entirely, identical to the
pre-D5 behavior. A low-confidence PO or GRN must never be silently compared
against: it flags as unverified before any price/quantity/tax check runs,
mirroring extraction.py's own "never trust an unverified number" principle.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from pydantic import BaseModel

from core.extraction import InvoiceFields
from core.storage import Storage

PRICE_TOLERANCE_PCT = 0.02  # 2%, either direction
TAX_TOLERANCE_PP = 0.0  # 0 percentage points — any deviation flags
PO_GRN_CONFIDENCE_THRESHOLD = 0.5  # same bar as extraction.py's invoice routing


class ExceptionType(str, Enum):
    """The 6 planted exception types plus the clean/auto-pass case, plus the
    two PO/GRN-ingestion-confidence states added in Approach C2 (D5). Anchors
    the Invoice Lifecycle state machine's 'flagged' branch (STATE_MACHINES.md
    #1). Lives here, not in golden_set.py: the exception taxonomy is match.py's
    domain concept; golden_set.py (fixture loading) depends on it, never the
    other way around."""

    CLEAN = "clean"
    PRICE_MISMATCH = "price_mismatch"
    QUANTITY_MISMATCH = "quantity_mismatch"
    DUPLICATE_INVOICE = "duplicate_invoice"
    MISSING_PO = "missing_po"
    TAX_MISMATCH = "tax_mismatch"
    UNREADABLE_SCAN = "unreadable_scan"
    PO_UNVERIFIED = "po_unverified"
    GRN_UNVERIFIED = "grn_unverified"


class PurchaseOrder(BaseModel):
    po_number: str
    vendor: str
    quantity: int
    unit_price: float
    tax_rate: float
    confidence: dict[str, float] | None = None  # None = fully trusted (D5)


class GoodsReceipt(BaseModel):
    grn_number: str
    po_number: str
    quantity_received: int
    confidence: dict[str, float] | None = None  # None = fully trusted (D5)


@dataclass
class MatchResult:
    status: str  # "clean" | "flagged"
    exception_type: ExceptionType | None
    detail: str
    source_ref: str = ""  # where the detail's figures came from — never a vague
    # "the PO/GRN"; empty for "clean" since no explanation is ever generated to cite it


def _average_confidence(confidence: dict[str, float]) -> float:
    return sum(confidence.values()) / len(confidence)


def three_way_match(
    fields: InvoiceFields,
    po: PurchaseOrder | None,
    grn: GoodsReceipt | None,
    storage: Storage,
) -> MatchResult:
    # 1. Duplicate check — against storage's current state, which includes
    #    anything appended earlier in this same run (sequential processing).
    if storage.has_prior_vendor_invoice_pair(fields.vendor, fields.invoice_number):
        return MatchResult(
            status="flagged",
            exception_type=ExceptionType.DUPLICATE_INVOICE,
            detail=f"{fields.vendor} invoice {fields.invoice_number} already exists in the audit log.",
            source_ref=f"Audit log — {fields.vendor} invoice {fields.invoice_number}",
        )

    # 2. Missing PO — nothing to compare price/quantity/tax against.
    if po is None:
        return MatchResult(
            status="flagged",
            exception_type=ExceptionType.MISSING_PO,
            detail=f"PO {fields.po_reference} not found in the PO feed for vendor {fields.vendor}.",
            source_ref=f"PO feed — {fields.po_reference} not found",
        )

    # 2b. PO itself unverified — a low-confidence PO can't be trusted to
    # compare price/quantity/tax against, so the comparison is inconclusive
    # rather than silently run against a guessed number.
    if po.confidence is not None:
        po_avg = _average_confidence(po.confidence)
        if po_avg < PO_GRN_CONFIDENCE_THRESHOLD:
            return MatchResult(
                status="flagged",
                exception_type=ExceptionType.PO_UNVERIFIED,
                detail=f"PO {po.po_number} itself has low ingestion confidence ({po_avg:.2f} avg) — price, quantity, and tax cannot be verified against it.",
                source_ref=f"PO {po.po_number} ingestion (confidence {po_avg:.2f} avg)",
            )

    # 3b. GRN itself unverified — same principle, for quantity.
    if grn is not None and grn.confidence is not None:
        grn_avg = _average_confidence(grn.confidence)
        if grn_avg < PO_GRN_CONFIDENCE_THRESHOLD:
            return MatchResult(
                status="flagged",
                exception_type=ExceptionType.GRN_UNVERIFIED,
                detail=f"Goods receipt {grn.grn_number} itself has low ingestion confidence ({grn_avg:.2f} avg) — quantity cannot be verified against it.",
                source_ref=f"Goods receipt {grn.grn_number} ingestion (confidence {grn_avg:.2f} avg)",
            )

    # 3. Price — either direction, 2% tolerance.
    price_deviation = abs(fields.unit_price - po.unit_price) / po.unit_price
    if price_deviation > PRICE_TOLERANCE_PCT:
        return MatchResult(
            status="flagged",
            exception_type=ExceptionType.PRICE_MISMATCH,
            detail=f"Invoice unit price {fields.unit_price} deviates {price_deviation:.1%} from PO price {po.unit_price} (tolerance {PRICE_TOLERANCE_PCT:.0%}).",
            source_ref=f"PO {po.po_number} unit price line",
        )

    # 4. Quantity — any deviation from goods receipt, either direction.
    received = grn.quantity_received if grn is not None else 0
    if fields.quantity != received:
        return MatchResult(
            status="flagged",
            exception_type=ExceptionType.QUANTITY_MISMATCH,
            detail=f"Invoice bills {fields.quantity} units but goods receipt confirms {received}.",
            source_ref=(
                f"Goods receipt {grn.grn_number} for PO {po.po_number}"
                if grn is not None
                else f"PO {po.po_number} (no goods receipt on file)"
            ),
        )

    # 5. Tax — any deviation from the PO/contract tax schedule.
    if abs(fields.tax_rate - po.tax_rate) > TAX_TOLERANCE_PP:
        return MatchResult(
            status="flagged",
            exception_type=ExceptionType.TAX_MISMATCH,
            detail=f"Invoice applies {fields.tax_rate}% GST; PO/contract schedule specifies {po.tax_rate}%.",
            source_ref=f"PO {po.po_number} tax schedule",
        )

    return MatchResult(status="clean", exception_type=None, detail="Matched within tolerance on all fields.")
