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
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel

from core.extraction import CONFIDENCE_THRESHOLD, InvoiceFields
from core.storage import Storage
from ingestion.document_ingestion import average_confidence

PRICE_TOLERANCE_PCT = 0.02  # 2%, either direction
TAX_TOLERANCE_PP = 0.0  # 0 percentage points — any deviation flags
PO_GRN_CONFIDENCE_THRESHOLD = CONFIDENCE_THRESHOLD  # same bar as extraction.py's invoice routing


class ExceptionType(StrEnum):
    """The 6 planted exception types plus the clean/auto-pass case, plus the
    two PO/GRN-ingestion-confidence states added in Approach C2 (D5), plus
    INCOMPLETE_EXTRACTION (a required field genuinely absent from the source
    document, e.g. no tax rate stated — never reaches three_way_match, same as
    UNREADABLE_SCAN). Anchors the Invoice Lifecycle state machine's 'flagged'
    branch (STATE_MACHINES.md #1). Lives here, not in golden_set.py: the
    exception taxonomy is match.py's domain concept; golden_set.py (fixture
    loading) depends on it, never the other way around."""

    CLEAN = "clean"
    PRICE_MISMATCH = "price_mismatch"
    QUANTITY_MISMATCH = "quantity_mismatch"
    DUPLICATE_INVOICE = "duplicate_invoice"
    MISSING_PO = "missing_po"
    TAX_MISMATCH = "tax_mismatch"
    UNREADABLE_SCAN = "unreadable_scan"
    PO_UNVERIFIED = "po_unverified"
    GRN_UNVERIFIED = "grn_unverified"
    INCOMPLETE_EXTRACTION = "incomplete_extraction"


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
    status: Literal["clean", "flagged"]
    exception_type: ExceptionType | None
    detail: str
    source_ref: str = ""  # where the detail's figures came from — never a vague
    # "the PO/GRN"; empty for "clean" since no explanation is ever generated to cite it


def check_duplicate(fields: InvoiceFields, po: PurchaseOrder | None, grn: GoodsReceipt | None, storage: Storage) -> MatchResult | None:
    """Against storage's current state, which includes anything appended
    earlier in this same run (sequential processing)."""
    if not storage.has_prior_vendor_invoice_pair(fields.vendor, fields.invoice_number):
        return None
    return MatchResult(
        status="flagged",
        exception_type=ExceptionType.DUPLICATE_INVOICE,
        detail=f"{fields.vendor} invoice {fields.invoice_number} already exists in the audit log.",
        source_ref=f"Audit log — {fields.vendor} invoice {fields.invoice_number}",
    )


def check_missing_po(fields: InvoiceFields, po: PurchaseOrder | None, grn: GoodsReceipt | None, storage: Storage) -> MatchResult | None:
    """Nothing to compare price/quantity/tax against."""
    if po is not None:
        return None
    return MatchResult(
        status="flagged",
        exception_type=ExceptionType.MISSING_PO,
        detail=f"PO {fields.po_reference} not found in the PO feed for vendor {fields.vendor}.",
        source_ref=f"PO feed — {fields.po_reference} not found",
    )


def check_po_unverified(fields: InvoiceFields, po: PurchaseOrder | None, grn: GoodsReceipt | None, storage: Storage) -> MatchResult | None:
    """A low-confidence PO can't be trusted to compare price/quantity/tax
    against, so the comparison is inconclusive rather than silently run
    against a guessed number. Only reachable once check_missing_po has
    already confirmed po is not None."""
    if po.confidence is None:
        return None
    po_avg = average_confidence(po.confidence)
    if po_avg >= PO_GRN_CONFIDENCE_THRESHOLD:
        return None
    return MatchResult(
        status="flagged",
        exception_type=ExceptionType.PO_UNVERIFIED,
        detail=f"PO {po.po_number} itself has low ingestion confidence ({po_avg:.2f} avg) — price, quantity, and tax cannot be verified against it.",
        source_ref=f"PO {po.po_number} ingestion (confidence {po_avg:.2f} avg)",
    )


def check_grn_unverified(fields: InvoiceFields, po: PurchaseOrder | None, grn: GoodsReceipt | None, storage: Storage) -> MatchResult | None:
    """Same principle as check_po_unverified, for quantity."""
    if grn is None or grn.confidence is None:
        return None
    grn_avg = average_confidence(grn.confidence)
    if grn_avg >= PO_GRN_CONFIDENCE_THRESHOLD:
        return None
    return MatchResult(
        status="flagged",
        exception_type=ExceptionType.GRN_UNVERIFIED,
        detail=f"Goods receipt {grn.grn_number} itself has low ingestion confidence ({grn_avg:.2f} avg) — quantity cannot be verified against it.",
        source_ref=f"Goods receipt {grn.grn_number} ingestion (confidence {grn_avg:.2f} avg)",
    )


def check_price(fields: InvoiceFields, po: PurchaseOrder | None, grn: GoodsReceipt | None, storage: Storage) -> MatchResult | None:
    """Either direction, 2% tolerance. A PO price of 0 cannot be a percentage
    base, so it flags instead of dividing by zero."""
    if po.unit_price == 0:
        return MatchResult(
            status="flagged",
            exception_type=ExceptionType.PRICE_MISMATCH,
            detail=(
                f"PO {po.po_number} unit price is 0, so invoice unit price "
                f"{fields.unit_price} cannot be checked against it."
            ),
            source_ref=f"PO {po.po_number} unit price line",
        )
    price_deviation = abs(fields.unit_price - po.unit_price) / po.unit_price
    if price_deviation <= PRICE_TOLERANCE_PCT:
        return None
    return MatchResult(
        status="flagged",
        exception_type=ExceptionType.PRICE_MISMATCH,
        detail=f"Invoice unit price {fields.unit_price} deviates {price_deviation:.1%} from PO price {po.unit_price} (tolerance {PRICE_TOLERANCE_PCT:.0%}).",
        source_ref=f"PO {po.po_number} unit price line",
    )


def check_quantity(fields: InvoiceFields, po: PurchaseOrder | None, grn: GoodsReceipt | None, storage: Storage) -> MatchResult | None:
    """Any deviation from the goods receipt, either direction. No GRN on file
    means nothing was confirmed received -- treated as a quantity mismatch,
    not a missing-document exception of its own (there is no MISSING_GRN type)."""
    if grn is None:
        return MatchResult(
            status="flagged",
            exception_type=ExceptionType.QUANTITY_MISMATCH,
            detail=f"Invoice bills {fields.quantity} units but no goods receipt is on file for PO {po.po_number}.",
            source_ref=f"PO {po.po_number} (no goods receipt on file)",
        )
    received = grn.quantity_received
    if fields.quantity == received:
        return None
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


def check_tax(fields: InvoiceFields, po: PurchaseOrder | None, grn: GoodsReceipt | None, storage: Storage) -> MatchResult | None:
    """Any deviation from the PO/contract tax schedule. A null tax rate is
    incomplete extraction, not a numeric comparison -- extraction_v4 allows
    the model to return null when the source never stated a rate."""
    if fields.tax_rate is None:
        return MatchResult(
            status="flagged",
            exception_type=ExceptionType.INCOMPLETE_EXTRACTION,
            detail="Invoice tax rate was not stated, so it cannot be checked against the PO/contract schedule.",
            source_ref=f"PO {po.po_number} tax schedule",
        )
    if abs(fields.tax_rate - po.tax_rate) <= TAX_TOLERANCE_PP:
        return None
    return MatchResult(
        status="flagged",
        exception_type=ExceptionType.TAX_MISMATCH,
        detail=f"Invoice applies {fields.tax_rate}% GST; PO/contract schedule specifies {po.tax_rate}%.",
        source_ref=f"PO {po.po_number} tax schedule",
    )


# Priority order IS this list: the first check to return a MatchResult wins,
# so a duplicate always flags as duplicate_invoice even if the price is also
# wrong (the golden set keeps one exception type per invoice, but real
# invoices won't always cooperate). Checks after check_missing_po may assume
# po is not None; checks after check_po_unverified/check_grn_unverified may
# assume a verified (or untracked-confidence) po/grn.
_CHECKS = (
    check_duplicate,
    check_missing_po,
    check_po_unverified,
    check_grn_unverified,
    check_price,
    check_quantity,
    check_tax,
)


def three_way_match(
    fields: InvoiceFields,
    po: PurchaseOrder | None,
    grn: GoodsReceipt | None,
    storage: Storage,
) -> MatchResult:
    for check in _CHECKS:
        result = check(fields, po, grn, storage)
        if result is not None:
            return result
    return MatchResult(status="clean", exception_type=None, detail="Matched within tolerance on all fields.")
