"""Loader for the golden-set fixtures: golden_cases.json, data/purchase_orders.csv,
data/goods_receipts.csv. Pure data access, no extraction/matching logic here —
all shared schemas (InvoiceFields, ExceptionType, PurchaseOrder, GoodsReceipt)
are imported from the modules that own them (extraction.py, match.py), never
redefined, per the D2 single-source-of-truth decision.
"""
from __future__ import annotations

import csv
import json

from pydantic import BaseModel, ValidationError

from core.extraction import InvoiceFields
from core.match import ExceptionType, GoodsReceipt, PurchaseOrder
from paths import GOLDEN_CASES_PATH, GOODS_RECEIPTS_PATH, HARD_EVAL_CASES_PATH, PURCHASE_ORDERS_PATH


class GoldenCase(BaseModel):
    id: str
    exception_type: ExceptionType
    raw_text: str
    expected: InvoiceFields  # ground truth, same schema extraction.py produces — see D2
    expected_match: dict
    simulated_confidence: dict[str, float] | None = None
    source_page: int | None = None  # which page of the scanned doc raw_text represents
    # (D1 citations) — None means "not applicable / not yet known"; manual_entry
    # routing falls back to page 1, since every golden invoice is single-page


class AuditLogSeedEntry(BaseModel):
    vendor: str
    invoice_number: str
    amount: float
    date: str
    ledger_ref: str
    status: str


def load_golden_cases() -> list[GoldenCase]:
    data = json.loads(GOLDEN_CASES_PATH.read_text(encoding="utf-8"))
    return [GoldenCase.model_validate(c) for c in data["cases"]]


def load_hard_eval_cases() -> list[GoldenCase]:
    """Harder wording variants used only by eval_local.py, never to seed the UI."""
    data = json.loads(HARD_EVAL_CASES_PATH.read_text(encoding="utf-8"))
    cases = []
    for raw in data["cases"]:
        payload = {k: v for k, v in raw.items() if k != "source_id"}
        cases.append(GoldenCase.model_validate(payload))
    return cases


def load_seed_audit_log() -> list[AuditLogSeedEntry]:
    data = json.loads(GOLDEN_CASES_PATH.read_text(encoding="utf-8"))
    return [AuditLogSeedEntry.model_validate(e) for e in data["seed_audit_log"]]


def _load_csv_rows(path, schema: type[BaseModel], label: str) -> list[BaseModel]:
    """A malformed row is skipped, never crashes the batch (D5) -- the same
    principle already applied to invoice extraction exceptions. A row that
    fails to load behaves like one that was never in the feed: any invoice
    citing it gets a normal, non-crashing missing_po flag, not a 500. Printed,
    not silent, so a CSV that drops every row reads differently from one that
    was genuinely empty."""
    rows = []
    skipped = 0
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                rows.append(schema.model_validate(row))
            except ValidationError:
                skipped += 1
    if skipped:
        print(f"{label}: skipped {skipped} malformed row(s) in {path.name}")
    return rows


def load_purchase_orders() -> list[PurchaseOrder]:
    return _load_csv_rows(PURCHASE_ORDERS_PATH, PurchaseOrder, "load_purchase_orders")


def load_goods_receipts() -> list[GoodsReceipt]:
    return _load_csv_rows(GOODS_RECEIPTS_PATH, GoodsReceipt, "load_goods_receipts")
