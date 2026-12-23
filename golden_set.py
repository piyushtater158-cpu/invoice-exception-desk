"""Loader for the golden-set fixtures: golden_cases.json, data/purchase_orders.csv,
data/goods_receipts.csv. Pure data access, no extraction/matching logic here —
all shared schemas (InvoiceFields, ExceptionType, PurchaseOrder, GoodsReceipt)
are imported from the modules that own them (extraction.py, match.py), never
redefined, per the D2 single-source-of-truth decision.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from pydantic import BaseModel, ValidationError

from extraction import InvoiceFields
from match import ExceptionType, PurchaseOrder, GoodsReceipt

ROOT = Path(__file__).resolve().parent
GOLDEN_CASES_PATH = ROOT / "golden_cases.json"
HARD_EVAL_CASES_PATH = ROOT / "eval_hard_cases.json"
PURCHASE_ORDERS_PATH = ROOT / "data" / "purchase_orders.csv"
GOODS_RECEIPTS_PATH = ROOT / "data" / "goods_receipts.csv"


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


def load_purchase_orders() -> list[PurchaseOrder]:
    """A malformed row is skipped, never crashes the batch (D5) -- the same
    principle already applied to invoice extraction exceptions. A PO that
    fails to load behaves like one that was never in the feed: any invoice
    citing it gets a normal, non-crashing missing_po flag, not a 500."""
    pos = []
    with PURCHASE_ORDERS_PATH.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                pos.append(PurchaseOrder.model_validate(row))
            except ValidationError:
                continue
    return pos


def load_goods_receipts() -> list[GoodsReceipt]:
    """Same crash-safety as load_purchase_orders (D5)."""
    grns = []
    with GOODS_RECEIPTS_PATH.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                grns.append(GoodsReceipt.model_validate(row))
            except ValidationError:
                continue
    return grns
