"""Sole owner of invoices.json and audit_log.json. extraction.py, match.py, and
explainer.py never open these files directly — they return data, Storage persists
it. This is the fix for the D2 information-leakage/split-ownership red flags.

Seeded fresh each run (Premise 6, Distribution Plan): no real cross-session
persistence. Within one run, state lives in memory (self._invoices/_audit_log)
and is written to disk on every mutation, so a duplicate check later in the same
run sees an entry appended earlier in the same run without a disk round-trip
(STATE_MACHINES.md #4's sequential-processing invariant).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class AuditLogEntry:
    vendor: str
    invoice_number: str
    event: str
    detail: str


class Storage:
    def __init__(self, invoices_path: Path, audit_log_path: Path):
        self.invoices_path = invoices_path
        self.audit_log_path = audit_log_path
        self._invoices: list[dict] = []
        self._audit_log: list[dict] = []

    def seed(self, invoices: list[dict], audit_log: list[dict]) -> None:
        """Reset to a fresh seeded state — never appends to a prior run's data."""
        self._invoices = list(invoices)
        self._audit_log = list(audit_log)
        self._write()

    def list_invoices(self) -> list[dict]:
        return list(self._invoices)

    def add_invoice(self, invoice: dict) -> None:
        self._invoices.append(invoice)
        self._write()

    def get_invoice(self, invoice_id: str) -> dict | None:
        for inv in self._invoices:
            if inv.get("id") == invoice_id:
                return inv
        return None

    def update_invoice(self, invoice_id: str, changes: dict) -> None:
        for inv in self._invoices:
            if inv.get("id") == invoice_id:
                inv.update(changes)
                self._write()
                return
        raise KeyError(f"No invoice with id {invoice_id!r}")

    def list_audit_log(self) -> list[dict]:
        return list(self._audit_log)

    def append_audit_log(self, entry: AuditLogEntry) -> None:
        self._audit_log.append(asdict(entry))
        self._write()

    def has_prior_vendor_invoice_pair(self, vendor: str, invoice_number: str) -> bool:
        """Duplicate-detection lookup (Match Tolerances: Duplicate). Checks the
        current in-memory state, which already includes anything appended earlier
        in this same run — this is what makes sequential processing correct."""
        return any(
            e.get("vendor") == vendor and e.get("invoice_number") == invoice_number
            for e in self._audit_log
        )

    def _write(self) -> None:
        self.invoices_path.write_text(json.dumps(self._invoices, indent=2), encoding="utf-8")
        self.audit_log_path.write_text(json.dumps(self._audit_log, indent=2), encoding="utf-8")
