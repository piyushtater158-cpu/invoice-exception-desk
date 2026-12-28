"""Tests for match.py — the deterministic three-way-match rules (Match Tolerances
in the design doc). Written before the implementation (TDD). Boundary tests use
synthetic data for precision; the end-of-file integration test runs every real
golden case through the real matcher.
"""
import pytest

from core.extraction import InvoiceFields
from core.match import GoodsReceipt, PurchaseOrder, three_way_match
from core.storage import AuditLogEntry, Storage
from evaluation.golden_set import (
    ExceptionType,
    load_golden_cases,
    load_goods_receipts,
    load_purchase_orders,
    load_seed_audit_log,
)


def make_fields(**overrides) -> InvoiceFields:
    base = dict(
        vendor="Acme Corp",
        invoice_number="INV-1",
        invoice_date="2026-12-01",
        po_reference="PO-100",
        quantity=10,
        unit_price=100.0,
        tax_rate=18.0,
    )
    base.update(overrides)
    return InvoiceFields(**base)


def make_po(**overrides) -> PurchaseOrder:
    base = dict(po_number="PO-100", vendor="Acme Corp", quantity=10, unit_price=100.0, tax_rate=18.0)
    base.update(overrides)
    return PurchaseOrder(**base)


def make_grn(**overrides) -> GoodsReceipt:
    base = dict(grn_number="GRN-100", po_number="PO-100", quantity_received=10)
    base.update(overrides)
    return GoodsReceipt(**base)


@pytest.fixture
def empty_storage(tmp_path):
    s = Storage(invoices_path=tmp_path / "invoices.json", audit_log_path=tmp_path / "audit_log.json")
    s.seed(invoices=[], audit_log=[])
    return s


# ---- clean ----


def test_clean_invoice_matches(empty_storage):
    result = three_way_match(make_fields(), po=make_po(), grn=make_grn(), storage=empty_storage)
    assert result.status == "clean"
    assert result.exception_type is None


# ---- price mismatch (2% tolerance, either direction) ----


def test_price_exactly_at_2_percent_over_passes():
    po = make_po(unit_price=100.0)
    fields = make_fields(unit_price=102.0)  # exactly +2%
    result = three_way_match(fields, po=po, grn=make_grn(), storage=_s())
    assert result.status == "clean"


def test_price_just_over_2_percent_flags():
    po = make_po(unit_price=100.0)
    fields = make_fields(unit_price=102.01)
    result = three_way_match(fields, po=po, grn=make_grn(), storage=_s())
    assert result.status == "flagged"
    assert result.exception_type == ExceptionType.PRICE_MISMATCH


def test_price_under_by_more_than_2_percent_also_flags():
    """Price rule flags deviation in EITHER direction (fixed during eng review —
    was overbilling-only originally)."""
    po = make_po(unit_price=100.0)
    fields = make_fields(unit_price=97.0)  # -3%
    result = three_way_match(fields, po=po, grn=make_grn(), storage=_s())
    assert result.status == "flagged"
    assert result.exception_type == ExceptionType.PRICE_MISMATCH


# ---- quantity mismatch (any over-billing; under-billing too) ----


def test_quantity_matching_grn_passes():
    result = three_way_match(make_fields(quantity=10), po=make_po(), grn=make_grn(quantity_received=10), storage=_s())
    assert result.status == "clean"


def test_quantity_over_received_by_any_amount_flags():
    result = three_way_match(make_fields(quantity=11), po=make_po(), grn=make_grn(quantity_received=10), storage=_s())
    assert result.status == "flagged"
    assert result.exception_type == ExceptionType.QUANTITY_MISMATCH


def test_quantity_under_received_also_flags():
    result = three_way_match(make_fields(quantity=9), po=make_po(), grn=make_grn(quantity_received=10), storage=_s())
    assert result.status == "flagged"
    assert result.exception_type == ExceptionType.QUANTITY_MISMATCH


# ---- tax mismatch (0% tolerance) ----


def test_tax_rate_matching_po_passes():
    result = three_way_match(make_fields(tax_rate=18.0), po=make_po(tax_rate=18.0), grn=make_grn(), storage=_s())
    assert result.status == "clean"


def test_tax_rate_any_deviation_flags():
    result = three_way_match(make_fields(tax_rate=17.9), po=make_po(tax_rate=18.0), grn=make_grn(), storage=_s())
    assert result.status == "flagged"
    assert result.exception_type == ExceptionType.TAX_MISMATCH


# ---- missing PO ----


def test_missing_po_flags_and_skips_price_qty_tax_checks():
    result = three_way_match(make_fields(po_reference="PO-DOES-NOT-EXIST"), po=None, grn=make_grn(), storage=_s())
    assert result.status == "flagged"
    assert result.exception_type == ExceptionType.MISSING_PO


# ---- duplicate invoice (sequential, against storage's current state) ----


def test_duplicate_flags_against_seeded_history(empty_storage):
    empty_storage.seed(
        invoices=[],
        audit_log=[{"vendor": "Acme Corp", "invoice_number": "INV-1", "event": "paid", "detail": "x"}],
    )
    result = three_way_match(make_fields(), po=make_po(), grn=make_grn(), storage=empty_storage)
    assert result.status == "flagged"
    assert result.exception_type == ExceptionType.DUPLICATE_INVOICE


def test_duplicate_flags_against_entry_appended_earlier_in_same_run(empty_storage):
    empty_storage.append_audit_log(AuditLogEntry(vendor="Acme Corp", invoice_number="INV-1", event="flagged", detail="first time through"))
    result = three_way_match(make_fields(), po=make_po(), grn=make_grn(), storage=empty_storage)
    assert result.status == "flagged"
    assert result.exception_type == ExceptionType.DUPLICATE_INVOICE


def test_different_vendor_same_invoice_number_is_not_a_duplicate(empty_storage):
    empty_storage.seed(
        invoices=[],
        audit_log=[{"vendor": "Someone Else", "invoice_number": "INV-1", "event": "paid", "detail": "x"}],
    )
    result = three_way_match(make_fields(vendor="Acme Corp"), po=make_po(), grn=make_grn(), storage=empty_storage)
    assert result.status == "clean"


def test_duplicate_check_takes_priority_over_other_mismatches(empty_storage):
    """When multiple things are wrong, duplicate is reported — not silently
    masked by a price/quantity check that runs first."""
    empty_storage.seed(
        invoices=[],
        audit_log=[{"vendor": "Acme Corp", "invoice_number": "INV-1", "event": "paid", "detail": "x"}],
    )
    result = three_way_match(make_fields(unit_price=200.0), po=make_po(unit_price=100.0), grn=make_grn(), storage=empty_storage)
    assert result.exception_type == ExceptionType.DUPLICATE_INVOICE


def _s():
    import tempfile
    from pathlib import Path

    d = Path(tempfile.mkdtemp())
    s = Storage(invoices_path=d / "invoices.json", audit_log_path=d / "audit_log.json")
    s.seed(invoices=[], audit_log=[])
    return s


# ---- source_ref citations (D1 — every MatchResult names where its figures
# came from, never a vague "the PO/GRN" the reviewer can't actually check) ----


def test_clean_match_has_a_source_ref():
    result = three_way_match(make_fields(), po=make_po(), grn=make_grn(), storage=_s())
    assert result.source_ref == ""  # never rendered — no explanation exists for a clean match


def test_price_mismatch_source_ref_names_the_po():
    po = make_po(po_number="PO-777", unit_price=100.0)
    result = three_way_match(make_fields(po_reference="PO-777", unit_price=200.0), po=po, grn=make_grn(po_number="PO-777"), storage=_s())
    assert result.source_ref == "PO PO-777 unit price line"


def test_quantity_mismatch_source_ref_names_the_grn():
    po = make_po(po_number="PO-777")
    grn = make_grn(grn_number="GRN-42", po_number="PO-777", quantity_received=1)
    result = three_way_match(make_fields(po_reference="PO-777", quantity=99), po=po, grn=grn, storage=_s())
    assert result.source_ref == "Goods receipt GRN-42 for PO PO-777"


def test_quantity_mismatch_without_a_grn_says_so_in_the_source_ref():
    po = make_po(po_number="PO-777")
    result = three_way_match(make_fields(po_reference="PO-777", quantity=99), po=po, grn=None, storage=_s())
    assert result.source_ref == "PO PO-777 (no goods receipt on file)"


def test_missing_grn_never_auto_passes_a_zero_quantity_invoice():
    po = make_po(po_number="PO-777", quantity=0, unit_price=100.0)
    result = three_way_match(make_fields(po_reference="PO-777", quantity=0, unit_price=100.0), po=po, grn=None, storage=_s())
    assert result.status == "flagged"
    assert result.exception_type == ExceptionType.QUANTITY_MISMATCH


def test_null_tax_rate_does_not_crash_three_way_match():
    result = three_way_match(make_fields(tax_rate=None), po=make_po(), grn=make_grn(), storage=_s())
    assert result.status == "flagged"
    assert result.exception_type == ExceptionType.INCOMPLETE_EXTRACTION


def test_zero_po_unit_price_flags_instead_of_dividing_by_zero():
    result = three_way_match(make_fields(), po=make_po(unit_price=0.0), grn=make_grn(), storage=_s())
    assert result.status == "flagged"
    assert result.exception_type == ExceptionType.PRICE_MISMATCH


def test_tax_mismatch_source_ref_names_the_po():
    po = make_po(po_number="PO-777", tax_rate=18.0)
    result = three_way_match(make_fields(po_reference="PO-777", tax_rate=5.0), po=po, grn=make_grn(po_number="PO-777"), storage=_s())
    assert result.source_ref == "PO PO-777 tax schedule"


def test_missing_po_source_ref_names_the_po_feed():
    result = three_way_match(make_fields(po_reference="PO-GHOST"), po=None, grn=None, storage=_s())
    assert result.source_ref == "PO feed — PO-GHOST not found"


def test_duplicate_source_ref_names_the_audit_log(empty_storage):
    empty_storage.append_audit_log(AuditLogEntry(vendor="Acme Corp", invoice_number="INV-1", event="flagged", detail="first time through"))
    result = three_way_match(make_fields(), po=make_po(), grn=make_grn(), storage=empty_storage)
    assert result.source_ref == "Audit log — Acme Corp invoice INV-1"


# ---- PO/GRN ingestion confidence — inconclusive branch (D5, Approach C2).
# A low-confidence PO or GRN must never be silently compared against, the same
# "never trust an unverified number" principle already applied to invoices'
# own confidence-threshold routing in extraction.py. ----


def test_low_confidence_po_flags_as_po_unverified_before_price_check():
    po = make_po(po_number="PO-777", unit_price=100.0, confidence={"po_number": 0.3, "vendor": 0.2, "quantity": 0.3, "unit_price": 0.2, "tax_rate": 0.3})
    # price would otherwise flag too (200 vs 100) — po_unverified must win, the
    # fixed-priority order never silently lets a price mismatch mask a PO that
    # can't be trusted in the first place.
    result = three_way_match(make_fields(po_reference="PO-777", unit_price=200.0), po=po, grn=make_grn(po_number="PO-777"), storage=_s())
    assert result.status == "flagged"
    assert result.exception_type == ExceptionType.PO_UNVERIFIED
    assert "PO-777" in result.source_ref


def test_low_confidence_grn_flags_as_grn_unverified_before_quantity_check():
    po = make_po(po_number="PO-777")
    grn = make_grn(grn_number="GRN-42", po_number="PO-777", quantity_received=1, confidence={"grn_number": 0.3, "po_number": 0.2, "quantity_received": 0.2})
    # quantity would otherwise flag too (99 vs 1) — grn_unverified must win.
    result = three_way_match(make_fields(po_reference="PO-777", quantity=99), po=po, grn=grn, storage=_s())
    assert result.status == "flagged"
    assert result.exception_type == ExceptionType.GRN_UNVERIFIED
    assert "GRN-42" in result.source_ref


def test_po_with_no_confidence_field_behaves_exactly_as_before():
    # confidence=None (the default, matching every CSV-loaded PO/GRN today) is
    # "fully trusted" — never routes through the new inconclusive branch.
    result = three_way_match(make_fields(), po=make_po(), grn=make_grn(), storage=_s())
    assert result.status == "clean"


def test_high_confidence_po_and_grn_proceed_to_normal_checks():
    po = make_po(po_number="PO-777", unit_price=100.0, confidence={"po_number": 0.95, "vendor": 0.95, "quantity": 0.95, "unit_price": 0.95, "tax_rate": 0.95})
    grn = make_grn(po_number="PO-777", confidence={"grn_number": 0.95, "po_number": 0.95, "quantity_received": 0.95})
    result = three_way_match(make_fields(po_reference="PO-777", unit_price=100.0), po=po, grn=grn, storage=_s())
    assert result.status == "clean"


# ---- full golden-set integration test ----


def test_every_golden_case_matches_its_expected_outcome(tmp_path):
    """Runs all 15 golden cases' already-extracted fields through the real
    matcher, in order, against the real POs/GRNs/seed audit log — the same
    sequential, incremental process the live app will use."""
    storage = Storage(invoices_path=tmp_path / "invoices.json", audit_log_path=tmp_path / "audit_log.json")
    seed_log = [e.model_dump() for e in load_seed_audit_log()]
    storage.seed(invoices=[], audit_log=seed_log)

    pos = {po.po_number: po for po in load_purchase_orders()}
    grns = {grn.po_number: grn for grn in load_goods_receipts()}

    for case in load_golden_cases():
        if case.exception_type == ExceptionType.UNREADABLE_SCAN:
            continue  # never reaches match.py — routed to manual_entry upstream (extraction.py)

        po = pos.get(case.expected.po_reference)
        grn = grns.get(case.expected.po_reference)
        result = three_way_match(case.expected, po=po, grn=grn, storage=storage)

        assert result.status == case.expected_match["status"], f"{case.id}: expected {case.expected_match['status']}, got {result.status}"
        expected_exc = case.expected_match.get("exception_type")
        actual_exc = result.exception_type.value if result.exception_type else None
        assert actual_exc == expected_exc, f"{case.id}: expected exception {expected_exc}, got {actual_exc}"

        storage.append_audit_log(
            AuditLogEntry(vendor=case.expected.vendor, invoice_number=case.expected.invoice_number, event=result.status, detail=case.id)
        )
