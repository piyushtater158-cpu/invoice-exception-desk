"""Tests for the golden-set loader (golden_set.py). Written before the loader exists (TDD)."""
from evaluation.golden_set import (
    ExceptionType,
    load_golden_cases,
    load_goods_receipts,
    load_purchase_orders,
)


def test_loads_fifteen_cases():
    cases = load_golden_cases()
    assert len(cases) == 15


def test_nine_clean_and_six_exceptions():
    cases = load_golden_cases()
    clean = [c for c in cases if c.exception_type == ExceptionType.CLEAN]
    exceptions = [c for c in cases if c.exception_type != ExceptionType.CLEAN]
    assert len(clean) == 9
    assert len(exceptions) == 6


def test_each_exception_type_appears_exactly_once():
    cases = load_golden_cases()
    exception_types = [c.exception_type for c in cases if c.exception_type != ExceptionType.CLEAN]
    # the 6 planted exception types, each represented exactly once (design doc: Open Questions)
    expected = {
        ExceptionType.PRICE_MISMATCH,
        ExceptionType.QUANTITY_MISMATCH,
        ExceptionType.DUPLICATE_INVOICE,
        ExceptionType.MISSING_PO,
        ExceptionType.TAX_MISMATCH,
        ExceptionType.UNREADABLE_SCAN,
    }
    assert set(exception_types) == expected
    assert len(exception_types) == len(expected), "each exception type must appear exactly once"


def test_every_case_has_required_expected_fields():
    required = {"vendor", "invoice_number", "invoice_date", "po_reference", "quantity", "unit_price", "tax_rate"}
    for case in load_golden_cases():
        assert required.issubset(case.expected.model_fields_set), f"{case.id} missing expected fields"


def test_unreadable_scan_case_has_simulated_confidence_below_threshold():
    cases = load_golden_cases()
    scan_case = next(c for c in cases if c.exception_type == ExceptionType.UNREADABLE_SCAN)
    assert scan_case.simulated_confidence is not None
    avg_confidence = sum(scan_case.simulated_confidence.values()) / len(scan_case.simulated_confidence)
    assert avg_confidence < 0.5, "unreadable-scan case must simulate confidence below the 0.5 routing threshold"


def test_non_scan_cases_have_no_simulated_confidence():
    for case in load_golden_cases():
        if case.exception_type != ExceptionType.UNREADABLE_SCAN:
            assert case.simulated_confidence is None


def test_missing_po_case_references_a_po_not_in_the_po_feed():
    cases = load_golden_cases()
    pos = {po.po_number for po in load_purchase_orders()}
    missing_po_case = next(c for c in cases if c.exception_type == ExceptionType.MISSING_PO)
    assert missing_po_case.expected.po_reference not in pos


def test_all_other_cases_reference_a_po_that_exists():
    cases = load_golden_cases()
    pos = {po.po_number for po in load_purchase_orders()}
    for case in cases:
        if case.exception_type != ExceptionType.MISSING_PO:
            assert case.expected.po_reference in pos, f"{case.id} references unknown PO {case.expected.po_reference}"


def test_duplicate_case_vendor_invoice_pair_matches_a_seed_audit_log_entry():
    from evaluation.golden_set import load_seed_audit_log

    cases = load_golden_cases()
    dup_case = next(c for c in cases if c.exception_type == ExceptionType.DUPLICATE_INVOICE)
    seed = load_seed_audit_log()
    pairs = {(e.vendor, e.invoice_number) for e in seed}
    assert (dup_case.expected.vendor, dup_case.expected.invoice_number) in pairs


def test_goods_receipts_reference_known_purchase_orders():
    pos = {po.po_number for po in load_purchase_orders()}
    for grn in load_goods_receipts():
        assert grn.po_number in pos


def test_case_ids_are_unique():
    cases = load_golden_cases()
    ids = [c.id for c in cases]
    assert len(ids) == len(set(ids))


# ---- PO/GRN CSV crash safety (D5): a malformed row must never crash the
# whole batch -- the same "one bad record never takes down the run" principle
# already applied to invoice extraction exceptions. ----


def test_load_purchase_orders_skips_a_malformed_row_instead_of_crashing(tmp_path, monkeypatch):
    from evaluation import golden_set

    bad_csv = tmp_path / "purchase_orders.csv"
    bad_csv.write_text(
        "po_number,vendor,quantity,unit_price,tax_rate\n"
        "PO-OK,Good Vendor,10,100.0,18.0\n"
        "PO-BAD,Broken Vendor,not-a-number,100.0,18.0\n",  # quantity isn't an int
        encoding="utf-8",
    )
    monkeypatch.setattr(golden_set, "PURCHASE_ORDERS_PATH", bad_csv)
    pos = load_purchase_orders()
    assert [po.po_number for po in pos] == ["PO-OK"]  # bad row skipped, good row kept


def test_load_purchase_orders_prints_the_skip_count_not_a_silent_drop(tmp_path, monkeypatch, capsys):
    """Regression test: a malformed-CSV that drops every row must be
    distinguishable from a genuinely empty feed, not silently indistinguishable."""
    from evaluation import golden_set

    bad_csv = tmp_path / "purchase_orders.csv"
    bad_csv.write_text(
        "po_number,vendor,quantity,unit_price,tax_rate\nPO-BAD,Broken Vendor,not-a-number,100.0,18.0\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(golden_set, "PURCHASE_ORDERS_PATH", bad_csv)
    assert load_purchase_orders() == []
    assert "skipped 1 malformed row" in capsys.readouterr().out


def test_load_goods_receipts_skips_a_malformed_row_instead_of_crashing(tmp_path, monkeypatch):
    from evaluation import golden_set

    bad_csv = tmp_path / "goods_receipts.csv"
    bad_csv.write_text(
        "grn_number,po_number,quantity_received\n"
        "GRN-OK,PO-100,10\n"
        "GRN-BAD,PO-200,not-a-number\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(golden_set, "GOODS_RECEIPTS_PATH", bad_csv)
    grns = load_goods_receipts()
    assert [g.grn_number for g in grns] == ["GRN-OK"]
