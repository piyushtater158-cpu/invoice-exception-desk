"""Tests for storage.py — the sole owner of invoices.json/audit_log.json.
Written before the implementation (TDD).
"""
import json

import pytest

from core.storage import Storage, AuditLogEntry


@pytest.fixture
def tmp_storage(tmp_path):
    return Storage(invoices_path=tmp_path / "invoices.json", audit_log_path=tmp_path / "audit_log.json")


def test_seed_creates_both_files(tmp_storage):
    tmp_storage.seed(invoices=[{"id": "inv-1", "vendor": "X"}], audit_log=[])
    assert tmp_storage.invoices_path.exists()
    assert tmp_storage.audit_log_path.exists()


def test_seed_is_fresh_each_time_not_appended(tmp_storage):
    tmp_storage.seed(invoices=[{"id": "inv-1"}], audit_log=[])
    tmp_storage.seed(invoices=[{"id": "inv-2"}], audit_log=[])
    invoices = tmp_storage.list_invoices()
    assert len(invoices) == 1
    assert invoices[0]["id"] == "inv-2"


def test_list_invoices_returns_seeded_data(tmp_storage):
    tmp_storage.seed(invoices=[{"id": "inv-1", "vendor": "Acme"}], audit_log=[])
    assert tmp_storage.list_invoices() == [{"id": "inv-1", "vendor": "Acme"}]


def test_get_invoice_by_id(tmp_storage):
    tmp_storage.seed(invoices=[{"id": "inv-1"}, {"id": "inv-2"}], audit_log=[])
    assert tmp_storage.get_invoice("inv-2") == {"id": "inv-2"}


def test_get_invoice_missing_id_returns_none(tmp_storage):
    tmp_storage.seed(invoices=[{"id": "inv-1"}], audit_log=[])
    assert tmp_storage.get_invoice("does-not-exist") is None


def test_update_invoice_persists_change(tmp_storage):
    tmp_storage.seed(invoices=[{"id": "inv-1", "status": "pending"}], audit_log=[])
    tmp_storage.update_invoice("inv-1", {"status": "approved"})
    assert tmp_storage.get_invoice("inv-1")["status"] == "approved"


def test_update_invoice_unknown_id_raises(tmp_storage):
    tmp_storage.seed(invoices=[{"id": "inv-1"}], audit_log=[])
    with pytest.raises(KeyError):
        tmp_storage.update_invoice("missing", {"status": "approved"})


def test_add_invoice_appends_to_the_seeded_list(tmp_storage):
    tmp_storage.seed(invoices=[{"id": "inv-1"}], audit_log=[])
    tmp_storage.add_invoice({"id": "inv-2"})
    assert [i["id"] for i in tmp_storage.list_invoices()] == ["inv-1", "inv-2"]


def test_add_invoice_persists_to_disk(tmp_storage):
    tmp_storage.seed(invoices=[], audit_log=[])
    tmp_storage.add_invoice({"id": "inv-1"})
    on_disk = json.loads(tmp_storage.invoices_path.read_text(encoding="utf-8"))
    assert on_disk == [{"id": "inv-1"}]


def test_append_audit_log_entry(tmp_storage):
    tmp_storage.seed(invoices=[], audit_log=[])
    tmp_storage.append_audit_log(AuditLogEntry(vendor="Acme", invoice_number="INV-1", event="flagged", detail="price mismatch"))
    log = tmp_storage.list_audit_log()
    assert len(log) == 1
    assert log[0]["vendor"] == "Acme"
    assert log[0]["event"] == "flagged"


def test_append_audit_log_preserves_seeded_history(tmp_storage):
    tmp_storage.seed(invoices=[], audit_log=[{"vendor": "Prior Co", "invoice_number": "INV-0", "event": "paid", "detail": "x"}])
    tmp_storage.append_audit_log(AuditLogEntry(vendor="New Co", invoice_number="INV-1", event="flagged", detail="y"))
    log = tmp_storage.list_audit_log()
    assert len(log) == 2
    assert log[0]["vendor"] == "Prior Co"
    assert log[1]["vendor"] == "New Co"


def test_has_prior_vendor_invoice_pair_true_for_seeded_entry(tmp_storage):
    tmp_storage.seed(invoices=[], audit_log=[{"vendor": "Suresh Fasteners Pvt Ltd", "invoice_number": "INV-2231", "event": "paid", "detail": "x"}])
    assert tmp_storage.has_prior_vendor_invoice_pair("Suresh Fasteners Pvt Ltd", "INV-2231") is True


def test_has_prior_vendor_invoice_pair_false_when_absent(tmp_storage):
    tmp_storage.seed(invoices=[], audit_log=[])
    assert tmp_storage.has_prior_vendor_invoice_pair("Nobody", "INV-0") is False


def test_has_prior_vendor_invoice_pair_sees_entries_appended_mid_run(tmp_storage):
    """Regression test for the sequential-processing invariant in STATE_MACHINES.md
    #4: an entry appended earlier in the same run must be visible to a duplicate
    check later in the same run, without re-reading from disk in between."""
    tmp_storage.seed(invoices=[], audit_log=[])
    assert tmp_storage.has_prior_vendor_invoice_pair("Acme", "INV-1") is False
    tmp_storage.append_audit_log(AuditLogEntry(vendor="Acme", invoice_number="INV-1", event="flagged", detail="first submission"))
    assert tmp_storage.has_prior_vendor_invoice_pair("Acme", "INV-1") is True


def test_storage_is_the_only_thing_touching_the_files_directly(tmp_storage):
    """Not a behavior test — a structural one. Other modules must never open()
    these files themselves (D2: information-leakage red flag)."""
    import ast

    from paths import PROJECT_ROOT

    for module in ["extraction.py", "match.py", "explainer.py"]:
        path = PROJECT_ROOT / "core" / module
        assert path.exists(), f"{module} not found — update this guard after a move"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "open":
                pytest.fail(f"{module} calls open() directly — only storage.py may touch invoices.json/audit_log.json")


def test_persisted_json_is_human_readable_not_binary(tmp_storage):
    tmp_storage.seed(invoices=[{"id": "inv-1"}], audit_log=[])
    raw = tmp_storage.invoices_path.read_text(encoding="utf-8")
    json.loads(raw)  # must be plain, parseable JSON — not pickle/binary
