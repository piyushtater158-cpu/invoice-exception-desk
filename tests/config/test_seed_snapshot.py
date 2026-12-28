"""Tests for seed_snapshot.py -- the dated-snapshot seeding mechanism that
lets a Cloud Run cold start boot in seconds with zero LLM calls instead of
re-running the live pipeline on every scale-to-zero restart. Written before
wiring SEED_SOURCE into app.py (TDD).
"""
from __future__ import annotations

import json

import pytest

from config import seed_snapshot


def _write_fake_snapshot(path, golden_hash="g" * 64, prompt_versions=None):
    prompt_versions = prompt_versions if prompt_versions is not None else seed_snapshot._current_prompt_versions()
    payload = {
        "meta": {
            "generated_at": "2026-12-23T00:00:00+00:00",
            "provider": "local",
            "model": "Phi-4-mini-instruct-int4-gq-ov on CPU",
            "prompt_versions": prompt_versions,
            "golden_cases_sha256": golden_hash,
            "docling_version": "2.159.1",
        },
        "invoices": [{"id": "FAKE-SNAPSHOT-INVOICE-01", "status": "clean"}],
        "audit_log": [{"vendor": "Fake Vendor", "invoice_number": "FAKE-01", "event": "clean", "detail": "FAKE-SNAPSHOT-INVOICE-01"}],
        "ingestion_demo": [{"id": "fake-demo-01", "doc_type": "po", "status": "ready"}],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def test_committed_snapshot_is_not_stale_against_current_golden_cases_and_prompts():
    # The anti-rot test: fixtures/seed_snapshot.json is committed and
    # mandatory before deploy. This must stay green, or the deployed
    # banner would silently warn on every page load.
    assert seed_snapshot.SNAPSHOT_PATH.exists()
    _, _, _, meta = seed_snapshot.load_snapshot()
    assert seed_snapshot.is_stale(meta) is None


def test_committed_snapshot_matches_every_golden_case_outcome():
    from evaluation.golden_set import load_golden_cases

    expected = {case.id: case.exception_type.value for case in load_golden_cases()}
    actual = {inv["id"]: inv["exception_type"] or "clean" for inv in seed_snapshot.load_snapshot().invoices}
    assert actual == expected


def test_snapshot_hash_ignores_crlf_versus_lf_line_endings(tmp_path):
    lf = tmp_path / "lf.md"
    crlf = tmp_path / "crlf.md"
    lf.write_bytes(b"one\ntwo\n")
    crlf.write_bytes(b"one\r\ntwo\r\n")
    assert seed_snapshot._sha256_file(lf) == seed_snapshot._sha256_file(crlf)


def test_load_snapshot_round_trips_invoices_audit_log_and_demo_records(tmp_path):
    path = tmp_path / "seed_snapshot.json"
    payload = _write_fake_snapshot(path)

    invoices, audit_log, ingestion_demo, meta = seed_snapshot.load_snapshot(path=path)

    assert invoices == payload["invoices"]
    assert audit_log == payload["audit_log"]
    assert ingestion_demo == payload["ingestion_demo"]
    assert meta.model == "Phi-4-mini-instruct-int4-gq-ov on CPU"
    assert meta.provider == "local"


def test_snapshot_mode_fails_loudly_when_the_snapshot_file_is_missing(tmp_path):
    missing_path = tmp_path / "does_not_exist.json"
    with pytest.raises(RuntimeError, match="no snapshot file exists"):
        seed_snapshot.load_snapshot(path=missing_path)


def test_load_snapshot_raises_a_clear_error_on_a_malformed_meta_block(tmp_path):
    """A renamed/missing field in meta must raise pydantic's own clear
    validation error, not an opaque TypeError from dict-splat construction."""
    from pydantic import ValidationError

    path = tmp_path / "seed_snapshot.json"
    payload = {"meta": {"generated_at": "2026-12-23T00:00:00+00:00"}, "invoices": [], "audit_log": [], "ingestion_demo": []}
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValidationError):
        seed_snapshot.load_snapshot(path=path)


def test_is_stale_returns_none_when_golden_cases_and_prompts_match_current(tmp_path):
    path = tmp_path / "seed_snapshot.json"
    _write_fake_snapshot(path, golden_hash=seed_snapshot._current_golden_cases_hash())
    _, _, _, meta = seed_snapshot.load_snapshot(path=path)

    assert seed_snapshot.is_stale(meta) is None


def test_is_stale_flags_a_changed_golden_cases_file(tmp_path):
    path = tmp_path / "seed_snapshot.json"
    _write_fake_snapshot(path, golden_hash="deadbeef" * 8)  # 64 hex chars, deliberately wrong
    _, _, _, meta = seed_snapshot.load_snapshot(path=path)

    reason = seed_snapshot.is_stale(meta)
    assert reason is not None
    assert "golden_cases.json" in reason


def test_is_stale_flags_a_changed_prompt_file(tmp_path):
    path = tmp_path / "seed_snapshot.json"
    tampered_prompts = dict(seed_snapshot._current_prompt_versions())
    tampered_prompts["extraction_v5"] = "0" * 12  # deliberately wrong hash
    _write_fake_snapshot(path, golden_hash=seed_snapshot._current_golden_cases_hash(), prompt_versions=tampered_prompts)
    _, _, _, meta = seed_snapshot.load_snapshot(path=path)

    reason = seed_snapshot.is_stale(meta)
    assert reason is not None
    assert "extraction_v5" in reason


def test_snapshot_mode_seeds_from_the_file_without_running_seed_all_or_the_demo_ingestion(tmp_path, monkeypatch):
    # Behavioral proof, not just a mock assertion: if SEED_SOURCE=snapshot
    # actually skips seed_all/run_demo_ingestion (which would call the LLM
    # and populate all 15 real golden-case IDs), the booted app's storage
    # must contain exactly the fake snapshot's distinctive marker invoice,
    # not any golden-case id.
    path = tmp_path / "seed_snapshot.json"
    _write_fake_snapshot(path, golden_hash=seed_snapshot._current_golden_cases_hash())
    monkeypatch.setattr(seed_snapshot, "SNAPSHOT_PATH", path)

    monkeypatch.setenv("INVOICE_EXCEPTION_DESK_SKIP_DOTENV", "1")
    monkeypatch.setenv("DEMO_FIXTURE_MODE", "1")
    monkeypatch.setenv("SEED_SOURCE", "snapshot")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)

    import importlib

    import app as app_module

    importlib.reload(app_module)  # every other test file's `client` fixture
    # re-reloads app with its own env before use, so no manual restore is
    # needed here -- monkeypatch's own teardown reverts the env vars.

    invoices = app_module.app.state.storage.list_invoices()
    assert [inv["id"] for inv in invoices] == ["FAKE-SNAPSHOT-INVOICE-01"]
    assert app_module.app.state.seed_source == "snapshot"
    assert app_module.app.state.ingestion_demo == [{"id": "fake-demo-01", "doc_type": "po", "status": "ready"}]
