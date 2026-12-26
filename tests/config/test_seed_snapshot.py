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
            "provider": "live",
            "model": "openai/gpt-4o-mini",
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
    # The anti-rot test: once seed_snapshot.json is actually committed
    # (mandatory before deploy, per the plan -- not yet true in this repo
    # until Phase 10 runs `python -m config.seed_snapshot --write` with a
    # real key), this must stay green, or the deployed banner would
    # silently warn on every page load.
    if not seed_snapshot.SNAPSHOT_PATH.exists():
        pytest.skip("seed_snapshot.json not committed yet -- written in Phase 10, right before deploy")
    _, _, _, meta = seed_snapshot.load_snapshot()
    assert seed_snapshot.is_stale(meta) is None


def test_load_snapshot_round_trips_invoices_audit_log_and_demo_records(tmp_path):
    path = tmp_path / "seed_snapshot.json"
    payload = _write_fake_snapshot(path)

    invoices, audit_log, ingestion_demo, meta = seed_snapshot.load_snapshot(path=path)

    assert invoices == payload["invoices"]
    assert audit_log == payload["audit_log"]
    assert ingestion_demo == payload["ingestion_demo"]
    assert meta.model == "openai/gpt-4o-mini"
    assert meta.provider == "live"


def test_snapshot_mode_fails_loudly_when_the_snapshot_file_is_missing(tmp_path):
    missing_path = tmp_path / "does_not_exist.json"
    with pytest.raises(RuntimeError, match="no snapshot file exists"):
        seed_snapshot.load_snapshot(path=missing_path)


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
    tampered_prompts["extraction_v2"] = "0" * 12  # deliberately wrong hash
    _write_fake_snapshot(path, golden_hash=seed_snapshot._current_golden_cases_hash(), prompt_versions=tampered_prompts)
    _, _, _, meta = seed_snapshot.load_snapshot(path=path)

    reason = seed_snapshot.is_stale(meta)
    assert reason is not None
    assert "extraction_v2" in reason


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
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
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
