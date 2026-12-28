"""Tests for app.py's FastAPI routes. Forces DEMO_FIXTURE_MODE=1 so the suite
never loads a real model — this is an integration test of the routes/wiring,
not of a live LLM.
"""
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("INVOICE_EXCEPTION_DESK_SKIP_DOTENV", "1")
    monkeypatch.setenv("DEMO_FIXTURE_MODE", "1")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    import importlib

    import app as app_module

    importlib.reload(app_module)  # re-run startup wiring fresh per test
    with TestClient(app_module.app) as c:
        yield c


def test_root_redirects_to_queue(client):
    response = client.get("/", follow_redirects=False)
    assert response.status_code in (301, 302, 307, 308)
    assert response.headers["location"] == "/queue"


def test_queue_lists_all_fifteen_invoices(client):
    response = client.get("/queue")
    assert response.status_code == 200
    assert response.text.count('role="row-link"') >= 15 or response.text.count("/invoice/") >= 15


def test_queue_shows_fixture_mode_banner_when_no_real_key(client):
    response = client.get("/queue")
    assert "fixture" in response.text.lower()


def test_queue_shows_each_vendor_name(client):
    response = client.get("/queue")
    assert "Anand Steel Traders" in response.text
    assert "Kaveri Auto Components" in response.text


def test_queue_shows_empty_state_when_no_invoices(client):
    # The approved wireframe has an explicit all-clear/empty-queue state
    # (templates/queue.html's .empty-state branch) that was built but never
    # exercised by any test, since seeding always loads 15 invoices.
    import app as app_module

    app_module.app.state.storage._invoices = []
    response = client.get("/queue")
    assert response.status_code == 200
    assert "All caught up" in response.text
    assert "No invoices in the queue" in response.text


def test_invoice_detail_renders_flagged_case(client):
    response = client.get("/invoice/exc-price-01")
    assert response.status_code == 200
    assert "price" in response.text.lower()
    assert "fixture-mode note" in response.text


def test_invoice_detail_renders_clean_case_with_disabled_actions(client):
    response = client.get("/invoice/clean-01")
    assert response.status_code == 200
    assert "disabled" in response.text


def test_invoice_detail_clean_case_shows_three_way_comparison(client):
    # clean-01: PO-4402, 280 units @ 444.64, 18.0% tax, GRN-9021-style receipt.
    # The reviewer must be able to see the invoice/PO/GRN numbers side by side
    # to actually verify "clean" rather than take it on faith.
    response = client.get("/invoice/clean-01")
    assert response.status_code == 200
    text = response.text
    assert "PO-4402" in text
    assert "444.64" in text  # invoice AND PO unit price, same value here
    assert "18.0" in text  # tax rate, invoice and PO
    assert "280" in text  # quantity, invoice/PO/GRN
    # the match detail string must show for clean invoices too, not just flagged ones
    assert "matched within tolerance" in text.lower()


def test_invoice_detail_price_mismatch_highlights_the_invoice_value(client):
    # exc-price-01: invoice 176.40 vs PO-4471's 168.00, 5% off (over the 2% tolerance).
    # Design language (approved mockup): mismatched invoice figures render in the
    # .bad-val red/bold style, not plain text indistinguishable from a match.
    response = client.get("/invoice/exc-price-01")
    assert response.status_code == 200
    assert 'class="mono bad-val">176.4<' in response.text


def test_invoice_detail_clean_case_has_no_bad_val_highlighting(client):
    response = client.get("/invoice/clean-01")
    assert response.status_code == 200
    assert "bad-val" not in response.text


def test_invoice_detail_missing_po_case_says_so_clearly(client):
    # exc-po-01 cites PO-4499, which is deliberately absent from the PO feed.
    response = client.get("/invoice/exc-po-01")
    assert response.status_code == 200
    assert "no purchase order" in response.text.lower()


def test_invoice_detail_manual_entry_case_shows_comparison_when_fields_exist(client):
    # exc-scan-01 is low-confidence, not a hard extraction failure, so fields
    # ARE populated even though it's routed to manual_entry — the comparison
    # should still render using those (uncertain) extracted values.
    response = client.get("/invoice/exc-scan-01")
    assert response.status_code == 200
    assert "PO-4530" in response.text


def test_invoice_detail_flagged_case_shows_the_real_source_citation(client):
    # D1: the citation must name the real PO, never the old fake "(source:
    # fixture)" label that only described where the explanation text came from.
    response = client.get("/invoice/exc-price-01")
    assert response.status_code == 200
    assert "Source: PO PO-4471 unit price line" in response.text
    assert "(source: fixture)" not in response.text
    assert "(source: llm)" not in response.text


def test_invoice_detail_manual_entry_case_shows_scan_source_citation(client):
    # exc-scan-01: a file/page + confidence citation, not a line reference —
    # the unreadable-scan case is by definition too degraded to point to a line.
    response = client.get("/invoice/exc-scan-01")
    assert response.status_code == 200
    assert "Source: Scanned PDF, page 1 (OCR confidence 0.29 avg)" in response.text


def test_invoice_detail_incomplete_extraction_shows_missing_tax_rate(client):
    storage = client.app.state.storage
    invoice = storage.get_invoice("clean-01")
    storage.update_invoice(
        "clean-01",
        {
            "status": "manual_entry",
            "exception_type": "incomplete_extraction",
            "fields": {**invoice["fields"], "tax_rate": None},
        },
    )
    response = client.get("/invoice/clean-01")
    assert response.status_code == 200
    assert "Not stated" in response.text
    assert "None%" not in response.text
    assert "A required field was not stated" in response.text


def test_invoice_detail_unknown_id_is_404(client):
    response = client.get("/invoice/does-not-exist")
    assert response.status_code == 404


def test_approve_flagged_invoice_updates_status(client):
    response = client.post("/invoice/exc-price-01/approve", follow_redirects=False)
    assert response.status_code in (302, 303, 307, 308)
    follow = client.get("/invoice/exc-price-01")
    assert "approved" in follow.text.lower()


def test_reject_flagged_invoice_updates_status(client):
    client.post("/invoice/exc-qty-01/reject", follow_redirects=False)
    follow = client.get("/invoice/exc-qty-01")
    assert "rejected" in follow.text.lower()


def test_comment_sets_pending_clarification(client):
    client.post("/invoice/exc-tax-01/comment", data={"text": "Please confirm the GST rate."}, follow_redirects=False)
    follow = client.get("/invoice/exc-tax-01")
    assert "pending" in follow.text.lower() or "clarification" in follow.text.lower()


def test_approve_already_resolved_invoice_is_rejected_not_silently_reapplied(client):
    client.post("/invoice/exc-price-01/approve")
    second = client.post("/invoice/exc-price-01/approve")
    assert second.status_code == 409


def test_approve_clean_invoice_is_rejected_nothing_to_approve(client):
    response = client.post("/invoice/clean-01/approve")
    assert response.status_code == 409


def test_scorecard_renders_straight_through_rate(client):
    response = client.get("/scorecard")
    assert response.status_code == 200
    assert "straight-through" in response.text.lower()


def test_scorecard_straight_through_rate_ignores_human_approved_exceptions(client):
    import re

    def stp(html: str) -> int:
        match = re.search(r'class="figure mono">(\d+)%</div>\s*<div class="label">Straight-through rate', html)
        assert match, html
        return int(match.group(1))

    before = stp(client.get("/scorecard").text)
    approve = client.post("/invoice/exc-price-01/approve", follow_redirects=False)
    assert approve.status_code == 303
    after = stp(client.get("/scorecard").text)
    assert after == before


def test_scorecard_labels_fixture_mode_accuracy_as_not_a_real_eval(client):
    response = client.get("/scorecard")
    # must never claim a real extraction-accuracy score while running on fixture data
    assert "fixture" in response.text.lower()


def test_scorecard_has_no_explanation_quality_in_fixture_mode(client):
    # Fixture mode never runs the judge (pipeline.py skips it for is_fixture
    # clients) — the scorecard must show the honest "not yet computed" hint,
    # never a fabricated percentage.
    response = client.get("/scorecard")
    assert "not yet computed" in response.text.lower()


def test_scorecard_aggregates_real_explanation_quality_scores_when_present(client):
    # Simulates what pipeline.py would have stored from a real (non-fixture)
    # judge pass, by writing scores directly into storage — exercises app.py's
    # aggregation logic independent of live-mode network calls.
    import app as app_module

    storage = app_module.app.state.storage
    storage.update_invoice("exc-price-01", {"explanation_quality_score": 1.0})
    storage.update_invoice("exc-qty-01", {"explanation_quality_score": 0.5})
    response = client.get("/scorecard")
    assert "75%" in response.text  # average of 1.0 and 0.5
    assert "not yet computed" not in response.text.lower()


def test_documents_page_shows_all_four_sample_documents(client):
    response = client.get("/documents")
    assert response.status_code == 200
    text = response.text
    assert "demo-po-clean" in text or "PO-9900" in text
    assert "Bluewave Components" in text
    assert "GRN-9900" in text


def test_documents_page_shows_ready_status_for_clean_samples(client):
    response = client.get("/documents")
    assert "ready" in response.text.lower()


def test_documents_page_shows_unverified_status_for_garbled_samples(client):
    response = client.get("/documents")
    assert "unverified" in response.text.lower()


def test_documents_page_includes_hold_on_wait_state(client):
    # Uploads are a blocking POST that can take tens of seconds to over a
    # minute. The idle Documents screen must already contain the hold-on
    # wait copy, duration hint, and no-JS fallback so a submit can switch
    # to that state instead of looking frozen.
    response = client.get("/documents")
    assert response.status_code == 200
    text = response.text
    lowered = text.lower()
    assert 'id="ingest-wait"' in text
    assert "hold on" in lowered
    assert "keep this tab open" in lowered
    assert "can take a minute" in lowered
    assert "stay still until ingestion finishes" in lowered
    assert 'name="viewport"' in client.get("/queue").text
    assert 'role="status"' in text
    assert "aria-live" in lowered


def test_submit_document_rejects_unknown_doc_type(client):
    response = client.post(
        "/documents/submit",
        data={"doc_type": "sales_order"},
        files={"file": ("test.txt", b"some text", "text/plain")},
    )
    assert response.status_code == 400


def test_submit_document_real_text_file_shows_a_result_not_a_crash(client):
    # Fixture mode's FixtureLLMClient only recognizes pre-registered golden
    # prompts, so a genuinely new uploaded document's extraction call itself
    # fails here ("parse_exception") before confidence is ever consulted --
    # real submission is a live/local-mode feature. The point of this test
    # is that it degrades honestly (200, a shown result), never a 500. The
    # confidence_unavailable path specifically is covered by the next test,
    # with a real LLM client standing in so extraction succeeds.
    response = client.post(
        "/documents/submit",
        data={"doc_type": "po"},
        files={"file": ("new_po.txt", b"PURCHASE ORDER\nPO Number: PO-UPLOAD-01\nVendor: Upload Test\n", "text/plain")},
    )
    assert response.status_code == 200
    assert "unverified" in response.text.lower()
    assert "parse exception" in response.text.lower()


def test_submit_document_non_pdf_upload_is_unverified_for_confidence_unavailable_not_parse_failure(client):
    # Same .txt upload, but with extraction forced to succeed (a real LLM
    # client standing in for FixtureLLMClient's unknown-prompt failure) --
    # isolates the actual behavior under test: Docling's SimplePipeline
    # (DOCX/TXT/HTML/...) never populates ConfidenceReport, so this format
    # must come back unverified/confidence_unavailable on its own, not
    # merely because fixture mode didn't recognize the prompt.
    import json

    import app as app_module
    from llm.llm_client import FakeLLMClient

    app_module.app.state.llm = FakeLLMClient(
        response=json.dumps(
            {"po_number": "PO-UPLOAD-02", "vendor": "Upload Test", "quantity": 1, "unit_price": 1.0, "tax_rate": 0.0}
        )
    )
    response = client.post(
        "/documents/submit",
        data={"doc_type": "po"},
        files={"file": ("new_po.txt", b"PURCHASE ORDER\nPO Number: PO-UPLOAD-02\nVendor: Upload Test\n", "text/plain")},
    )
    assert response.status_code == 200
    assert "unverified" in response.text.lower()
    assert "confidence_unavailable" in response.text.lower() or "confidence unavailable" in response.text.lower()
    assert "PO-UPLOAD-02" not in app_module.app.state.pos


def test_submit_document_corrupt_file_shows_a_clear_error_not_a_crash(client):
    response = client.post(
        "/documents/submit",
        data={"doc_type": "po"},
        files={"file": ("broken.pdf", b"not actually a pdf", "application/pdf")},
    )
    assert response.status_code == 200
    assert "could not read" in response.text.lower()


def test_fonts_are_self_hosted_not_fetched_from_a_cdn():
    # T10 regression: the font-family declarations existed with no actual
    # font file anywhere in the repo (silent fallback to the next stack
    # entry on any machine without Inter/JetBrains Mono pre-installed).
    # Guards both directions: real @font-face rules exist, and nothing
    # fetches from a font CDN at runtime.
    from paths import STATIC_DIR

    css = (STATIC_DIR / "style.css").read_text(encoding="utf-8")
    assert "@font-face" in css
    assert "/static/fonts/" in css
    for forbidden in ("fonts.googleapis.com", "fonts.gstatic.com", "cdn.jsdelivr.net"):
        assert forbidden not in css
    for font_file in ("inter-400.woff2", "inter-600.woff2", "inter-700.woff2", "jetbrains-mono-400.woff2"):
        assert (STATIC_DIR / "fonts" / font_file).exists(), f"missing {font_file}"


def test_runbook_renders_failure_modes(client):
    response = client.get("/runbook")
    assert response.status_code == 200
    assert "unreadable scan" in response.text.lower()
    assert "missing po" in response.text.lower()


def test_no_startup_error_without_key_when_fixture_mode_set(client):
    # fixture exists only to prove the app module imported/started cleanly
    assert client.get("/queue").status_code == 200


def test_no_explicit_provider_defaults_to_local_openvino_phi4(monkeypatch):
    # No LLM_PROVIDER, no DEMO_FIXTURE_MODE: there is no external-routing
    # path left to fall back to, so the system runs the local model by
    # default. Calls _build_llm_and_mode() directly (never _build_app()/
    # TestClient here) -- OpenVINOClient's model load is lazy, deferred to
    # its first complete() call, so constructing it is cheap and never
    # actually loads the real Phi-4 weights in this test.
    monkeypatch.setenv("INVOICE_EXCEPTION_DESK_SKIP_DOTENV", "1")
    monkeypatch.delenv("DEMO_FIXTURE_MODE", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    import app as app_module

    llm, mode, model = app_module._build_llm_and_mode()
    assert mode == "local"
    assert "phi4" in model.lower().replace("-", "")
    assert llm.device == "CPU"


def test_explicit_ollama_provider_is_used(monkeypatch):
    monkeypatch.setenv("INVOICE_EXCEPTION_DESK_SKIP_DOTENV", "1")
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LOCAL_MODEL", "qwen3.5:0.8b")
    monkeypatch.delenv("DEMO_FIXTURE_MODE", raising=False)
    import app as app_module

    llm, mode, model = app_module._build_llm_and_mode()
    assert mode == "local"
    assert model == "qwen3.5:0.8b"
    assert llm.model == "qwen3.5:0.8b"
    assert llm.base_url.startswith("http://127.0.0.1:11434")


def test_openvino_provider_selects_npu_client(monkeypatch):
    monkeypatch.setenv("INVOICE_EXCEPTION_DESK_SKIP_DOTENV", "1")
    monkeypatch.setenv("LLM_PROVIDER", "openvino")
    monkeypatch.setenv("LOCAL_MODEL", "models/openvino/TinyLlama-1.1B-Chat-v1.0-int4-ov")
    monkeypatch.setenv("LOCAL_DEVICE", "NPU")
    monkeypatch.delenv("DEMO_FIXTURE_MODE", raising=False)
    import app as app_module

    llm, mode, model = app_module._build_llm_and_mode()
    assert mode == "local"
    assert "NPU" in model
    assert llm.device == "NPU"
    assert llm.model.endswith("TinyLlama-1.1B-Chat-v1.0-int4-ov")


def test_openvino_provider_selects_cpu_client(monkeypatch):
    # Regression test for the Dockerfile's production default (LLM_PROVIDER=
    # openvino, LOCAL_DEVICE=CPU, LOCAL_MODEL=/opt/models/phi4-mini-ov) --
    # this device value was never exercised anywhere before (only NPU, in
    # test_openvino_provider_selects_npu_client above). Confirms the
    # resolver passes LOCAL_DEVICE=CPU through unchanged; the resolver
    # itself needed no code change for this, only the Dockerfile's env
    # defaults did.
    monkeypatch.setenv("INVOICE_EXCEPTION_DESK_SKIP_DOTENV", "1")
    monkeypatch.setenv("LLM_PROVIDER", "openvino")
    monkeypatch.setenv("LOCAL_MODEL", "models/openvino/Phi-4-mini-instruct-int4-gq-ov")
    monkeypatch.setenv("LOCAL_DEVICE", "CPU")
    monkeypatch.delenv("DEMO_FIXTURE_MODE", raising=False)
    import app as app_module

    llm, mode, model = app_module._build_llm_and_mode()
    assert mode == "local"
    assert "CPU" in model
    assert llm.device == "CPU"
    assert llm.model.endswith("Phi-4-mini-instruct-int4-gq-ov")


def test_is_local_phi4_matches_the_docker_production_dir_name():
    # Dockerfile's actual production value: LOCAL_MODEL=/opt/models/phi4-mini-ov
    import app as app_module

    assert app_module._is_local_phi4("phi4-mini-ov on CPU") is True


def test_is_local_phi4_matches_the_full_huggingface_export_name():
    import app as app_module

    assert app_module._is_local_phi4("Phi-4-mini-instruct-int4-gq-ov on CPU") is True


def test_is_local_phi4_matches_the_ollama_tag():
    import app as app_module

    assert app_module._is_local_phi4("phi4-mini") is True


def test_is_local_phi4_false_for_a_different_local_model_family():
    import app as app_module

    assert app_module._is_local_phi4("TinyLlama-1.1B-Chat-v1.0-int4-ov on NPU") is False
    assert app_module._is_local_phi4("qwen3.5:0.8b") is False


def test_is_local_phi4_false_for_none():
    import app as app_module

    assert app_module._is_local_phi4(None) is False


def test_mode_banner_says_committed_for_a_local_phi4_model(client):
    # The mode banner must call out the exact model family committed into
    # seed_snapshot.json and baked into the Cloud Run image -- "Committed
    # mode", not the generic "Local mode" every other local model gets.
    import app as app_module

    app_module.app.state.mode = "local"
    app_module.app.state.model_name = "phi4-mini-ov on CPU"
    response = client.get("/queue")
    assert "Committed mode" in response.text
    assert "phi4-mini-ov on CPU" in response.text


def test_mode_banner_still_says_local_mode_for_a_non_phi4_local_model(client):
    import app as app_module

    app_module.app.state.mode = "local"
    app_module.app.state.model_name = "TinyLlama-1.1B-Chat-v1.0-int4-ov on NPU"
    response = client.get("/queue")
    assert "Local mode" in response.text
    assert "Committed mode" not in response.text


def test_unknown_llm_provider_raises(monkeypatch):
    monkeypatch.setenv("INVOICE_EXCEPTION_DESK_SKIP_DOTENV", "1")
    monkeypatch.setenv("LLM_PROVIDER", "not-a-provider")
    import app as app_module

    with pytest.raises(RuntimeError, match="Unknown LLM_PROVIDER"):
        app_module._build_llm_and_mode()


def test_unknown_seed_source_raises(monkeypatch):
    monkeypatch.setenv("INVOICE_EXCEPTION_DESK_SKIP_DOTENV", "1")
    monkeypatch.setenv("DEMO_FIXTURE_MODE", "1")
    monkeypatch.setenv("SEED_SOURCE", "not-a-source")
    import importlib

    import app as app_module

    with pytest.raises(RuntimeError, match="Unknown SEED_SOURCE"):
        importlib.reload(app_module)


def test_approve_action_on_an_unknown_invoice_id_is_404(client):
    response = client.post("/invoice/does-not-exist/approve")
    assert response.status_code == 404


def test_build_comparison_reports_fields_missing_without_a_po_or_grn_lookup():
    # A hard parse exception (not low_confidence) leaves routing.fields None,
    # so the manual_entry record has no fields at all -- _build_comparison
    # must degrade to a flag rather than KeyError on a missing "po_reference".
    import app as app_module

    comparison = app_module._build_comparison({"fields": None}, pos={}, grns={})
    assert comparison == {"fields_missing": True, "po": None, "grn": None, "po_missing": False, "grn_missing": False}


def test_scorecard_computes_a_real_extraction_accuracy_in_local_mode(client):
    # FixtureLLMClient's canned responses are each case's own ground truth, so
    # every invoice's fields match its golden case exactly -- forcing
    # mode="local" exercises the real score_extraction_accuracy aggregation
    # (app.py's only local-mode-gated branch) without a live model call, and
    # the expected result is an exact 100%.
    import app as app_module

    app_module.app.state.mode = "local"
    response = client.get("/scorecard")
    assert response.status_code == 200
    assert "100%" in response.text
