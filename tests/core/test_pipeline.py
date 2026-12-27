"""Tests for pipeline.py — the orchestration that turns a GoldenCase into a
stored invoice record. Written before the implementation (TDD).
"""
import json

import pytest

from core.pipeline import build_fixture_responses, process_invoice, seed_all
from core.storage import Storage
from evaluation.golden_set import load_golden_cases, load_goods_receipts, load_purchase_orders, load_seed_audit_log
from llm.llm_client import FixtureLLMClient


class LiveStyleFixtureLLM(FixtureLLMClient):
    """Test double only: reuses FixtureLLMClient's exact-match lookup (so tests
    stay deterministic, no real network call) but presents as a non-fixture
    client (is_fixture=False) to exercise the 'real LLM' code path — e.g. the
    judge-grading step, which fixture mode deliberately skips to control cost
    and avoid judging a canned placeholder explanation."""

    is_fixture = False


@pytest.fixture
def storage(tmp_path):
    s = Storage(invoices_path=tmp_path / "invoices.json", audit_log_path=tmp_path / "audit_log.json")
    seed_log = [e.model_dump() for e in load_seed_audit_log()]
    s.seed(invoices=[], audit_log=seed_log)
    return s


@pytest.fixture
def pos_grns():
    pos = {po.po_number: po for po in load_purchase_orders()}
    grns = {grn.po_number: grn for grn in load_goods_receipts()}
    return pos, grns


@pytest.fixture
def fixture_llm():
    responses = build_fixture_responses(load_golden_cases())
    return FixtureLLMClient(responses=responses)


def test_clean_case_produces_a_clean_record(storage, pos_grns, fixture_llm):
    pos, grns = pos_grns
    case = next(c for c in load_golden_cases() if c.id == "clean-01")
    record = process_invoice(case, llm=fixture_llm, pos=pos, grns=grns, storage=storage)
    assert record["status"] == "clean"
    assert record["exception_type"] is None
    assert record["explanation"] is None
    assert record["vendor"] == "Anand Steel Traders"
    assert record["source_ref"] == ""  # never rendered — no explanation exists to cite it


def test_flagged_case_produces_an_explanation(storage, pos_grns, fixture_llm):
    pos, grns = pos_grns
    case = next(c for c in load_golden_cases() if c.id == "exc-price-01")
    record = process_invoice(case, llm=fixture_llm, pos=pos, grns=grns, storage=storage)
    assert record["status"] == "flagged"
    assert record["exception_type"] == "price_mismatch"
    assert record["explanation"]
    assert record["explanation_source"] == "fixture"


def test_flagged_case_source_ref_names_the_real_po_not_a_fixture_label(storage, pos_grns, fixture_llm):
    # D1: explanation_source ("fixture"/"llm") describes WHERE the explanation
    # text came from, never a citation. source_ref is the real citation, built
    # by match.py from the actual PO data regardless of fixture/live mode.
    pos, grns = pos_grns
    case = next(c for c in load_golden_cases() if c.id == "exc-price-01")
    record = process_invoice(case, llm=fixture_llm, pos=pos, grns=grns, storage=storage)
    assert record["source_ref"] == "PO PO-4471 unit price line"


def test_parse_exception_on_the_scan_case_is_stored_as_unreadable_scan(storage, pos_grns):
    from llm.llm_client import FakeLLMClient

    pos, grns = pos_grns
    case = next(c for c in load_golden_cases() if c.id == "exc-scan-01")
    record = process_invoice(case, llm=FakeLLMClient(response="not json"), pos=pos, grns=grns, storage=storage)
    assert record["status"] == "manual_entry"
    assert record["exception_type"] == "unreadable_scan"
    assert record["fields"] is None


def test_unreadable_scan_case_source_ref_cites_page_and_confidence(storage, pos_grns, fixture_llm):
    pos, grns = pos_grns
    case = next(c for c in load_golden_cases() if c.id == "exc-scan-01")
    record = process_invoice(case, llm=fixture_llm, pos=pos, grns=grns, storage=storage)
    assert record["source_ref"] == "Scanned PDF, page 1 (OCR confidence 0.29 avg)"


def test_fixture_mode_never_judges_explanation_quality(storage, pos_grns, fixture_llm):
    # Judging a canned placeholder explanation would be meaningless and would
    # burn an extra (unavailable, since FixtureLLMClient is exact-match-only)
    # LLM call — fixture mode must skip the judge entirely, honestly leaving
    # this field unset rather than fabricating a score.
    pos, grns = pos_grns
    case = next(c for c in load_golden_cases() if c.id == "exc-price-01")
    record = process_invoice(case, llm=fixture_llm, pos=pos, grns=grns, storage=storage)
    assert record["explanation_quality_score"] is None


def test_clean_case_has_no_explanation_quality_score(storage, pos_grns, fixture_llm):
    pos, grns = pos_grns
    case = next(c for c in load_golden_cases() if c.id == "clean-01")
    record = process_invoice(case, llm=fixture_llm, pos=pos, grns=grns, storage=storage)
    assert record["explanation_quality_score"] is None


def test_non_fixture_llm_gets_explanation_judged(storage, pos_grns):
    # exc-price-01: PO-4471 unit_price=168.00, invoice unit_price=176.40 ->
    # deviation = 8.40/168.00 = exactly 5.0%, so match.py's detail string is
    # fully deterministic and known up front here.
    pos, grns = pos_grns
    case = next(c for c in load_golden_cases() if c.id == "exc-price-01")
    match_detail = "Invoice unit price 176.4 deviates 5.0% from PO price 168.0 (tolerance 2%)."
    source_ref = "PO PO-4471 unit price line"
    explainer_prompt = (
        f"Exception type: price_mismatch\n"
        f"Detail: {match_detail}\n"
        f"Source reference: {source_ref}\n"
        f"Invoice fields: {case.expected.model_dump_json()}"
    )
    judge_prompt = f"Ground-truth match detail: {match_detail}\nGround-truth source reference: {source_ref}\n\nExplanation note to grade: FIXED EXPLANATION TEXT"
    llm = LiveStyleFixtureLLM(responses={
        case.raw_text: json.dumps(case.expected.model_dump()),
        explainer_prompt: "FIXED EXPLANATION TEXT",
        judge_prompt: '{"correct_figures": true, "genuine_source_reference": true, "actionable_suggestion": true, "plain_english_tone": true}',
    })
    record = process_invoice(case, llm=llm, pos=pos, grns=grns, storage=storage)
    assert record["explanation_source"] == "llm"
    assert record["explanation_quality_score"] == pytest.approx(1.0)


def test_judge_failure_leaves_score_none_without_crashing(storage, pos_grns):
    pos, grns = pos_grns
    case = next(c for c in load_golden_cases() if c.id == "exc-price-01")
    match_detail = "Invoice unit price 176.4 deviates 5.0% from PO price 168.0 (tolerance 2%)."
    source_ref = "PO PO-4471 unit price line"
    explainer_prompt = (
        f"Exception type: price_mismatch\n"
        f"Detail: {match_detail}\n"
        f"Source reference: {source_ref}\n"
        f"Invoice fields: {case.expected.model_dump_json()}"
    )
    judge_prompt = f"Ground-truth match detail: {match_detail}\nGround-truth source reference: {source_ref}\n\nExplanation note to grade: FIXED EXPLANATION TEXT"
    llm = LiveStyleFixtureLLM(responses={
        case.raw_text: json.dumps(case.expected.model_dump()),
        explainer_prompt: "FIXED EXPLANATION TEXT",
        judge_prompt: "not valid json",  # malformed judge output
    })
    record = process_invoice(case, llm=llm, pos=pos, grns=grns, storage=storage)
    assert record["explanation"] == "FIXED EXPLANATION TEXT"  # explanation itself still succeeded
    assert record["explanation_quality_score"] is None  # judging failed gracefully, no crash


def test_unreadable_scan_case_produces_manual_entry_record(storage, pos_grns, fixture_llm):
    pos, grns = pos_grns
    case = next(c for c in load_golden_cases() if c.id == "exc-scan-01")
    record = process_invoice(case, llm=fixture_llm, pos=pos, grns=grns, storage=storage)
    assert record["status"] == "manual_entry"
    assert record["exception_type"] == "unreadable_scan"


def test_every_record_has_an_id_matching_the_case(storage, pos_grns, fixture_llm):
    pos, grns = pos_grns
    for case in load_golden_cases():
        record = process_invoice(case, llm=fixture_llm, pos=pos, grns=grns, storage=storage)
        assert record["id"] == case.id


def test_seed_all_processes_every_case_in_order_and_stores_them(storage, pos_grns, fixture_llm):
    pos, grns = pos_grns
    cases = load_golden_cases()
    seed_all(cases, llm=fixture_llm, pos=pos, grns=grns, storage=storage)
    invoices = storage.list_invoices()
    assert len(invoices) == 15
    assert [i["id"] for i in invoices] == [c.id for c in cases]


def test_seed_all_duplicate_case_is_flagged_against_seeded_history(storage, pos_grns, fixture_llm):
    pos, grns = pos_grns
    seed_all(load_golden_cases(), llm=fixture_llm, pos=pos, grns=grns, storage=storage)
    dup_record = storage.get_invoice("exc-dup-01")
    assert dup_record["status"] == "flagged"
    assert dup_record["exception_type"] == "duplicate_invoice"


def test_build_fixture_responses_covers_every_case_including_flagged_explanations():
    cases = load_golden_cases()
    responses = build_fixture_responses(cases)
    # one extraction response per case, plus one explainer response per case that
    # reaches match.py and gets flagged there (unreadable_scan never reaches
    # match.py — it's routed to manual_entry upstream in extraction.py, so it
    # gets no explainer entry here).
    match_flagged_count = sum(
        1 for c in cases if c.exception_type.value not in ("clean", "unreadable_scan")
    )
    assert len(responses) == len(cases) + match_flagged_count
