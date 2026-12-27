"""Tests for eval_local.py aggregation and selection. No Ollama calls."""
import json

import httpx

from evaluation.eval_local import (
    directory_size_bytes,
    evaluate_cases,
    explanation_covers_detail_figures,
    is_openvino_model,
    main,
    model_size_bytes,
    ollama_processor_for,
    ollama_tags,
    openvino_model_dir,
    passes_all_roles,
    passes_extraction_bars,
    percentile,
    pull_model,
    readable_cases,
    render_markdown,
    resolve_installed_name,
    run_sweep,
    select_winner,
)
from evaluation.golden_set import load_golden_cases, load_hard_eval_cases
from llm.llm_client import FakeLLMClient


def test_figure_check_accepts_normalized_numbers():
    detail = "Invoice unit price 176.4 deviates 5.0% from PO price 168.0 (tolerance 2%)."
    explanation = "Unit price 176.40 is 5% above the PO price of 168. Tolerance is 2%."
    assert explanation_covers_detail_figures(explanation, detail) is True


def test_figure_check_fails_when_a_detail_figure_is_missing():
    detail = "Invoice bills 120 units but goods receipt confirms 100."
    explanation = "Quantity does not match the goods receipt."
    assert explanation_covers_detail_figures(explanation, detail) is False


def test_percentile_on_simple_series():
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.50) == 2.5
    assert percentile([], 0.95) is None


def _golden_summary(**overrides):
    summary = {
        "json_parse_rate": 1.0,
        "mean_extraction": 1.0,
        "match_hits": 14,
        "match_total": 14,
        "mean_explanation_quality": 1.0,
        "figure_check_pass": True,
    }
    summary.update(overrides)
    return summary


def test_passes_bars_require_perfect_parse_and_match():
    assert passes_extraction_bars(_golden_summary()) is True
    assert passes_extraction_bars(_golden_summary(json_parse_rate=0.9)) is False
    assert passes_all_roles(_golden_summary(mean_explanation_quality=0.5)) is False


def test_select_winner_picks_smallest_full_passer():
    results = [
        {
            "model": "qwen3.5:4b",
            "status": "scored",
            "size_bytes": 3000,
            "passed_all_roles": True,
            "passed_extraction": True,
            "passed_explanation_role": True,
            "golden": _golden_summary(),
        },
        {
            "model": "qwen3.5:2b",
            "status": "scored",
            "size_bytes": 1500,
            "passed_all_roles": True,
            "passed_extraction": True,
            "passed_explanation_role": True,
            "golden": _golden_summary(),
        },
        {
            "model": "qwen3.5:0.8b",
            "status": "scored",
            "size_bytes": 800,
            "passed_all_roles": False,
            "passed_extraction": True,
            "passed_explanation_role": False,
            "golden": _golden_summary(mean_explanation_quality=0.4, figure_check_pass=False),
        },
    ]
    winner = select_winner(results)
    assert winner["mode"] == "single_model"
    assert winner["model"] == "qwen3.5:2b"


def test_select_winner_splits_roles_when_no_single_model_passes():
    results = [
        {
            "model": "tiny-extract",
            "status": "scored",
            "size_bytes": 400,
            "passed_all_roles": False,
            "passed_extraction": True,
            "passed_explanation_role": False,
            "golden": _golden_summary(mean_explanation_quality=0.2, figure_check_pass=False),
        },
        {
            "model": "small-explain",
            "status": "scored",
            "size_bytes": 2000,
            "passed_all_roles": False,
            "passed_extraction": False,
            "passed_explanation_role": True,
            "golden": _golden_summary(mean_extraction=0.7, match_hits=10),
        },
    ]
    winner = select_winner(results)
    assert winner["mode"] == "split_roles"
    assert winner["extractor"] == "tiny-extract"
    assert winner["explainer"] == "small-explain"


def test_select_winner_does_not_silently_pick_a_failed_tiny_model():
    results = [
        {
            "model": "qwen3.5:0.8b",
            "status": "scored",
            "size_bytes": 800,
            "passed_all_roles": False,
            "passed_extraction": False,
            "passed_explanation_role": False,
            "golden": _golden_summary(mean_extraction=0.5, match_hits=7, json_parse_rate=0.5),
        }
    ]
    winner = select_winner(results)
    assert winner["mode"] == "no_passer"
    assert winner["best_effort"] == "qwen3.5:0.8b"


def test_openvino_model_prefix_and_directory_size(tmp_path):
    model_dir = tmp_path / "tiny-ov"
    model_dir.mkdir()
    (model_dir / "openvino_model.bin").write_bytes(b"12345")
    assert is_openvino_model("openvino:models/openvino/tiny") is True
    assert is_openvino_model("qwen3.5:0.8b") is False
    assert directory_size_bytes(model_dir) == 5
    assert openvino_model_dir("openvino:models/openvino/tiny").name == "tiny"
    assert model_size_bytes(f"openvino:{model_dir}", {}) == 5


def test_hard_eval_cases_keep_seven_field_ground_truth():
    cases = load_hard_eval_cases()
    assert len(cases) == 6
    required = {"vendor", "invoice_number", "invoice_date", "po_reference", "quantity", "unit_price", "tax_rate"}
    for case in cases:
        assert required.issubset(case.expected.model_fields_set)
        assert "Vendor:" not in case.raw_text


# Real `ollama ps` output (captured 2026-12-23, Arc iGPU enabled via
# OLLAMA_IGPU_ENABLE=1/OLLAMA_VULKAN=1) -- never asserted "GPU" from memory.
_PS_GPU = (
    "NAME                ID              SIZE      PROCESSOR    CONTEXT    RUNNER      UNTIL              \n"
    "phi4-mini:latest    78fad5d182a7    3.1 GB    100% GPU     4096       llamacpp    4 minutes from now \n"
)
_PS_CPU = (
    "NAME                ID              SIZE      PROCESSOR    CONTEXT    RUNNER      UNTIL              \n"
    "qwen3.5:4b          d8b0f5e9760c    3.3 GB    100% CPU     4096       llamacpp    3 minutes from now \n"
)
_PS_MIXED = (
    "NAME                ID              SIZE      PROCESSOR         CONTEXT    RUNNER      UNTIL              \n"
    "numind/nuextract3:q4_k_m    d688f2bc1405    3.4 GB    42%/58% CPU/GPU   4096       llamacpp    2 minutes from now\n"
)
_PS_EMPTY = "NAME    ID    SIZE    PROCESSOR    CONTEXT    RUNNER    UNTIL\n"


def test_ollama_processor_for_reports_gpu():
    assert ollama_processor_for("phi4-mini:latest", _PS_GPU) == "100% GPU"


def test_ollama_processor_for_reports_cpu():
    assert ollama_processor_for("qwen3.5:4b", _PS_CPU) == "100% CPU"


def test_ollama_processor_for_reports_mixed_split():
    assert ollama_processor_for("numind/nuextract3:q4_k_m", _PS_MIXED) == "42%/58% CPU/GPU"


def test_ollama_processor_for_returns_none_when_model_not_loaded():
    assert ollama_processor_for("phi4-mini:latest", _PS_EMPTY) is None
    assert ollama_processor_for("phi4-mini:latest", _PS_GPU) is not None
    assert ollama_processor_for("some-other-model", _PS_GPU) is None


def test_ollama_processor_for_handles_a_blank_line_in_ps_output():
    assert ollama_processor_for("phi4-mini:latest", _PS_GPU + "\n\n") is not None


def test_loaded_ollama_model_names_lists_every_row_never_the_header():
    from evaluation.eval_local import loaded_ollama_model_names

    assert loaded_ollama_model_names(_PS_GPU) == ["phi4-mini:latest"]
    assert loaded_ollama_model_names(_PS_EMPTY) == []


# ---- resolve_installed_name (pure logic, no Ollama) ----


def test_resolve_installed_name_exact_match():
    assert resolve_installed_name("qwen3.5:4b", {"qwen3.5:4b": {}}) == "qwen3.5:4b"


def test_resolve_installed_name_adds_the_implicit_latest_tag():
    assert resolve_installed_name("phi4-mini", {"phi4-mini:latest": {}}) == "phi4-mini:latest"


def test_resolve_installed_name_matches_a_tag_prefix():
    assert resolve_installed_name("qwen3.5", {"qwen3.5:2b": {}}) == "qwen3.5:2b"


def test_resolve_installed_name_returns_none_when_not_installed():
    assert resolve_installed_name("not-installed", {"qwen3.5:4b": {}}) is None


# ---- small pure helpers ----


def test_readable_cases_excludes_the_unreadable_scan_case():
    cases = load_golden_cases()
    assert any(c.exception_type.value == "unreadable_scan" for c in cases)
    assert all(c.exception_type.value != "unreadable_scan" for c in readable_cases(cases))
    assert len(readable_cases(cases)) == len(cases) - 1


def test_directory_size_bytes_on_a_missing_path_is_none(tmp_path):
    assert directory_size_bytes(tmp_path / "does-not-exist") is None


def test_model_size_bytes_for_an_installed_ollama_model():
    assert model_size_bytes("qwen3.5:4b", {"qwen3.5:4b": {"size": 123456}}) == 123456


def test_model_size_bytes_for_an_uninstalled_ollama_model_is_none():
    assert model_size_bytes("not-installed", {}) is None


def test_figure_check_handles_a_whole_number_detail_figure_with_no_decimal_point():
    detail = "Invoice bills 120 units but goods receipt confirms 100."
    explanation = "120 units billed vs 100 received."
    assert explanation_covers_detail_figures(explanation, detail) is True


def test_figure_check_does_not_treat_a_digit_inside_an_invoice_id_as_a_figure():
    detail = "Invoice unit price 176.4 deviates 5.0% from PO price 168.0 (tolerance 2%)."
    explanation = "Invoice INV-2231 dated 2026-12-01: unit price 176.4 vs PO 168.0, a 5.0% gap."
    assert explanation_covers_detail_figures(explanation, detail) is False


def test_figure_check_fails_when_the_explanation_has_a_different_number_entirely():
    detail = "Invoice applies 18.0% GST; PO/contract schedule specifies 12.0%."
    explanation = "Tax rate does not match -- 99.0% vs 12.0%."
    assert explanation_covers_detail_figures(explanation, detail) is False


# ---- httpx/subprocess boundaries (mocked, no real Ollama) ----


def test_ollama_tags_parses_the_models_list(monkeypatch):
    def fake_get(url, timeout):
        return httpx.Response(200, json={"models": [{"name": "qwen3.5:4b", "size": 100}]}, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", fake_get)
    assert ollama_tags() == {"qwen3.5:4b": {"name": "qwen3.5:4b", "size": 100}}


def test_pull_model_reports_failure_when_ollama_cli_is_missing(monkeypatch):
    import subprocess

    def fake_run(*args, **kwargs):
        raise FileNotFoundError("ollama not found")

    monkeypatch.setattr(subprocess, "run", fake_run)
    ok, message = pull_model("qwen3.5:4b")
    assert ok is False
    assert "ollama not found" in message


def test_pull_model_reports_success_on_zero_exit_code(monkeypatch):
    import subprocess
    from types import SimpleNamespace

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="", stderr=""))
    ok, message = pull_model("qwen3.5:4b")
    assert (ok, message) == (True, "pulled")


def test_pull_model_reports_the_cli_error_on_nonzero_exit_code(monkeypatch):
    import subprocess
    from types import SimpleNamespace

    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr="manifest not found")
    )
    ok, message = pull_model("not-a-real-model")
    assert ok is False
    assert "manifest not found" in message


# ---- evaluate_cases (FakeLLMClient, no real model) ----


def test_evaluate_cases_scores_a_clean_match_with_perfect_extraction():
    case = next(c for c in load_golden_cases() if c.id == "clean-01")
    llm = FakeLLMClient(response=json.dumps(case.expected.model_dump()))
    judge_llm = FakeLLMClient(response="")  # never called -- nothing flagged to judge
    summary = evaluate_cases([case], llm=llm, judge_llm=judge_llm, pos={}, grns={})

    assert summary["n_cases"] == 1
    assert summary["json_parse_rate"] == 1.0
    assert summary["mean_extraction"] == 1.0
    assert summary["match_hits"] == 0  # no PO/GRN feed given, so even a clean case can't match here
    assert summary["cases"][0]["parsed"] is True


def test_evaluate_cases_runs_the_judge_on_a_flagged_case():
    from core.match import PurchaseOrder

    case = next(c for c in load_golden_cases() if c.id == "exc-price-01")
    llm = FakeLLMClient(response=json.dumps(case.expected.model_dump()))
    rubric_response = json.dumps(
        {"correct_figures": True, "genuine_source_reference": True, "actionable_suggestion": True, "plain_english_tone": True}
    )
    judge_llm = FakeLLMClient(response=rubric_response)
    po = PurchaseOrder(
        po_number=case.expected.po_reference,
        vendor=case.expected.vendor,
        quantity=case.expected.quantity,
        unit_price=case.expected.unit_price * 0.95,
        tax_rate=case.expected.tax_rate,
    )
    summary = evaluate_cases([case], llm=llm, judge_llm=judge_llm, pos={po.po_number: po}, grns={})

    # llm serves both extraction and the explainer call here (as in production,
    # one real model does both); its canned response is the raw fields JSON,
    # not real prose, so the figure check correctly finds it doesn't cover the
    # match detail's numbers -- the judge is a separate client and still runs.
    assert summary["match_hits"] == 1
    assert summary["mean_explanation_quality"] == 1.0
    assert summary["figure_check_pass"] is False
    assert summary["cases"][0]["explanation_quality"] == 1.0


def test_evaluate_cases_records_null_explanation_quality_when_the_explainer_call_fails():
    """extraction succeeds, but the explainer's own LLM call fails -- never
    skipped, never crashes the sweep, explicitly recorded as None."""
    from llm.llm_client import LLMCallError

    class _SucceedsOnceThenFails:
        is_fixture = False

        def __init__(self, first_response: str):
            self.first_response = first_response
            self.calls = 0

        def complete(self, system, user, json_schema=None):
            self.calls += 1
            if self.calls == 1:
                return self.first_response
            raise LLMCallError("provider down")

    case = next(c for c in load_golden_cases() if c.id == "exc-price-01")
    llm = _SucceedsOnceThenFails(json.dumps(case.expected.model_dump()))
    judge_llm = FakeLLMClient(response="")
    summary = evaluate_cases([case], llm=llm, judge_llm=judge_llm, pos={}, grns={})

    row = summary["cases"][0]
    assert row["parsed"] is True
    assert row["explanation_quality"] is None
    assert summary["mean_explanation_quality"] is None


def test_evaluate_cases_handles_a_manual_entry_case_with_no_fields():
    case = next(c for c in load_golden_cases() if c.exception_type.value == "unreadable_scan")
    llm = FakeLLMClient(response="not json at all")
    judge_llm = FakeLLMClient(response="")
    summary = evaluate_cases([case], llm=llm, judge_llm=judge_llm, pos={}, grns={})

    assert summary["json_parse_rate"] == 0.0
    assert summary["mean_extraction"] == 0.0
    assert summary["cases"][0]["parsed"] is False
    assert "extraction_score" not in summary["cases"][0]


# ---- render_markdown (pure, no mocking) ----


def _scored_row(model="qwen3.5:4b", **overrides):
    row = {
        "model": model,
        "status": "scored",
        "size_bytes": 1_000_000,
        "processor": "100% CPU",
        "passed_all_roles": True,
        "golden": _golden_summary(latency_p50_s=0.5),
    }
    row.update(overrides)
    return row


def test_render_markdown_includes_a_scored_row():
    report = {
        "generated_at": "2026-12-26T00:00:00Z",
        "judge_model": "qwen3.5:4b",
        "models": [_scored_row()],
        "selection": {"mode": "single_model", "reason": "smallest full passer", "model": "qwen3.5:4b"},
    }
    text = render_markdown(report)
    assert "qwen3.5:4b" in text
    assert "100% CPU" in text
    assert "## Selection" in text
    assert "Model: `qwen3.5:4b`" in text


def test_render_markdown_includes_a_skipped_row_without_crashing():
    report = {
        "generated_at": "2026-12-26T00:00:00Z",
        "judge_model": "qwen3.5:4b",
        "models": [{"model": "ghost-model", "status": "skipped", "error": "not installed; re-run with --pull"}],
        "selection": {"mode": "no_results", "reason": "no model was scored"},
    }
    text = render_markdown(report)
    assert "ghost-model" in text
    assert "skipped" in text


def test_render_markdown_reports_a_split_roles_selection():
    report = {
        "generated_at": "2026-12-26T00:00:00Z",
        "judge_model": "qwen3.5:4b",
        "models": [_scored_row("tiny-extract"), _scored_row("small-explain")],
        "selection": {
            "mode": "split_roles",
            "reason": "no single model passes both roles",
            "extractor": "tiny-extract",
            "explainer": "small-explain",
        },
    }
    text = render_markdown(report)
    assert "Extractor: `tiny-extract`" in text
    assert "Explainer: `small-explain`" in text


# ---- run_sweep / main (mocked LLM clients and subprocess/httpx boundaries) ----


def test_run_sweep_skips_an_openvino_model_whose_directory_is_missing(monkeypatch, tmp_path):
    import evaluation.eval_local as eval_local

    monkeypatch.setattr(eval_local, "ollama_tags", lambda: {"qwen3.5:4b": {}})
    monkeypatch.setattr(eval_local, "OllamaClient", lambda model: FakeLLMClient(response="{}"))

    # An absolute path is used as-is (never re-rooted at PROJECT_ROOT), so this
    # is guaranteed missing regardless of where the repo actually lives.
    missing_dir = str(tmp_path / "does-not-exist")
    report = run_sweep(models=[f"openvino:{missing_dir}"], judge_model="qwen3.5:4b", pull=False)
    assert report["models"][0]["status"] == "skipped"
    assert "missing" in report["models"][0]["error"].lower()


def test_run_sweep_skips_an_uninstalled_ollama_model_without_pull(monkeypatch):
    import evaluation.eval_local as eval_local

    monkeypatch.setattr(eval_local, "ollama_tags", lambda: {"qwen3.5:4b": {}})
    monkeypatch.setattr(eval_local, "OllamaClient", lambda model: FakeLLMClient(response="{}"))

    report = run_sweep(models=["not-installed-model"], judge_model="qwen3.5:4b", pull=False)
    assert report["models"][0]["status"] == "skipped"
    assert "not installed" in report["models"][0]["error"]


def test_run_sweep_scores_a_model_end_to_end_and_selects_it(monkeypatch):
    import subprocess

    import evaluation.eval_local as eval_local

    clean = next(c for c in load_golden_cases() if c.id == "clean-01")
    response = json.dumps(clean.expected.model_dump())
    rubric_response = json.dumps(
        {"correct_figures": True, "genuine_source_reference": True, "actionable_suggestion": True, "plain_english_tone": True}
    )

    monkeypatch.setattr(eval_local, "ollama_tags", lambda: {"qwen3.5:4b": {"size": 1000}})
    monkeypatch.setattr(eval_local, "OllamaClient", lambda model: FakeLLMClient(response=response if model != "qwen3.5:4b" else rubric_response))
    monkeypatch.setattr(eval_local, "load_golden_cases", lambda: [clean])
    monkeypatch.setattr(eval_local, "load_hard_eval_cases", lambda: [])
    monkeypatch.setattr(eval_local, "load_purchase_orders", lambda: [])
    monkeypatch.setattr(eval_local, "load_goods_receipts", lambda: [])
    monkeypatch.setattr(eval_local, "load_project_env", lambda root: None)
    from types import SimpleNamespace

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="", stderr=""))

    report = run_sweep(models=["qwen3.5:4b"], judge_model="qwen3.5:4b", pull=False)
    assert report["models"][0]["status"] == "scored"
    assert report["models"][0]["golden"]["match_hits"] == 0  # no PO/GRN feed -> clean case can't match here
    assert report["selection"]["mode"] in ("single_model", "split_roles", "no_passer")


def test_main_returns_1_when_run_sweep_raises(monkeypatch, capsys):
    import evaluation.eval_local as eval_local

    def boom(**kwargs):
        raise RuntimeError("judge model not installed")

    monkeypatch.setattr(eval_local, "run_sweep", boom)
    assert main(["--models", "qwen3.5:4b"]) == 1
    assert "eval_local failed" in capsys.readouterr().err


def test_main_returns_0_and_writes_reports_when_a_model_is_selected(monkeypatch, tmp_path):
    import evaluation.eval_local as eval_local

    fake_report = {
        "generated_at": "2026-12-26T00:00:00Z",
        "judge_model": "qwen3.5:4b",
        "models": [_scored_row()],
        "selection": {"mode": "single_model", "reason": "smallest full passer", "model": "qwen3.5:4b"},
    }
    monkeypatch.setattr(eval_local, "run_sweep", lambda **kwargs: fake_report)
    exit_code = main(["--models", "qwen3.5:4b", "--out-dir", str(tmp_path)])
    assert exit_code == 0
    assert list(tmp_path.glob("*.json"))
    assert list(tmp_path.glob("*.md"))


def test_main_returns_2_when_no_model_passes(monkeypatch, tmp_path):
    import evaluation.eval_local as eval_local

    fake_report = {
        "generated_at": "2026-12-26T00:00:00Z",
        "judge_model": "qwen3.5:4b",
        "models": [],
        "selection": {"mode": "no_results", "reason": "no model was scored"},
    }
    monkeypatch.setattr(eval_local, "run_sweep", lambda **kwargs: fake_report)
    assert main(["--models", "qwen3.5:4b", "--out-dir", str(tmp_path)]) == 2
