"""Tests for eval_local.py aggregation and selection. No Ollama calls."""
from config.env_loader import load_project_env
from evaluation.eval_local import (
    directory_size_bytes,
    explanation_covers_detail_figures,
    is_openvino_model,
    model_size_bytes,
    ollama_processor_for,
    openvino_model_dir,
    passes_all_roles,
    passes_extraction_bars,
    percentile,
    select_winner,
)
from evaluation.golden_set import load_hard_eval_cases
from llm.json_response import parse_json_object


def test_parse_json_object_strips_fences_and_thinking():
    raw = "<think>plan</think>\n```json\n{\"vendor\": \"Acme\"}\n```"
    assert parse_json_object(raw) == {"vendor": "Acme"}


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


def test_load_project_env_sets_missing_keys_and_openrouter_alias(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("open_router_api_key=alias-key\nLOCAL_MODEL=qwen3.5:2b\n", encoding="utf-8")
    environ = {}
    load_project_env(root=tmp_path, environ=environ)
    assert environ["LOCAL_MODEL"] == "qwen3.5:2b"
    assert environ["OPENROUTER_API_KEY"] == "alias-key"


def test_load_project_env_does_not_override_existing_values(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("LOCAL_MODEL=from-file\n", encoding="utf-8")
    environ = {"LOCAL_MODEL": "already-set"}
    load_project_env(root=tmp_path, environ=environ)
    assert environ["LOCAL_MODEL"] == "already-set"


def test_load_project_env_skip_flag(tmp_path):
    (tmp_path / ".env").write_text("LOCAL_MODEL=from-file\n", encoding="utf-8")
    environ = {"INVOICE_EXCEPTION_DESK_SKIP_DOTENV": "1"}
    load_project_env(root=tmp_path, environ=environ)
    assert "LOCAL_MODEL" not in environ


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
