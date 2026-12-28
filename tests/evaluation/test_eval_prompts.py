"""Tests for eval_prompts.py's scoring functions. Written before the implementation (TDD).

These specifically exercise the per-field-type tolerance rules from the design doc's
Eval Methodology — the exact class of bug the eng review's R3-1 finding caught
(a single blanket "numeric fields" tolerance wrongly applied to quantity/tax_rate).
"""
import pytest

from core.extraction import InvoiceFields
from evaluation.eval_prompts import (
    ALL_FIELDS,
    CURRENCY_FIELDS,
    DATE_FIELDS,
    PERCENTAGE_FIELDS,
    QUANTITY_FIELDS,
    TEXT_FIELDS,
    JudgeError,
    RubricScores,
    judge_explanation_quality,
    score_explanation_quality,
    score_extraction_accuracy,
)
from llm.llm_client import FakeLLMClient, LLMCallError


def test_all_fields_categorization_matches_the_schema_exactly():
    """If a field is ever added to/removed from InvoiceFields, this test fails
    until eval_prompts.py's tolerance-rule categorization is updated to match —
    the schema and the scoring rules can never silently drift apart (D2)."""
    assert set(InvoiceFields.model_fields.keys()) == ALL_FIELDS


def test_every_field_has_exactly_one_tolerance_rule():
    buckets = [TEXT_FIELDS, DATE_FIELDS, CURRENCY_FIELDS, QUANTITY_FIELDS, PERCENTAGE_FIELDS]
    for field in ALL_FIELDS:
        owning_buckets = [b for b in buckets if field in b]
        assert len(owning_buckets) == 1, f"{field} must belong to exactly one tolerance rule, found in {len(owning_buckets)}"


EXPECTED = {
    "vendor": "Anand Steel Traders",
    "invoice_number": "INV-2219",
    "invoice_date": "2026-11-20",
    "po_reference": "PO-4402",
    "quantity": 280,
    "unit_price": 444.64,
    "tax_rate": 18.0,
}


def perfect_extraction():
    return dict(EXPECTED)


def test_perfect_extraction_scores_1_0():
    result = score_extraction_accuracy(perfect_extraction(), EXPECTED)
    assert result.overall_score == pytest.approx(1.0)
    assert all(result.field_correct.values())


def test_vendor_is_case_insensitive_text_match():
    extracted = perfect_extraction()
    extracted["vendor"] = "anand steel traders"
    result = score_extraction_accuracy(extracted, EXPECTED)
    assert result.field_correct["vendor"] is True


def test_vendor_wrong_text_fails():
    extracted = perfect_extraction()
    extracted["vendor"] = "Anand Steel Trading Co"
    result = score_extraction_accuracy(extracted, EXPECTED)
    assert result.field_correct["vendor"] is False


def test_currency_field_within_half_percent_passes():
    extracted = perfect_extraction()
    extracted["unit_price"] = 444.64 * 1.004  # +0.4%, within 0.5%
    result = score_extraction_accuracy(extracted, EXPECTED)
    assert result.field_correct["unit_price"] is True


def test_currency_field_within_one_rupee_passes_even_if_percent_exceeded():
    # expected is tiny (0.50): 0.5% of that is a fraction of a paisa, so only the
    # absolute +/-1 rupee floor can let a real-world rounding difference pass.
    small_expected = dict(EXPECTED, unit_price=0.50)
    extracted = {**perfect_extraction(), "unit_price": 0.90}  # diff = 0.40 <= 1 rupee
    result = score_extraction_accuracy(extracted, small_expected)
    assert result.field_correct["unit_price"] is True


def test_currency_field_beyond_tolerance_fails():
    extracted = perfect_extraction()
    extracted["unit_price"] = 444.64 * 1.02  # +2%, exceeds both 0.5% and 1 rupee
    result = score_extraction_accuracy(extracted, EXPECTED)
    assert result.field_correct["unit_price"] is False


def test_quantity_exact_match_passes():
    result = score_extraction_accuracy(perfect_extraction(), EXPECTED)
    assert result.field_correct["quantity"] is True


def test_quantity_off_by_one_passes():
    extracted = perfect_extraction()
    extracted["quantity"] = EXPECTED["quantity"] + 1
    result = score_extraction_accuracy(extracted, EXPECTED)
    assert result.field_correct["quantity"] is True


def test_quantity_off_by_two_fails():
    extracted = perfect_extraction()
    extracted["quantity"] = EXPECTED["quantity"] + 2
    result = score_extraction_accuracy(extracted, EXPECTED)
    assert result.field_correct["quantity"] is False


def test_quantity_does_not_use_currency_rupee_tolerance():
    """Regression test for eng-review R3-1: a blanket '+/-1 rupee' rule must never
    be applied to a unit-count field. Quantity off by 1 passes (its own tolerance),
    but this must be because of the quantity rule, not a reused currency rule."""
    extracted = perfect_extraction()
    extracted["quantity"] = EXPECTED["quantity"] + 1
    result = score_extraction_accuracy(extracted, EXPECTED)
    assert result.field_rule_applied["quantity"] == "quantity_unit_tolerance"
    assert result.field_rule_applied["quantity"] != "currency_tolerance"


def test_tax_rate_within_point_one_point_passes():
    extracted = perfect_extraction()
    extracted["tax_rate"] = 18.05
    result = score_extraction_accuracy(extracted, EXPECTED)
    assert result.field_correct["tax_rate"] is True


def test_tax_rate_beyond_point_one_point_fails():
    extracted = perfect_extraction()
    extracted["tax_rate"] = 18.2
    result = score_extraction_accuracy(extracted, EXPECTED)
    assert result.field_correct["tax_rate"] is False


def test_tax_rate_tolerance_is_absolute_points_not_relative_percent():
    """Regression test for eng-review R3-1: '+/-0.1' for tax_rate must mean 0.1
    percentage points, never 0.1% relative to the rate's own value."""
    extracted = {**perfect_extraction(), "tax_rate": 18.3}  # 0.3pp absolute; only ~1.7% relative
    result = score_extraction_accuracy(extracted, EXPECTED)
    # 0.3 percentage points exceeds the 0.1pp absolute tolerance -> must fail,
    # even though 0.3/18.0 = 1.7% would look "small" under a (wrong) relative rule.
    assert result.field_correct["tax_rate"] is False


def test_date_normalizes_before_comparing():
    extracted = perfect_extraction()
    extracted["invoice_date"] = "20 Nov 2026"
    result = score_extraction_accuracy(extracted, EXPECTED)
    assert result.field_correct["invoice_date"] is True


def test_date_wrong_day_fails():
    extracted = perfect_extraction()
    extracted["invoice_date"] = "2026-11-21"
    result = score_extraction_accuracy(extracted, EXPECTED)
    assert result.field_correct["invoice_date"] is False


def test_overall_score_is_fraction_of_seven_fields_correct():
    extracted = perfect_extraction()
    extracted["tax_rate"] = 99.0  # 1 of 7 fields wrong
    result = score_extraction_accuracy(extracted, EXPECTED)
    assert result.overall_score == pytest.approx(6 / 7)


def test_date_unparseable_format_fails_rather_than_raising():
    extracted = perfect_extraction()
    extracted["invoice_date"] = "not a date at all"
    result = score_extraction_accuracy(extracted, EXPECTED)
    assert result.field_correct["invoice_date"] is False


def test_tax_rate_null_against_null_ground_truth_passes():
    """A real invoice can state no tax rate at all (core/extraction.py's
    InvoiceFields.tax_rate is nullable) -- scoring a null extraction must
    neither crash on float(None) nor silently coerce null to 0.0."""
    extracted = {**perfect_extraction(), "tax_rate": None}
    expected = {**EXPECTED, "tax_rate": None}
    result = score_extraction_accuracy(extracted, expected)
    assert result.field_correct["tax_rate"] is True


def test_tax_rate_null_against_a_real_ground_truth_fails():
    extracted = {**perfect_extraction(), "tax_rate": None}
    result = score_extraction_accuracy(extracted, EXPECTED)
    assert result.field_correct["tax_rate"] is False


# ---- Explanation quality rubric ----


def test_explanation_quality_full_marks():
    scores = RubricScores(correct_figures=True, genuine_source_reference=True, actionable_suggestion=True, plain_english_tone=True)
    assert score_explanation_quality(scores) == pytest.approx(1.0)


def test_explanation_quality_partial_marks():
    scores = RubricScores(correct_figures=True, genuine_source_reference=False, actionable_suggestion=True, plain_english_tone=True)
    assert score_explanation_quality(scores) == pytest.approx(0.75)


def test_explanation_quality_zero_marks():
    scores = RubricScores(correct_figures=False, genuine_source_reference=False, actionable_suggestion=False, plain_english_tone=False)
    assert score_explanation_quality(scores) == pytest.approx(0.0)


# ---- LLM-judge grading (Next Steps #8: wiring explanation quality to a real judge) ----


VALID_JUDGE_RESPONSE = '{"correct_figures": true, "genuine_source_reference": false, "actionable_suggestion": true, "plain_english_tone": true}'


def test_judge_returns_rubric_scores_from_valid_json_response():
    llm = FakeLLMClient(response=VALID_JUDGE_RESPONSE)
    scores = judge_explanation_quality(
        explanation="This invoice was flagged for a price mismatch...",
        match_detail="Invoice unit price 176.4 deviates 5.0% from PO price 168.0 (tolerance 2%).",
        llm=llm,
    )
    assert scores == RubricScores(correct_figures=True, genuine_source_reference=False, actionable_suggestion=True, plain_english_tone=True)


def test_judge_grounds_the_user_prompt_in_both_explanation_and_match_detail():
    llm = FakeLLMClient(response=VALID_JUDGE_RESPONSE)
    judge_explanation_quality(explanation="EXPLANATION_TEXT", match_detail="DETAIL_TEXT", llm=llm)
    assert "EXPLANATION_TEXT" in llm.calls[0]["user"]
    assert "DETAIL_TEXT" in llm.calls[0]["user"]


def test_judge_grounds_the_user_prompt_in_the_source_ref():
    # D1: the judge must be given the real citation to grade against, not just
    # the match detail -- otherwise genuine_source_reference can't be checked.
    llm = FakeLLMClient(response=VALID_JUDGE_RESPONSE)
    judge_explanation_quality(explanation="x", match_detail="y", llm=llm, source_ref="PO PO-4471 unit price line")
    assert "PO PO-4471 unit price line" in llm.calls[0]["user"]


def test_judge_raises_on_malformed_json():
    llm = FakeLLMClient(response="not json at all")
    with pytest.raises(JudgeError):
        judge_explanation_quality(explanation="x", match_detail="y", llm=llm)


def test_judge_raises_on_missing_rubric_keys():
    llm = FakeLLMClient(response='{"correct_figures": true}')
    with pytest.raises(JudgeError):
        judge_explanation_quality(explanation="x", match_detail="y", llm=llm)


def test_judge_correctly_interprets_the_literal_string_false_as_false():
    """Regression test: hand-unpacking used to do bool(data["key"]), which
    scores any non-empty string -- including the literal word "false" -- as
    True, a real grading bug. RubricScores.model_validate parses "false" as
    the boolean False, not a truthy string."""
    llm = FakeLLMClient(
        response='{"correct_figures": "false", "genuine_source_reference": true, '
        '"actionable_suggestion": true, "plain_english_tone": true}'
    )
    scores = judge_explanation_quality(explanation="x", match_detail="y", llm=llm)
    assert scores.correct_figures is False


def test_judge_raises_on_a_truly_non_boolean_value():
    llm = FakeLLMClient(
        response='{"correct_figures": "not-a-boolean", "genuine_source_reference": true, '
        '"actionable_suggestion": true, "plain_english_tone": true}'
    )
    with pytest.raises(JudgeError):
        judge_explanation_quality(explanation="x", match_detail="y", llm=llm)


def test_judge_raises_judge_error_on_llm_call_failure():
    llm = FakeLLMClient(raise_error=LLMCallError("network boom"))
    with pytest.raises(JudgeError):
        judge_explanation_quality(explanation="x", match_detail="y", llm=llm)
