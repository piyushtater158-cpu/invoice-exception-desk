"""Scoring harness for the Invoice Exception Desk's extraction and explanation prompts.

Implements the per-field-type extraction tolerances and the explanation-quality
rubric from the design doc's Eval Methodology section. score_extraction_accuracy
is pure scoring logic with no LLM dependency; judge_explanation_quality does
call a real LLM (as the judge) — evaluation/eval_local.py is the CLI entry
point that runs both against golden_set.load_golden_cases() and a real
extraction/explainer pipeline.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from core.extraction import parse_flexible_date
from llm.json_response import parse_json_object
from llm.llm_client import LLMCallError, LLMClient
from llm.prompt_loader import load_prompt

# Fields scored as currency amounts: tolerance is +/-0.5% OR +/-1 rupee, whichever
# is larger, to allow for rounding only (never a stand-in for a unit-count or
# percentage-point tolerance — see the quantity/tax_rate rules below).
CURRENCY_FIELDS = {"unit_price"}
# Quantity is a unit count: exact match, or within +/-1 unit. Never a currency rupee tolerance.
QUANTITY_FIELDS = {"quantity"}
# Tax rate is a percentage: tolerance is +/-0.1 percentage point, an absolute
# difference, never relative to the rate's own value.
PERCENTAGE_FIELDS = {"tax_rate"}
# Plain text fields: exact match, case-insensitive.
TEXT_FIELDS = {"vendor", "invoice_number", "po_reference"}
# Date fields: exact match after normalizing both values to one format.
DATE_FIELDS = {"invoice_date"}

ALL_FIELDS = TEXT_FIELDS | DATE_FIELDS | CURRENCY_FIELDS | QUANTITY_FIELDS | PERCENTAGE_FIELDS


def _text_exact_case_insensitive(ext: Any, exp: Any) -> bool:
    return isinstance(ext, str) and ext.strip().lower() == str(exp).strip().lower()


def _date_normalized_exact(ext: Any, exp: Any) -> bool:
    try:
        return parse_flexible_date(str(ext)) == parse_flexible_date(str(exp))
    except ValueError:
        return False


def _currency_tolerance(ext: Any, exp: Any) -> bool:
    diff = abs(float(ext) - float(exp))
    tolerance = max(float(exp) * 0.005, 1.0)
    return diff <= tolerance


def _quantity_unit_tolerance(ext: Any, exp: Any) -> bool:
    return abs(int(ext) - int(exp)) <= 1


def _percentage_point_tolerance(ext: Any, exp: Any) -> bool:
    # tax_rate is nullable (InvoiceFields: a real invoice sometimes states
    # none at all) -- null is correct only against a null ground truth, never
    # silently float()'d into a crash or a 0.0.
    if ext is None or exp is None:
        return ext == exp
    return abs(float(ext) - float(exp)) <= 0.1


# One row per field: its comparator and the rule name recorded for display.
# Built from the field-category sets above, so a field can only ever appear
# in one rule (unlike a hand-written if/elif chain, nothing has to keep this
# in sync with ALL_FIELDS by hand -- it IS ALL_FIELDS, partitioned).
_FIELD_RULES: dict[str, tuple[str, Callable[[Any, Any], bool]]] = {
    **{f: ("text_exact_case_insensitive", _text_exact_case_insensitive) for f in TEXT_FIELDS},
    **{f: ("date_normalized_exact", _date_normalized_exact) for f in DATE_FIELDS},
    **{f: ("currency_tolerance", _currency_tolerance) for f in CURRENCY_FIELDS},
    **{f: ("quantity_unit_tolerance", _quantity_unit_tolerance) for f in QUANTITY_FIELDS},
    **{f: ("percentage_point_tolerance", _percentage_point_tolerance) for f in PERCENTAGE_FIELDS},
}


class FieldComparison(BaseModel):
    field_correct: dict[str, bool]
    field_rule_applied: dict[str, str]
    overall_score: float


def score_extraction_accuracy(extracted: dict, expected: dict) -> FieldComparison:
    """Compare each of the 7 required fields against its ground-truth value,
    using the field-type-specific tolerance rule (never a blanket 'numeric
    fields' rule — see CURRENCY_FIELDS/QUANTITY_FIELDS/PERCENTAGE_FIELDS above)."""
    field_correct: dict[str, bool] = {}
    field_rule_applied: dict[str, str] = {}

    for name in ALL_FIELDS:
        rule_name, is_correct = _FIELD_RULES[name]
        field_rule_applied[name] = rule_name
        field_correct[name] = is_correct(extracted.get(name), expected[name])

    overall_score = sum(field_correct.values()) / len(field_correct)
    return FieldComparison(
        field_correct=field_correct,
        field_rule_applied=field_rule_applied,
        overall_score=overall_score,
    )


class RubricScores(BaseModel):
    """One grader's (human or LLM-judge) rubric sub-scores for a single exception
    note, per the design doc's Eval Methodology: correct figures, a genuine source
    reference, an actionable suggestion, plain-English tone. A BaseModel (like
    its file-mate FieldComparison), not a dataclass, so model_json_schema()
    and model_validate() below are generated, not hand-written and hand-
    unpacked -- the hand-unpacked version used bool(data[...]), which scored
    the literal string "false" as True; model_validate's real type checking
    doesn't make that mistake."""

    correct_figures: bool
    genuine_source_reference: bool
    actionable_suggestion: bool
    plain_english_tone: bool


def score_explanation_quality(scores: RubricScores) -> float:
    """Fraction of the 4 rubric criteria met. Scored the same way for every
    prompt version being compared (Eval Methodology)."""
    values = scores.model_dump().values()
    return sum(values) / len(values)


class JudgeError(Exception):
    """Raised when the LLM judge's call fails, or its response can't be parsed
    into RubricScores. Callers must decide how to treat an ungraded case (e.g.
    skip it in an aggregate score) — never silently default to a specific
    rubric outcome."""


JUDGE_SYSTEM_PROMPT = load_prompt("judge_v1")
# Generated from RubricScores itself (same pattern document_ingestion.py's
# ingest_fields already uses for every other schema) rather than hand-written
# -- the field list lives in exactly one place instead of two.
JUDGE_JSON_SCHEMA = RubricScores.model_json_schema()


def judge_explanation_quality(explanation: str, match_detail: str, llm: LLMClient, source_ref: str = "") -> RubricScores:
    """Asks an LLM judge to grade one generated explanation note against the 4
    rubric criteria, grounded in the deterministic match_detail string and
    source_ref it should be consistent with. Pure grading call — never itself
    generates or rewrites the explanation being judged. genuine_source_reference
    is graded against the literal source_ref given here, not a vague "sounds
    concrete enough" impression — see judge_v1.md."""
    user = (
        f"Ground-truth match detail: {match_detail}\n"
        f"Ground-truth source reference: {source_ref}\n\n"
        f"Explanation note to grade: {explanation}"
    )
    try:
        response = llm.complete(system=JUDGE_SYSTEM_PROMPT, user=user, json_schema=JUDGE_JSON_SCHEMA)
    except LLMCallError as e:
        raise JudgeError(f"Judge LLM call failed: {e}") from e

    try:
        data = parse_json_object(response)
        return RubricScores.model_validate(data)
    except (ValueError, KeyError, TypeError) as e:
        raise JudgeError(f"Judge response could not be parsed into RubricScores: {e}") from e
