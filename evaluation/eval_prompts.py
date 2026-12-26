"""Scoring harness for the Invoice Exception Desk's extraction and explanation prompts.

Implements the per-field-type extraction tolerances and the explanation-quality
rubric from the design doc's Eval Methodology section. This module is pure scoring
logic with no LLM/extraction dependency, so it is fully unit-testable on its own;
the CLI entry point that runs these scorers against golden_set.load_golden_cases()
and a real extraction/explainer pipeline is added once those modules exist
(Next Steps #2 and #5 in the design doc).
"""
from __future__ import annotations

from datetime import datetime
from dataclasses import dataclass

from pydantic import BaseModel

from llm.json_response import parse_json_object
from llm.llm_client import LLMClient, LLMCallError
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


def _parse_date(value: str) -> datetime:
    """Normalize a date string to a comparable datetime. Tries ISO first, then a
    couple of common human formats a vision-model extraction might produce."""
    for fmt in ("%Y-%m-%d", "%d %b %Y", "%d %B %Y", "%d-%m-%Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    raise ValueError(f"Unrecognized date format: {value!r}")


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
        exp_value = expected[name]
        ext_value = extracted.get(name)

        if name in TEXT_FIELDS:
            field_rule_applied[name] = "text_exact_case_insensitive"
            field_correct[name] = (
                isinstance(ext_value, str)
                and ext_value.strip().lower() == str(exp_value).strip().lower()
            )
        elif name in DATE_FIELDS:
            field_rule_applied[name] = "date_normalized_exact"
            try:
                field_correct[name] = _parse_date(str(ext_value)) == _parse_date(str(exp_value))
            except ValueError:
                field_correct[name] = False
        elif name in CURRENCY_FIELDS:
            field_rule_applied[name] = "currency_tolerance"
            diff = abs(float(ext_value) - float(exp_value))
            tolerance = max(float(exp_value) * 0.005, 1.0)
            field_correct[name] = diff <= tolerance
        elif name in QUANTITY_FIELDS:
            field_rule_applied[name] = "quantity_unit_tolerance"
            field_correct[name] = abs(int(ext_value) - int(exp_value)) <= 1
        elif name in PERCENTAGE_FIELDS:
            field_rule_applied[name] = "percentage_point_tolerance"
            field_correct[name] = abs(float(ext_value) - float(exp_value)) <= 0.1
        else:  # pragma: no cover - defensive, ALL_FIELDS is exhaustive by construction
            raise ValueError(f"Field {name!r} has no assigned tolerance rule")

    overall_score = sum(field_correct.values()) / len(field_correct)
    return FieldComparison(
        field_correct=field_correct,
        field_rule_applied=field_rule_applied,
        overall_score=overall_score,
    )


@dataclass
class RubricScores:
    """One grader's (human or LLM-judge) rubric sub-scores for a single exception
    note, per the design doc's Eval Methodology: correct figures, a genuine source
    reference, an actionable suggestion, plain-English tone."""

    correct_figures: bool
    genuine_source_reference: bool
    actionable_suggestion: bool
    plain_english_tone: bool

    def as_dict(self) -> dict[str, bool]:
        return {
            "correct_figures": self.correct_figures,
            "genuine_source_reference": self.genuine_source_reference,
            "actionable_suggestion": self.actionable_suggestion,
            "plain_english_tone": self.plain_english_tone,
        }


def score_explanation_quality(scores: RubricScores) -> float:
    """Fraction of the 4 rubric criteria met. Scored the same way for every
    prompt version being compared (Eval Methodology)."""
    values = scores.as_dict().values()
    return sum(values) / len(values)


class JudgeError(Exception):
    """Raised when the LLM judge's call fails, or its response can't be parsed
    into RubricScores. Callers must decide how to treat an ungraded case (e.g.
    skip it in an aggregate score) — never silently default to a specific
    rubric outcome."""


JUDGE_SYSTEM_PROMPT = load_prompt("judge_v1")
JUDGE_JSON_SCHEMA = {
    "title": "RubricScores",
    "type": "object",
    "properties": {
        "correct_figures": {"type": "boolean"},
        "genuine_source_reference": {"type": "boolean"},
        "actionable_suggestion": {"type": "boolean"},
        "plain_english_tone": {"type": "boolean"},
    },
    "required": [
        "correct_figures",
        "genuine_source_reference",
        "actionable_suggestion",
        "plain_english_tone",
    ],
    "additionalProperties": False,
}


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
        return RubricScores(
            correct_figures=bool(data["correct_figures"]),
            genuine_source_reference=bool(data["genuine_source_reference"]),
            actionable_suggestion=bool(data["actionable_suggestion"]),
            plain_english_tone=bool(data["plain_english_tone"]),
        )
    except (ValueError, KeyError, TypeError) as e:
        raise JudgeError(f"Judge response could not be parsed into RubricScores: {e}") from e
