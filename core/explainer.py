"""Exception explainer: turns a match.py MatchResult into a plain-English note
for the accountant (reason, figures, suggested action, source lines). Only
called for flagged/manual_entry invoices — a clean match has nothing to explain.

Never crashes on an LLM-call failure (Explainer failure handling in the design
doc): falls back to a fixed message rather than a blank panel or a propagated
exception. core/pipeline.py is responsible for audit-logging via storage.py —
explainer.py itself has no storage dependency, staying a pure function of
(match_result, fields) -> text.
"""
from __future__ import annotations

from dataclasses import dataclass

from core.extraction import InvoiceFields
from core.match import MatchResult
from llm.llm_client import LLMCallError, LLMClient
from llm.prompt_loader import load_prompt

FALLBACK_MESSAGE = "Automated explanation unavailable — needs manual review."

EXPLAINER_SYSTEM_PROMPT = load_prompt("explainer_v1")


@dataclass
class ExplanationResult:
    note: str
    success: bool  # False means the fallback message was used (LLM call failed)


def build_explainer_prompt(match_result: MatchResult, fields: InvoiceFields) -> str:
    """The explainer's user prompt, built from a MatchResult and the invoice
    fields it was computed from. core/pipeline.py's FixtureLLMClient table
    must build the exact same string to key its canned response on — shared
    here rather than duplicated so the two can never drift apart."""
    return (
        f"Exception type: {match_result.exception_type.value}\n"
        f"Detail: {match_result.detail}\n"
        f"Source reference: {match_result.source_ref}\n"
        f"Invoice fields: {fields.model_dump_json()}"
    )


def explain_exception(match_result: MatchResult, fields: InvoiceFields, llm: LLMClient) -> ExplanationResult:
    if match_result.exception_type is None:
        raise ValueError("explain_exception is only for flagged/manual_entry invoices, not a clean match")

    user_prompt = build_explainer_prompt(match_result, fields)
    try:
        note = llm.complete(system=EXPLAINER_SYSTEM_PROMPT, user=user_prompt)
    except LLMCallError:
        return ExplanationResult(note=FALLBACK_MESSAGE, success=False)

    return ExplanationResult(note=note, success=True)
