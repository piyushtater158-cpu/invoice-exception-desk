# Prompt changelog

## extraction_v1.md
Baseline. Initial pydantic-schema extraction prompt, run against the full golden set of 15 invoices (14 scored on extraction accuracy — the unreadable-scan case is routed to manual entry before extraction accuracy would apply). No prior version to compare against.

## extraction_v1.md -> extraction_v2.md, 2026-12-23

Probed v1 against `eval_hard_cases.json` (the harder-wording slice, same 15-case
ground truth, never used to seed the review UI) on `phi4-mini` running on this
machine's Arc iGPU (`eval_results/20261223-*.md`). Golden set stayed 15/15; the
hard slice scored 0.976 mean extraction, not 1.0 — one real defect, `hard-05`
(sourced from `exc-tax-01`): the raw text reads "issued 04-12-2026" with no month
name. v1 extracted `2026-04-12` (read as MM-DD); the ground truth is `2026-12-04`
(DD-MM, the convention these Indian-GST invoices actually use). Verified directly
against the live model before writing a fix (`extraction.py`'s `extract_fields`
called by hand on `hard-05`'s exact `raw_text`): confirmed `2026-04-12`, not a
transcription error.

Fix: `extraction_v2.md` adds one sentence — an ambiguous numeric date with no
month name is DD-MM-YYYY, never MM-DD-YYYY. Re-verified on the same model: the
field now scores correct (`eval_prompts.score_extraction_accuracy` on the
re-extracted value, overall_score 1.0). `extraction.py` now loads v2 as the
live default. Golden set has no ambiguous dates (it always spells "Date: 2026-12-04"),
so this is a pure fix with no regression risk to the existing 15/15 match rate —
confirmed by re-running the full sweep after the switch.

## explainer_v1.md
Baseline. Initial plain-English exception-note prompt, built from the match.py `MatchResult.detail` string for each of the 6 planted exception types. No prior version to compare against.

## judge_v1.md
Baseline. LLM-judge prompt grading a generated explanation note against the 4 rubric criteria (correct figures, genuine source reference, actionable suggestion, plain-English tone) from the design doc's Eval Methodology. Added once the real review pass confirmed explainer_v1 needed no changes — built to make the previously-unwired "explanation quality" scorecard figure real instead of permanently showing "not yet computed". No prior version to compare against.

<!-- v2/v3 entries land once the FastAPI review page (Next Steps #6) is live and produces
     real accountant rejections to iterate against (decided: D6, after the outside voice
     caught that iterating before the review page existed would mean sourcing rejections
     from nowhere). Until then, this stays at v1 — no synthetic/self-graded "rejections". -->

## explainer_v1.md — first real review pass, 2026-12-22

Reviewed in **live mode** (real OpenRouter calls, model `openai/gpt-4o-mini`) against
all 6 flagged invoices in the golden set. Reviewer's verdict: match notes and AI
explanations look good — **no v2 needed**. This is a genuine real-review result, not a
"nothing to report" placeholder: the review page existed, real explainer output was
shown, and the reviewer found no defect to fix. v1 stands unless/until a future review
pass surfaces an actual problem with the explanation text itself.

## explainer_v1.md and judge_v1.md — source-citation wiring, 2026-12-23

Not a quality-iteration change (no rejection surfaced a defect) — a scope gap found by
a design-doc-vs-build audit: Success Criterion #2 requires a source citation per
flagged invoice, but `templates/detail.html` was rendering `(source: fixture/llm)` —
a label naming where the explanation text came from, not a citation of anything. No
rejection could have caught this since the template never showed a wrong citation, it
showed a citation-shaped label that was never actually one.

Fix: `match.py`'s `MatchResult` now carries a real `source_ref` (e.g. `"PO PO-4471
unit price line"`, `"Audit log — Acme Corp invoice INV-1"`), built deterministically
from the same PO/GRN/audit-log data already in hand — never asked of the LLM to
invent. `explainer_v1.md` is told to cite this reference verbatim in its note (prompt
text edited in place, still v1 — this closes a gap, it doesn't fix a quality defect).
`judge_v1.md`'s `genuine_source_reference` criterion is tightened to require the
literal `source_ref` be present, not just "sounds concrete enough" — previously loose
enough to score 100% while citing nothing real. The unreadable-scan case (no LLM note
exists at all for `manual_entry`) gets its citation rendered directly in the template
instead: `"Scanned PDF, page {page} (OCR confidence {avg:.2f} avg)"`, per Success
Criterion #2's file/page + confidence requirement for that case specifically.
