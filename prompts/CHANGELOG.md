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

## extraction_v2.md -> extraction_v3.md, 2026-12-26

Probed against **5 real, non-synthetic invoice/PO samples** (not golden-set
cases — scanned business documents, hand-transcribed since this machine's
Windows Application Control policy blocked `torch` at the time, so Docling's
OCR backend could not run; the LLM-extraction half was run directly against
the live model, OpenVINO/Phi-4-mini-CPU, the same provider production uses).
That probe scored transcribed text only. It was not a Docling ingestion eval. Every one
of the 15 golden cases and 6 hard cases always states an explicit PO
reference and tax rate and is a single line item (verified by scanning both
fixture files) — real invoices aren't always so cooperative, and none of the
following three defects had ever been exercised:

1. **Tax-rate hallucination.** An invoice with no tax/GST line in the source
   text at all made the model invent `18.0` (India's common GST rate) rather
   than report it found nothing. Confirmed by hand on a transcribed sample
   with the explicit rate line removed.
2. **Inconsistent date normalization.** Despite v2's explicit YYYY-MM-DD
   instruction, one real sample came back correctly normalized
   (`"2020-02-19"`) and another did not (`"12-06-2023"`, unchanged from the
   source's `12/06/2023`) — same prompt, same model, same run.
3. **Unbounded blended price on multi-line invoices.** A 6-line-item invoice
   made the model return a derived `unit_price` of `55.294117647058825` — a
   weighted average, correctly computed in spirit, but with 14 decimal places
   on a currency field.

Also observed, not a hallucination but an accidental correctness: a missing
PO reference came back as the prose placeholder `"Not provided"` rather than
empty — three_way_match's PO lookup still flags it as missing either way
(any non-matching string does), so this worked, but only by luck, not design.

Fix, `extraction_v3.md`: tells the model to return `null` for an absent tax
rate (never guess), `""` for an absent PO reference (never a placeholder
phrase), and to blend + round a multi-line invoice's quantity/price
explicitly. `InvoiceFields` (`core/extraction.py`) backs every one of these
with a code-level guarantee that doesn't depend on the model's wording
compliance: `tax_rate` is now nullable and a null routes the invoice to
manual_entry (`extract_with_routing`'s new `incomplete_extraction` reason,
shared with the `/documents/submit` upload path via
`invoice_is_complete`/`DOCUMENT_TYPES[...].is_complete` — a generic
`ingest_with_routing` call has no way to know this InvoiceFields-specific
rule on its own); `invoice_date` is validated through a new
`parse_flexible_date` (promoted out of `eval_prompts.py`'s private
`_parse_date`, now shared instead of duplicated) and re-serialized to ISO
unconditionally; `unit_price`/`tax_rate` are rounded by a `field_validator`
regardless of what the model returned; `po_reference` normalizes a list of
common placeholder phrases (`"not provided"`, `"n/a"`, `"none"`, …) to `""`.

Re-verified directly against the live model after the fix, same 5 samples:
the tax-rate-free sample now returns `tax_rate: None` and routes to
manual_entry instead of guessing; the multi-line sample's `unit_price` came
back `47.63`/`2102.5` (2 decimal places); both PO-less samples' date fields
normalized to ISO on every run, including one case where the model again
returned the prose placeholder for `po_reference` and the validator caught it
anyway. Golden set re-verified unaffected (see
`fixtures/seed_snapshot.json`'s regeneration, same commit): the control case
(explicit PO, tax rate, single line) extracted identically to before.

Later the same day, RapidOCR moved to the onnxruntime backend so those five
image files can go through Docling. `python -m evaluation.eval_ingestion`
now scores conversion, labeled extraction, and routing on the original
images (`fixtures/real_samples/`). That run is logged in
`docs/MODEL_EVAL_LOG.md` and is not a golden-set score.

## extraction_v3.md -> extraction_v4.md, 2026-12-27

The 2026-12-26 real-sample ingestion eval converted 5/5 and found every OCR
anchor, but mean labeled extraction was 0.41. The extractor was given
flattened Docling `export_to_text()` output, which dropped furniture and
picture text (`Fountainhead A+E` on IN1, `FOOBAR LABS` on PO1) and left the
model to invent vendors, customer-party roles, and multi-line blends.

Fix, prompt side: `extraction_v4.md`, `po_ingestion_v2.md`, and
`grn_ingestion_v2.md` now accept either plain text or the Docling toolkit
JSON (text blocks, tables, parsed line items, code-computed totals,
consistency). Vendor is the issuing letterhead, never BILL TO / ORDER TO /
an email. Invoice `po_reference` is a purchase-order number only. If
`consistency.ok` is true, copy `totals.quantity` and
`totals.blended_unit_price`; if it is false, do not invent a blend from
broken line math. Code still overlays blended quantity and unit price when
line arithmetic closes, and routes `inconsistent_extraction` when it does
not. Match stays on those two blended figures.

The 2026-12-27 Phi-4-mini CPU re-run (`eval_results/ingestion-20261227-182705`)
converted 5/5, routing 5/5, mean labeled extraction 0.76. That is not a
golden-set score. Remaining honest misses are OCR, not prompt wording:
PO1 reads `001` as `00s` and garbles line math; PO2 reads one amount as
5955.00 and guesses tax 18 against the printed 10.

## extraction_v4.md -> extraction_v5.md, 2026-12-28

The seed snapshot regenerated with `extraction_v4` flagged two clean golden
invoices as tax mismatches: `clean-04` came back with `tax_rate` 0.12 for a
printed 12.0% GST, and `clean-05` with 0.18 for 18.0%. v3 and v4 had dropped
v2's "as a percentage, e.g. 18.0 for 18%" wording when `tax_rate` became
nullable, so golden match fell to 12/14.

Fix: `extraction_v5.md` is v4 with that convention restored ("as a
percentage, e.g. 18.0 for 18%, never a fraction like 0.18"). The snapshot
regenerated on Phi-4-mini CPU with v5 extracts all 14 readable golden cases
exactly and matches 14/14. The real-sample ingestion eval has not been
re-run on v5; the 0.76 figure above was measured on v4.

## po_ingestion_v1.md -> po_ingestion_v2.md, 2026-12-27

Same real-sample gap as extraction_v4: the PO extractor now reads the
toolkit JSON, names letterhead versus ORDER TO / CLIENT INFORMATION, and
copies blended totals only when consistency closes. Live default is
`po_ingestion_v2`.

## grn_ingestion_v1.md -> grn_ingestion_v2.md, 2026-12-27

The goods-receipt prompt now accepts the same toolkit JSON and copies
`totals.quantity` into `quantity_received` when that figure is present.
Live default is `grn_ingestion_v2`.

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
