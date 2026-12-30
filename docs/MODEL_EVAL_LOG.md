# Model eval log

Record of eval runs and related events for the Invoice Exception Desk.
Scores below are golden-set bars unless marked hard. The unreadable scan
is excluded: 14 readable golden cases, 6 hard-wording cases. Judge is frozen
on `qwen3.5:4b`. A pass needs 100% JSON parse, mean extraction >= 0.95,
match 14/14, explanation >= 0.75, and the figure check. Hard-slice scores
are not a production-accuracy claim. The live scorecard explanation figure
is the serving model grading its own notes, not this judge.

`eval_results/` is gitignored. Raw reports still on disk:
`20261223-143346`, `20261223-144801`, `20261223-214501`,
`ingestion-20261226-235604`, and the 2026-12-27 ingestion reports through
`ingestion-20261227-182705`. The 2026-12-22
reports `20261222-191058`, `20261222-192832`, `20261222-214818`, and
`gpt-4o-mini-compare.json` are no longer in that folder. Those rows were
recovered from the reports as read during the 2026-12-22 session.

## What kind of eval

| Kind | What it measured |
|---|---|
| Golden sweep | 14 readable invoices: parse, 7-field extraction, deterministic match, judged notes, figure check, p50 latency |
| Hard slice | Same scoring on 6 harder-wording invoices, reported beside the golden pass |
| Cloud compare | `openai/gpt-4o-mini` on the same cases and the same judge |
| Prompt probe | `hard-05` date read, then a full re-sweep after `extraction_v2` |
| Deploy check | Three real Cloud Run uploads. Field match only. Not a golden sweep |
| Real-document ingestion | Five template image files: Docling OCR, labeled extraction, ingestion routing. Not golden 14/14 and not three-way match |

## Events

| When | Event |
|---|---|
| 2026-12-22 | Live `gpt-4o-mini` review of the 6 flag notes. `explainer_v1` kept. |
| 2026-12-22 | CPU Ollama sweep stopped. 100% CPU, RAM nearly gone. No scores written. |
| 2026-12-22 13:40Z | Arc GPU sweep `20261222-191058`. NPU half failed: `ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY` while `nuextract3` was still loaded. Selected `phi4-mini`. |
| 2026-12-22 | Not scored: Qwen3.5 NF4 unsupported on NPU 3720; Qwen3.5 INT4 compile stopped; Qwen3-0.6B asymmetric INT4 failed the NPU compiler. |
| 2026-12-22 13:58Z | NPU re-run `20261222-192832` after unloading Ollama. Selected Qwen2.5-1.5B INT4. Report sizes were blank. |
| 2026-12-22 16:18Z | Extra sweep `20261222-214818`, GPU and NPU. Selected Coder-1.5B NPU, 870 MB. Its price note said a 5.0% gap was within the 2% tolerance. The figure check and the rubric still passed it. |
| 2026-12-22 | `gpt-4o-mini` compare on the same judge. Golden explain 0.85, hard explain 0.833. Price note correctly said the gap exceeds 2%. |
| 2026-12-23 09:03Z | `phi4-mini` on Arc GPU, `extraction_v1`, `20261223-143346`. `hard-05` date `04-12-2026` read as `2026-04-12`. Match still 6/6. |
| 2026-12-23 | `extraction_v2` adds the DD-MM rule. Live extractor now loads v2. |
| 2026-12-23 09:18Z | Same GPU model re-run after v2, `20261223-144801`. Hard extraction 1.00, match 6/6. |
| 2026-12-23 | Explainer and judge wired to a deterministic `source_ref`. Not a score change. |
| 2026-12-23 16:15Z | OpenVINO Phi-4-mini INT4, `20261223-214501`. README cites this file as the local CPU measurement (p50 4.98s, p95 6.50s). The report's `runtime` field says `openvino-npu` because `eval_local.py` writes that label for every OpenVINO run. Processor is blank. |
| 2026-12-23 | Cloud Run revision `invoice-exception-desk-00004-vws`, Phi-4-mini on CPU. Three real uploads extracted every field. Warm upload ~22-24s. Not a 14-case sweep. |
| 2026-12-26 | `extraction_v3` probed on hand-transcribed text from five real samples. Docling OCR was not in that probe. |
| 2026-12-26 | RapidOCR switched from torch to onnxruntime after `IN1.png` failed on torch 2.16 (`weights_only` / legacy `.pth`). |
| 2026-12-26 | `eval_ingestion` on Phi-4-mini CPU: converted 5/5, OCR anchors 5/5, parsed 5/5, routing 5/5, mean labeled extraction 0.41. Report `eval_results/ingestion-20261226-235604`. Not a golden sweep. `/documents/submit` of `IN1.png` returned unverified / incomplete_extraction, tax_rate null. |
| 2026-12-27 | Toolkit JSON + `extraction_v4` / `po_ingestion_v2` / `grn_ingestion_v2`. `eval_ingestion` on Phi-4-mini CPU: converted 5/5, OCR 5/5, parsed 5/5, routing 5/5, mean labeled extraction 0.76. Report `eval_results/ingestion-20261227-182705`. IN1 1.00 unverified/incomplete_extraction; IN2 1.00 ready; PO1 0.20 unverified/inconsistent_extraction (OCR `00s`, garbled line math); PO2 0.60 unverified/inconsistent_extraction (OCR amount 5955, tax 18 vs printed 10); PO3 1.00 ready. Not a golden sweep. |
| 2026-12-28 | `extraction_v5` restores the percentage tax-rate wording after the v4 seed snapshot matched 12/14. The regenerated `fixtures/seed_snapshot.json` on Phi-4-mini CPU extracts 14/14 exactly and matches 14/14. Self-judged explanation quality in that snapshot is 0.90. The ingestion eval was not re-run on v5. |

Selection in these reports used the smallest download that passed the golden bars. Later quality review preferred Phi-4-mini notes. `qwen3.5:4b` also judged its own notes, so its explanation score is not independent.

## 2026-12-22 GPU sweep — `20261222-191058` — `extraction_v1` — Arc GPU

| Model | MB | Extract | Match | Explain | Figures | p50 s | Pass | Hard extract / match / explain |
|---|---:|---:|---:|---:|---|---:|---|---|
| `qwen3.5:0.8b` | 1261 | 0.97 | 11/14 | 0.79 | yes | 2.48 | no | 0.952 / 6/6 / 0.75 |
| `qwen3.5:2b` | 2559 | 1.00 | 14/14 | 0.75 | yes | 5.20 | yes | 1.00 / 6/6 / 0.75 |
| `phi4-mini` | 2376 | 1.00 | 14/14 | 0.95 | yes | 5.08 | yes | 0.976 / 6/6 / 1.00 |
| `qwen3.5:4b` | 3170 | 1.00 | 14/14 | 0.95 | yes | 6.25 | yes | 1.00 / 6/6 / 1.00 |
| invoice 0.5B GGUF | 379 | 0.84 | 3/14 | 0.71 | no | 1.63 | no | 0.833 / 2/6 / 0.70 |
| NuExtract-2.0-2B | 2213 | 0.43 | 1/14 | 0.32 | yes | 2.32 | no | 0.905 / 5/6 / 0.417 |
| `nuextract3:q4_k_m` | 3228 | 1.00 | 14/14 | 0.95 | yes | 8.21 | yes | 1.00 / 3/6 / unscored |

Golden parse was 100% on every scored row. `phi4-mini` missed only the `hard-05` date.

## 2026-12-22 NPU re-run — `20261222-192832` — Intel AI Boost

| Model | Extract | Match | Explain | Figures | p50 s | Pass | Hard extract / match / explain |
|---|---:|---:|---:|---|---:|---|---|
| Coder 0.5B INT4 | 0.98 | 12/14 | 0.29 | no | 4.95 | no | 0.976 / 6/6 / 0.417 |
| TinyLlama 1.1B INT4 | 0.95 | 12/14 | 0.80 | yes | 3.21 | no | 0.929 / 6/6 / 0.583 |
| Qwen2.5-1.5B INT4 | 1.00 | 14/14 | 0.80 | yes | 6.96 | yes | 1.00 / 6/6 / 0.833 |
| Phi-4-mini INT4 | 1.00 | 14/14 | 1.00 | yes | 9.59 | yes | 0.952 / 5/6 / 1.00 |

Phi-4-mini NPU missed `hard-05` date and unit price. The note invented $17,000 against a $1,700 PO and called a tax case a price mismatch.

## 2026-12-22 extra sweep — `20261222-214818`

| Model | Where | MB | Extract | Match | Explain | Figures | p50 s | Pass | Hard extract / match / explain |
|---|---|---:|---:|---:|---:|---|---:|---|---|
| `qwen2.5:0.5b` | GPU | 379 | 0.97 | 11/14 | 0.62 | no | 1.36 | no | 0.952 / 5/6 / 0.625 |
| `qwen2.5-coder:0.5b` | GPU | 379 | 1.00 | 14/14 | 0.50 | no | 1.58 | no | 1.00 / 6/6 / 0.417 |
| `qwen3:0.6b` | GPU | 498 | 1.00 | 14/14 | 0.70 | yes | 1.43 | no | 0.976 / 6/6 / 0.667 |
| LFM2.5-1.2B INT4 | NPU | 647 | 1.00 | 14/14 | 0.75 | no | 4.34 | no | 0.976 / 6/6 / 0.75 |
| `gemma3:1b` | GPU | 769 | 0.95 | 10/14 | 0.92 | no | 2.99 | no | 0.857 / 4/6 / 0.80 |
| Coder-1.5B INT4 | NPU | 870 | 1.00 | 14/14 | 0.80 | yes | 6.58 | yes | 1.00 / 6/6 / 0.833 |
| `qwen2.5:1.5b` | GPU | 940 | 1.00 | 14/14 | 0.85 | yes | 2.73 | yes | 1.00 / 6/6 / 0.917 |
| `nuextract-tiny-v1.5` | GPU | 948 | 1.00 | 14/14 | 0.75 | no | 2.27 | no | 0.976 / 6/6 / unscored |
| `qwen3:1.7b` | GPU | 1296 | 1.00 | 14/14 | 0.75 | yes | 3.23 | yes | 0.976 / 6/6 / 0.75 |
| Phi-3.5-mini INT4 | NPU | 1979 | 0.86 | 14/14 | 0.95 | yes | 10.17 | no | 0.976 / 6/6 / 0.833 |

## 2026-12-22 cloud baseline

| Model | Golden extract / match / explain | Hard extract / match / explain | Figures |
|---|---|---|---|
| `openai/gpt-4o-mini` | 1.00 / 14/14 / 0.85 | 1.00 / 6/6 / 0.833 | yes |

## 2026-12-23 reports still on disk

| Report | Model | Where | Prompt | Golden extract / match / explain | p50 / p95 s | Hard extract / match / explain |
|---|---|---|---|---|---|---|
| `20261223-143346` | `phi4-mini` | 100% GPU | v1 | 1.00 / 14/14 / 0.95 | 4.91 / 12.77 | 0.976 / 6/6 / 1.00 |
| `20261223-144801` | `phi4-mini` | 100% GPU | v2 | 1.00 / 14/14 / 0.95 | 4.91 / 12.60 | 1.00 / 6/6 / 1.00 |
| `20261223-214501` | Phi-4-mini INT4 | OpenVINO; README says CPU | v2 | 1.00 / 14/14 / 1.00 | 4.98 / 6.50 | 0.976 / 5/6 / 1.00 |

All three parsed 100% and passed the figure check. `20261223-143346` missed only the `hard-05` date. `20261223-214501` got the date right and missed `hard-05` unit price; match on that case was `price_mismatch` instead of the expected tax flag.

Current code defaults, separate from these scores: production README path is OpenVINO Phi-4-mini INT4 on CPU. `app.py` `LOCAL_MODEL_DEFAULT` is `phi4-mini`, and `OPENVINO_MODEL_DEFAULT` is `models/openvino/Phi-4-mini-instruct-int4-gq-ov`. README Option A2 still names Coder-1.5B as the NPU model.

## 2026-12-27 real-document ingestion — `ingestion-20261227-182705`

Phi-4-mini INT4 on CPU, Docling 2.159.1, toolkit JSON, `extraction_v4`.
Not golden 14/14 and not three-way match.

| Case | Extract | Routing | Status |
|---|---:|---|---|
| `real-in1` | 1.00 | yes | unverified / incomplete_extraction |
| `real-in2` | 1.00 | yes | ready |
| `real-po1` | 0.20 | yes | unverified / inconsistent_extraction |
| `real-po2` | 0.60 | yes | unverified / inconsistent_extraction |
| `real-po3` | 1.00 | yes | ready |

Converted 5/5, OCR anchors 5/5, parsed 5/5, routing 5/5, mean labeled
extraction 0.76. The 2026-12-26 run of the same five files scored 0.41
before the toolkit path.

## 2026-12-27 ingestion runs on disk and not previously tabulated

Same five template images, Phi-4-mini INT4 on CPU. Not golden 14/14.
Latency, tokens, and cost were not recorded.

| Report | Parsed | Routing | Mean labeled extraction |
|---|---|---|---:|
| `ingestion-20261227-172728` | 3/5 | 1/5 | 0.40 |
| `ingestion-20261227-180120` | 5/5 | 3/5 | 0.68 |
| `ingestion-20261227-181132` | 5/5 | 5/5 | 0.65 |
| `ingestion-20261227-182009` | 5/5 | 5/5 | 0.69 |

## Hosted-model cost and missing providers — checked 2026-12-30

`openai/gpt-4o-mini` remains the only hosted golden sweep. The compare
run started 2026-12-22T17:23:58Z and finished 2026-12-22T17:26:36Z.
Recovered from that run: golden parse 100%, extract 1.00, match 14/14,
explain 0.85, figures yes, extraction p50 2.99s; hard parse 100%,
extract 1.00, match 6/6, explain 0.833, figures yes, extraction p50 2.83s.
Judge `qwen3.5:4b`. Prompt was the then-live `extraction_v1` and
`explainer_v1`. Golden and hard p95, token counts, and cost were not
in the surviving record. `gpt-4o-mini-compare.json` is still absent
from `eval_results/`.

No report, log row, or session record shows a Claude Haiku or Gemini
Flash eval. Those models were not run.

No eval report recorded prompt tokens, completion tokens, or a list
price. Cost per run and cost per invoice are not measured for any
model. On 2026-12-30 the process environment had no `OPENROUTER_API_KEY`,
`ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`, `GEMINI_API_KEY`, or
`OPENAI_API_KEY`, and `.env` held no key assignment, so the hosted
runs were not repeated. Missing cost stays "not measured".

Golden p95 recovered only where a report excerpt survived:
`qwen3.5:0.8b` 10.46s and `phi4-mini` 27.45s on `20261222-191058`;
`phi4-mini` GPU 12.77s then 12.60s, and OpenVINO Phi-4-mini 6.50s,
on the 2026-12-23 reports still on disk. Other Dec 22 p95 values
were not recovered. Eval latency is the extraction call only.
