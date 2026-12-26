# Invoice Exception Desk

Read `docs/MODEL_EVAL_LOG.md` before citing a model score or recommending a model. `eval_results/` is gitignored and currently holds only the three 2026-12-23 reports. Do not invent scores for a missing report.

Eval contract: 14 readable golden cases, hard slice scored separately, judge frozen on `qwen3.5:4b`. Pass bars are 100% parse, extraction >= 0.95, match 14/14, explanation >= 0.75, and the figure check. The live scorecard explanation number is the serving model judging itself. `qwen3.5:4b` explanation scores are not independent. The figure check does not catch a note that cites the right numbers and still says a 5% gap is inside a 2% tolerance.

`core/extraction.py` loads `extraction_v2`. Golden 14/14 is not a production invoice-accuracy claim. Match decisions stay in `core/match.py`.

Production path in the README is OpenVINO Phi-4-mini INT4 on CPU. As of 2026-12-26, `app.py`'s defaults (`OPENVINO_MODEL_DEFAULT`, `OPENVINO_DEVICE_DEFAULT`) match this, and `LLM_PROVIDER` with no value set also resolves to it — there is no OpenRouter/external-routing client left anywhere in the codebase (removed; historical eval runs that used it are still recorded in `docs/MODEL_EVAL_LOG.md` and `prompts/CHANGELOG.md`, which stay as-is).
