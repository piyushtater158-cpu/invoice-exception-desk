# Invoice Exception Desk

An accounts-payable three-way-match tool: an LLM extracts structured fields
from an invoice, deterministic code matches them against the purchase order
and goods receipt, and a human reviews whatever doesn't match. Built as a
portfolio project for a Ford Business Solutions GBS Accounting Skill Team
application (Job ID 75548) — not an official Ford product, no Ford branding
anywhere in the app.

## Reading the project

- [`docs/DESIGN.md`](docs/DESIGN.md) — the approved design doc: problem
  statement, premises, decisions (D1-D6), Next Steps, and the CEO/design/eng
  review concerns that shaped the build. `docs/TODOS.md` cites this by
  "Next Steps #N."
- [`docs/STAKEHOLDER_SUMMARY.md`](docs/STAKEHOLDER_SUMMARY.md) — the
  plain-language one-pager written for the hiring panel specifically, not a
  developer.
- [`docs/STATE_MACHINES.md`](docs/STATE_MACHINES.md) — the 4 state machines
  this system implements, written before the code that implements them.
- [`docs/TODOS.md`](docs/TODOS.md) — open items, honestly tracked, not
  silently dropped.
- [`prompts/CHANGELOG.md`](prompts/CHANGELOG.md) — the real v1-to-v2 prompt
  iteration story (a genuine defect found and fixed, not a synthetic one).

## Why this split (LLM extracts, code decides)

The model never decides whether an invoice is clean or flagged — `match.py`'s
fixed-priority rules do that deterministically (duplicate → missing PO →
price → quantity → tax). The LLM's only job is turning raw invoice text into
the 7 structured fields in `extraction.py`'s `InvoiceFields` schema. This
keeps the audit trail explainable: every flag traces to a specific rule and
a specific tolerance, never to "the model felt confident."

## Running it

Needs Python 3.11+. From the project root:

```bash
python -m venv .venv
source .venv/Scripts/activate      # Windows Git Bash; use .venv\Scripts\activate.bat on cmd
pip install -e ".[dev]"
```

The app refuses to start with neither a real model path nor an explicit offline
opt-in — it will never silently fake an LLM response. Pick one:

```bash
# Option A: local mode, Ollama on this machine (no cloud key)
# Ollama must already be serving on 127.0.0.1:11434
# GPU acceleration is optional, not required — Ollama runs these models fine
# on CPU-only machines too (e.g. Render), just slower. On a machine with an
# Intel Arc iGPU, enable it once (Ollama skips iGPUs by default):
#   [Environment]::SetEnvironmentVariable("OLLAMA_IGPU_ENABLE","1","User")
#   [Environment]::SetEnvironmentVariable("OLLAMA_VULKAN","1","User")
# then quit and restart Ollama. `ollama ps` shows the real result either way
# (e.g. "100% GPU" or "100% CPU") -- eval_local.py's report now records which
# one actually ran instead of assuming.
ollama pull qwen3.5:0.8b
ollama pull qwen3.5:2b
ollama pull qwen2.5:1.5b
ollama pull phi4-mini
ollama pull qwen3.5:4b
ollama pull hf.co/heartandkarma/invoice-receipt-bank-statement-0.5b-GGUF:Q4_K_M
ollama pull hf.co/numind/NuExtract-2.0-2B-GGUF
ollama pull numind/nuextract3:q4_k_m
export LLM_PROVIDER=ollama
export LOCAL_MODEL="phi4-mini"   # verified on this machine's Arc iGPU: 100% GPU,
                                  # p50 4.91s, passes every sweep bar (eval_results/
                                  # 20261223-143346.md). qwen2.5:1.5b is a smaller,
                                  # faster alternative from the same sweep if you'd
                                  # rather trade a bit of headroom for less download.
                                  # Both run unmodified on CPU-only machines too.
uvicorn app:app --reload

# Option A2: local NPU mode, Intel AI Boost via OpenVINO
# openvino/openvino-genai are core dependencies now (the Cloud Run deploy's
# own default provider, see Option A3), so no extra install step here --
# pip install -e ".[dev]" above already pulled them in.
# Needs an OpenVINO IR directory whose INT4 layout the NPU compiler accepts
# (symmetric INT4, not the official Qwen3.5 NF4/ASYM exports on this NPU 3720).
export LLM_PROVIDER=openvino
export LOCAL_DEVICE=NPU
export LOCAL_MODEL="models/openvino/Qwen2.5-Coder-1.5B-Instruct-int4-cw-ov"   # smallest overall passer, runs on Intel AI Boost
uvicorn app:app --reload

# Option A3: local CPU mode, no GPU/NPU/network required -- this is the
# deployed Cloud Run container's actual default (Dockerfile sets these same
# two env vars), so a real submission never calls an external model.
# Measured on this machine (Intel Core Ultra 5 225H, CPU only): 100% parse,
# 1.00 extraction, 14/14 match, 1.00 explanation quality, p50 4.98s / p95
# 6.50s (eval_results/20261223-214501.md) -- on par with the GPU-based
# phi4-mini result above, not the 30-90s a generic CPU-inference estimate
# would suggest. Cloud Run's own 2-vCPU number is confirmed separately below
# (Deployment section), since cloud vCPUs aren't the same silicon as this
# machine's.
export LLM_PROVIDER=openvino
export LOCAL_DEVICE=CPU
export LOCAL_MODEL="models/openvino/Phi-4-mini-instruct-int4-gq-ov"
uvicorn app:app --reload

# Option B: live mode, real OpenRouter calls
export LLM_PROVIDER=openrouter
export OPENROUTER_API_KEY="sk-or-..."
export EVAL_MODEL="openai/gpt-4o-mini"   # optional, this is the default
uvicorn app:app --reload

# Option C: fixture mode, fully offline, runs the real extract -> match ->
# explain pipeline against golden-set ground truth (never silently substituted
# for a live run — the UI always shows a "Fixture mode" banner when active)
export LLM_PROVIDER=fixture
# or: export DEMO_FIXTURE_MODE=1
uvicorn app:app --reload
```

`LLM_PROVIDER=ollama` wins even if an OpenRouter key is also present. A `.env`
file is loaded at startup for missing keys only; `open_router_api_key` is
accepted as an alias for `OPENROUTER_API_KEY`.

Then open `http://127.0.0.1:8000/queue`.

## Local model evals

Scoring stays in `eval_prompts.py` (per-field rupee/quantity/tax tolerances).
The sweep CLI reuses those scorers, freezes the judge on `qwen3.5:4b`, and
picks the smallest download that meets the bars:

```bash
python -m evaluation.eval_local --pull
python -m evaluation.eval_local --include-npu
```

`--include-npu` scores OpenVINO IR models on Intel AI Boost. Ollama cannot
target that NPU; it can use the Arc 130T iGPU after `OLLAMA_IGPU_ENABLE=1`.

That writes `eval_results/<timestamp>.json` and a markdown table. Bars on the
14 readable golden cases: 100% JSON parse, mean extraction >= 0.95, match
status 14/14, explanation quality >= 0.75, and every flagged note must repeat
the match-detail figures. `eval_hard_cases.json` is a harder wording slice
scored in the same run; 15/15 on the labeled golden text is not a production
invoice-accuracy claim.

If no single model passes every role, the CLI can recommend a split
extractor/explainer pair. If nothing passes, it reports the miss and does not
silently default to the tiniest model.

## Testing

```bash
pytest
```

221 tests, TDD throughout (red confirmed before every implementation). One
test is skipped unless `OPENROUTER_API_KEY` is set — it's a real network call
against OpenRouter, written honestly as a skip rather than mocked to look
like it passed:

```bash
export OPENROUTER_API_KEY="sk-or-..."
pytest tests/llm/test_llm_client.py -k real_call -v
```

## Architecture

```
fixtures/golden_cases.json  ->  core/extraction.py  ->  core/match.py  ->  core/explainer.py  ->  core/pipeline.py
(15 test invoices)              (LLM extracts            (code decides     (LLM writes          (orchestrates
                                  7 fields,                clean/flagged,   a plain-             all of the above,
                                  Docling-style             never the        English note         stores results via
                                  confidence                model)           on a flag)           core/storage.py)
                                  routing)
                                                                                                          |
                                                                                                          v
                                                                                                    core/storage.py
                                                                                                (sole owner of
                                                                                             .data/invoices.json,
                                                                                             .data/audit_log.json)
                                                                                                          |
                                                                                                          v
                                                                                                       app.py
                                                                                             (FastAPI review UI:
                                                                                              /queue, /invoice/{id},
                                                                                              /scorecard, /runbook)
```

Package layout: `core/` — business rules (extraction, match, explainer,
storage, pipeline). `ingestion/` — turning a real uploaded document into the
pipeline (Docling conversion, the shared ingest→confidence→route logic, the
doc-type registry, the `/documents` demo). `llm/` — model serving and the
prompt/response plumbing around it. `evaluation/` — offline scoring, the
benchmark CLI, and the golden dataset. `config/` — startup-time configuration
and the deploy-time snapshot seeder. `app.py` and `paths.py` stay at the repo
root: `app.py` is the `uvicorn app:app` entrypoint the Dockerfile's `CMD`
names, and `paths.py` is the single place every other module gets its
repo-relative paths (`prompts/`, `fixtures/`, `templates/`, `static/`, …)
from — no module computes its own `Path(__file__).resolve().parent` anymore.

Single-source-of-truth schema (never hand-copied): `InvoiceFields` in
`extraction.py` and `ExceptionType`/`PurchaseOrder`/`GoodsReceipt` in
`match.py` are each defined exactly once; every other module imports them.
Regression tests (`ast`-based structural checks, `ALL_FIELDS == set(...)`)
catch any future silent re-divergence.

`document_ingestion.py` holds the shared extract→confidence→route pipeline
(`ingest_fields`/`ingest_with_routing`), generic over any pydantic schema and
system prompt. `extraction.py` is a thin wrapper over it for invoices;
`PurchaseOrder`/`GoodsReceipt` (`match.py`) carry the same confidence shape so
a low-confidence PO or GRN flags `po_unverified`/`grn_unverified` in
`three_way_match` instead of being silently compared against — one shared
implementation instead of three near-duplicates.

See `STATE_MACHINES.md` for the 4 implicit state machines this system
actually runs (invoice lifecycle, extraction confidence routing, the
review-action button, and the sequential audit-log append invariant) —
written before implementation so the code was built to an explicit spec.

## Prompt iteration

`prompts/explainer_v1.md` and `prompts/judge_v1.md` are still at v1. Per a
design-review decision (D6), prompt iteration only happens against **real**
rejections or defects, never synthetic or self-graded ones. A real review pass
has been conducted on the explainer (live mode, real model output): the
reviewer checked the match notes and AI explanations and found no defects —
`explainer_v1.md` needed no changes. That verdict is logged in
`prompts/CHANGELOG.md`, and is corroborated by an automated LLM-judge pass
(`eval_prompts.judge_explanation_quality`, run during live-mode startup)
scoring 100% on the 4-criteria rubric, now checked against the literal source
citation each explanation must contain (not just "sounds concrete enough").

`prompts/extraction_v1.md` has a real v2. Probing v1 against
`eval_hard_cases.json`'s harder-wording slice (on `phi4-mini`, this machine's
Arc iGPU) surfaced a genuine defect: an ambiguous "04-12-2026" date (no month
name) was read as MM-DD instead of the DD-MM convention these invoices
actually use, confirmed by calling the extractor directly on that exact case.
`extraction_v2.md` fixes it with one added sentence; re-verified fixed, golden
set unaffected (still 14/14). `extraction.py` now loads v2 as the live
default. Full story in `prompts/CHANGELOG.md`.

## Document intake

`/documents` is a real intake system, not a replay of fixed samples. Submit a
PDF, DOCX, or image (any type `docling` actually parses); `docling_adapter.py`
runs real Docling conversion — verified by hand against both a real PDF
(Docling's layout/OCR model, downloaded once from Hugging Face Hub and cached
locally) and a real plain-text file. The converted text goes through
`document_ingestion.py`'s shared pipeline via `document_types.py`'s registry
(`doc_type -> schema, prompt, required_fields, merge_fn` — invoice/po/grn
today, a 4th real type is a registry entry, not new route code).

A **ready** result (confidence above threshold) really merges into live
state: a PO/GRN updates `app.state.pos`/`grns` so future invoice matching
sees it for real; an invoice runs the actual `three_way_match` and lands in
the real queue. An **unverified** result is shown but never merged — same
"never compare against an unverified number" principle as everywhere else in
this app. This is a deliberate extension of the no-auth posture (D3): an
unauthenticated, unlisted-URL app now has a write surface that can alter live
match outcomes, accepted explicitly after the tradeoff was raised.

Confidence for a real upload is Docling's own `ConfidenceReport.low_score` —
the weakest of its OCR/layout/parse/table sub-scores, averaged across pages
(the conservative choice: a false "ready" risks posting a wrong number into
a live three-way match, a false "unverified" costs one human glance). This is
**document-level, never per-field** — Docling has no mechanism that maps a
score back to "this is the amount field," so the upload panel shows one
honest number, not a dict dressed up to look per-field. Non-PDF/image
formats (DOCX, TXT, HTML, …) run through Docling's `SimplePipeline`, which
populates no confidence at all — that case is reported as "unmeasured" and
routed to **unverified** explicitly, never defaulted to "ready" because a
NaN comparison happened to come back false. A short-but-clearly-OCR'd scan
(verified by hand: 3 characters, read with 0.87 recognition confidence) is
separately capped to 0 — Docling's score measures how clearly what it found
was read, never how much was found, so "not enough content to extract from"
needs its own check. Labeled as such in the UI and here, not presented as
more rigorous than it is; see Known Gaps.

Fixture mode can only recognize the golden-set's pre-registered prompts, so a
real submission there always comes back unverified — submitting a real
document is a live/local-mode feature, and the `/documents` page says so.

## Deployment (Google Cloud Run)

Moved off Render: Render's free tier (512MB RAM) can't run Docling + torch
for the real document-upload path, and Hugging Face Spaces' Docker SDK now
requires a paid plan. Cloud Run gives 4GB/2 vCPU on a scale-to-zero billing
model with no local Docker daemon required to deploy (`--source .` triggers
a remote Cloud Build).

**What's different from a plain "pip install and run":**
- `Dockerfile` installs CPU-only torch first (PyTorch's own documented
  `--extra-index-url` pattern) — plain `pip install docling` on linux/amd64
  pulls ~2.5-3GB of unused CUDA wheels otherwise.
- Docling's layout/tableformer/rapidocr weights are pre-baked into the image
  at build time (`docling-tools models download`), so a cold-started
  container never reaches Hugging Face Hub on a reviewer's first upload.
- The 15-invoice demo seed runs from a **committed snapshot**
  (`SEED_SOURCE=snapshot`, the image's default), not a live LLM re-run on
  every cold start — see `seed_snapshot.py`'s module docstring and the mode
  banner at the top of every page. `/documents/submit` (real uploads) stays
  fully live regardless; the snapshot governs the demo seed only. This also
  closes the old "live-mode startup unsafe for a cold restart" risk outright
  rather than working around it.

**Deploy:**
```bash
gcloud auth login
gcloud config set project YOUR_PROJECT_ID
gcloud services enable run.googleapis.com cloudbuild.googleapis.com secretmanager.googleapis.com

# Mandatory first: bake the snapshot with a real key, then commit it. This is
# the ONLY place OPENROUTER_API_KEY is still used -- the deployed container
# itself needs no Secret Manager binding at all (see "CPU-only, no external
# model routing" below).
python -m config.seed_snapshot --write

gcloud run deploy invoice-exception-desk \
  --source . \
  --region=us-central1 \
  --allow-unauthenticated \
  --memory=8Gi --cpu=2 \
  --min-instances=0 --max-instances=2 --concurrency=8 \
  --timeout=600 --cpu-boost
```

No `--set-env-vars` / `--set-secrets`: the Dockerfile's own `ENV` defaults
(`LLM_PROVIDER=openvino`, `LOCAL_DEVICE=CPU`, `LOCAL_MODEL=/opt/models/
phi4-mini-ov`) are the deployed production config — passing
`--set-env-vars=LLM_PROVIDER=openrouter,...` here would silently override
them back to the external provider this change exists to remove. No
`--no-cpu-throttling` (nothing runs outside request handling once seeding is
snapshot-based — it would only bill idle CPU against the scale-to-zero
choice). No `--min-instances=1` (the snapshot already makes a cold start
cheap enough that paying to stay warm isn't needed).

### CPU-only, no external model routing

A real `/documents/submit` upload is extracted entirely in-process by
`llm_client.OpenVINOClient` running `OpenVINO/Phi-4-mini-instruct-int4-gq-ov`
(baked into the image at build time, `Dockerfile`'s `huggingface_hub.
snapshot_download` step) — never routed to OpenRouter or any other external
model provider. `--memory` moved from 4Gi to **8Gi** for this: measured
locally (Intel Core Ultra 5 225H, in-process, same libraries the container
runs), the OpenVINO pipeline alone peaks at **~4.64GB RSS** after model
load + first inference (model load: ~2.5GB; a further ~2.1GB during the
first generate call, for KV-cache/activation buffers — stable after that,
confirmed by a second call showing no further growth). That's before
Docling's own torch/rapidocr pipeline is counted in the same process, which
is why 4Gi (the figure that worked for Docling alone) wasn't going to hold.

**Measured on the real redeploy (2026-12-23), not assumed from the local
probe alone:**
- Revision `invoice-exception-desk-00004-vws`, confirmed via `gcloud run
  services describe` to carry **no env vars at all** — the Dockerfile's
  `ENV` defaults are genuinely in control, not an env var simply set to the
  same value. The mode banner read "Local mode — phi4-mini-ov on CPU" on
  this date; a local Phi-4 model now reads "Committed mode" instead, since
  it's the exact family baked into the image and committed into
  `seed_snapshot.json` — every other local model still reads "Local mode."
- First real upload after this redeploy (cold: model load + compile +
  first generate, on top of Docling's own cold import): **~144s**. Slower
  than the pre-this-change ~55s figure below, as expected — there are now
  two models' worth of one-time load cost instead of one.
- Every real upload after that on the same warm instance: **~22-24s**
  (two consecutive real submissions: 22.6s, 24.5s) — all three test
  submissions extracted every field correctly (vendor, invoice number,
  date, PO reference, quantity, unit price, tax rate all exact matches
  against the real input text). Notably slower than this machine's local
  p50 of 4.98s for the same model — Cloud Run's 2 vCPU is evidently weaker
  or more throttled for this workload than a dedicated Ultra 5 225H core;
  reported honestly rather than assumed to carry over from the local
  number, which is exactly why this step existed.
- 8Gi held with zero OOM: `gcloud logging read` over the test window shows
  **zero ERROR-severity entries** and no crash/restart.
- Confirmed no external model routing: the only log lines mentioning
  "openrouter" are Cloud Run's own historical audit-log snapshots of the
  *previous* revisions' now-removed config (`OPENROUTER_API_KEY` env/secret
  names) — there is no live request to `openrouter.ai` in the logs, and
  there's no key bound to the service for that path to use even if selected.

**Live:** https://invoice-exception-desk-uqsdbxdsmq-uc.a.run.app

**Measured, not predicted** (2026-12-23, first real deploy):
- First build (fresh Artifact Registry repo + pre-baking Docling's weights):
  succeeded on the first attempt, no Dockerfile/dependency fixes needed. Combined
  Artifact Registry repo size across both builds: ~2.6GB.
- Cold start to first byte on `/queue` (fresh revision, nothing warm yet):
  **~1.1s** — this is the number the snapshot-seeding fix (Next Steps risk,
  TODOS.md) exists to produce; the old live-reseed path measured ~110s+.
- First real upload (`/documents/submit`) after a cold start: **~55s** —
  the one-time cost of lazily importing torch and loading Docling's
  layout/OCR models into memory (`docling_adapter._get_converter()`'s
  lazy-build, by design — see Phase 2's module docstring). Every upload
  after that on the same warm instance: **~2-5s**. Worth knowing if a
  reviewer's very first click happens to be an upload rather than the queue.
- Verified against real files, not just unit tests: a real PDF
  (`sample_purchase_order.pdf`) came back **Ready**, confidence low 0.69 /
  mean 0.84, grade "fair"; a plain `.txt` file came back **Unverified ·
  confidence unavailable** (the NaN-branch fix firing correctly — Docling's
  SimplePipeline never scores non-PDF/image formats); a deliberately sparse
  scan came back **Unverified · low confidence** (the minimum-recovered-text
  floor correctly overriding Docling's otherwise-high OCR-clarity score).
- Zero ERROR-severity log entries during or after these tests — no OOM, no
  crash.
- One real deploy-time fix needed beyond what local testing caught: the
  Cloud Run service's default compute service account had no Secret
  Manager access until granted explicitly
  (`gcloud secrets add-iam-policy-binding ... --role=roles/secretmanager.secretAccessor`)
  — not obvious from local runs, where the key just comes from `.env`.

Recording the demo video (Next Steps #10) still needs a human with a screen
recorder — not something done from here.

## Known gaps (honest, not hidden)

- `golden_cases.json`'s 15 seeded invoices still use simulated `raw_text`/
  `simulated_confidence`, not real Docling parsing — only a genuinely
  submitted document (`/documents`) goes through real Docling conversion.
  The seeded golden set is intentionally left alone so the documented
  "15 invoices" figure and existing test suite stay stable.
- Real-upload confidence (`/documents/submit`) is Docling's real
  `ConfidenceReport.low_score`, but it is **document-level, never per-field**
  — Docling has no field-to-score mapping at all, so there is no way to show
  "the amount field was read at 0.6 confidence" for a real upload, only "this
  document was read at 0.6 confidence." The 15-invoice seed's
  `simulated_confidence` remains per-field and simulated for that reason —
  see "Document intake" above.
- Extraction accuracy and explanation-quality scorecard figures are real in
  local Ollama mode, local OpenVINO NPU mode, and OpenRouter live mode; fixture mode shows
  "not computed"/"not yet computed," never a faked number — fixture mode
  deliberately never runs the judge against a canned placeholder explanation.
- A submitted PO/GRN/invoice that routes "ready" merges into live
  in-memory state for the rest of this server run, same no-persistence
  boundary as everything else — restarting the server resets it, same as the
  rest of the app's state.
- Not yet deployed to Render; no demo video recorded (Next Steps #10). Git
  history exists locally (`git init`, one commit on `dev`) but hasn't been
  pushed to a GitHub remote yet — also needs the user.
