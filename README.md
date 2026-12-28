<div align="center">

<img src="docs/assets/banner.svg" alt="Invoice Exception Desk — The AI extracts, deterministic code decides" width="100%">

[![Python](https://img.shields.io/badge/python-3.11%2B-blue?style=flat-square)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.168-009688?style=flat-square)](requirements.txt)
[![Tests](https://img.shields.io/badge/tests-362%20passing-brightgreen?style=flat-square)](#testing)
[![LLM](https://img.shields.io/badge/LLM-Phi--4--mini%20(local)-6929c4?style=flat-square)](#cpu-only-no-external-model-routing)
[![External calls](https://img.shields.io/badge/external%20API%20calls%20in%20production-zero-success?style=flat-square)](#cpu-only-no-external-model-routing)
[![Deploy](https://img.shields.io/badge/deploy-Google%20Cloud%20Run-4285F4?style=flat-square)](#deployment-google-cloud-run)

**[Design doc](docs/DESIGN.md)** · **[Stakeholder summary](docs/STAKEHOLDER_SUMMARY.md)**

</div>

An accounts-payable three-way-match tool: an LLM extracts structured fields
from an invoice, deterministic code matches them against the purchase order
and goods receipt, and a human reviews whatever doesn't match. Built as a
portfolio project for a Ford Business Solutions GBS Accounting Skill Team
application (Job ID 75548) — not an official Ford product, no Ford branding
anywhere in the app.

## See it in action

Four real screenshots of the app actually running (offline fixture mode,
golden-set data — not mockups).

| Exception Queue | Flagged invoice detail |
|---|---|
| ![Exception Queue](docs/assets/screenshot-queue.jpg) | ![Flagged invoice detail](docs/assets/screenshot-detail.jpg) |
| 15 invoices, routed clean/flagged by the real match engine | Price mismatch: invoice `176.4` vs PO `168.0`, highlighted in red, with the exact tolerance and source citation |

| Stakeholder Scorecard | Document Ingestion |
|---|---|
| ![Stakeholder Scorecard](docs/assets/screenshot-scorecard.jpg) | ![Document Ingestion](docs/assets/screenshot-documents.jpg) |
| Straight-through rate computed from real routing outcomes; accuracy/quality gauges show "not computed" rather than a faked number in fixture mode | Real Docling OCR + extraction, live on a real upload, not a replay of fixed samples |

## The AI extracts. Deterministic code decides.

The model never decides whether an invoice is clean or flagged —
[`core/match.py`](core/match.py)'s fixed-priority rules do that
deterministically (duplicate → missing PO → PO unverified → GRN unverified →
price → quantity → tax). The LLM's only job is turning raw invoice text into
the 7 structured fields in [`core/extraction.py`](core/extraction.py)'s
`InvoiceFields` schema, through a floor-then-threshold confidence gate:

```mermaid
flowchart LR
    A["Raw text\n(Docling OCR for\nreal uploads)"] --> B{"Recovered text\n< 20 chars?"}
    B -- yes --> Z["confidence = 0.0\n(nothing to extract)"]
    B -- no --> C["LLM extracts 7 fields\n(Pydantic-validated JSON)"]
    C --> D{"mean(field\nconfidences) ≥ 0.5 ?"}
    Z --> D
    D -- no --> E["Manual entry\n(never auto-compared)"]
    D -- yes --> F["core/match.py\nfixed-priority rules"]
    F --> G["Clean"]
    F --> H["Flagged\n(duplicate / PO / GRN /\nprice / qty / tax)"]

    style Z fill:#da1e28,color:#fff
    style E fill:#8e6a00,color:#fff
    style G fill:#198038,color:#fff
    style H fill:#0f62fe,color:#fff
```

The LLM never self-reports its own certainty (decided: D5) — confidence comes
from measured scan/parse quality, never the model's opinion of itself. This
keeps the audit trail explainable: every flag traces to a specific rule and a
specific tolerance, never to "the model felt confident."

## Reading the project

- [`docs/DESIGN.md`](docs/DESIGN.md) — the approved design doc: problem
  statement, premises, decisions (D1-D6), Next Steps, and the CEO/design/eng
  review concerns that shaped the build. That file is a dated 2026-12-21–23
  snapshot; current deploy and TODO status live in this README and
  `docs/TODOS.md`.
- [`docs/STAKEHOLDER_SUMMARY.md`](docs/STAKEHOLDER_SUMMARY.md) — the
  plain-language one-pager written for the hiring panel specifically, not a
  developer.
- [`docs/STATE_MACHINES.md`](docs/STATE_MACHINES.md) — the 4 state machines
  this system implements, written before the code that implements them.
- [`docs/TODOS.md`](docs/TODOS.md) — open items, honestly tracked, not
  silently dropped.
- [`prompts/CHANGELOG.md`](prompts/CHANGELOG.md) — the real prompt
  iteration story through `extraction_v5` (genuine defects found and fixed,
  not synthetic ones).
- [`docs/MODEL_EVAL_LOG.md`](docs/MODEL_EVAL_LOG.md) — model-run scores,
  which eval was a golden sweep versus a prompt probe or deploy check, and
  which raw reports are still in `eval_results/`.

## Architecture

```mermaid
graph TD
    FX["fixtures/golden_cases.json\n(15 test invoices)"] --> EX
    subgraph core["core/ — business rules"]
        EX["extraction.py\nLLM → 7 fields"] --> MA["match.py\nfixed-priority rules"]
        MA --> EXP["explainer.py\nplain-English note on a flag"]
        EXP --> PI["pipeline.py\norchestrates the above"]
        PI --> ST["storage.py\nsole owner of .data/*.json"]
    end
    ST --> APP["app.py\nFastAPI review UI\n/queue /invoice/{id} /scorecard /runbook"]

    ING["ingestion/\nDocling conversion, shared\ningest→confidence→route,\ndoc-type registry"] -.-> EX
    LLMPKG["llm/\nmodel serving +\nprompt/response plumbing"] -.-> EX
    EVAL["evaluation/\noffline scoring,\nbenchmark CLI, golden set"] -.-> PI
    CFG["config/\nstartup config,\ndeploy-time snapshot seed"] -.-> APP

    classDef core fill:#0f62fe,color:#fff,stroke:none
    classDef sat fill:#f4f4f4,color:#161616,stroke:#8d8d8d
    class FX,EX,MA,EXP,PI,ST,APP core
    class ING,LLMPKG,EVAL,CFG sat
```

`app.py` and `paths.py` stay at the repo root: `app.py` is the
`uvicorn app:app` entrypoint the Dockerfile's `CMD` names, and `paths.py` is
the single place every other module gets its repo-relative paths (`prompts/`,
`fixtures/`, `templates/`, `static/`, …) from — no module computes its own
`Path(__file__).resolve().parent` anymore.

Single-source-of-truth schema (never hand-copied): `InvoiceFields` in
`core/extraction.py` and `ExceptionType`/`PurchaseOrder`/`GoodsReceipt` in
`core/match.py` are each defined exactly once; every other module imports
them. Regression tests (`ast`-based structural checks, `ALL_FIELDS ==
set(...)`) catch any future silent re-divergence.

`ingestion/document_ingestion.py` holds the shared extract→confidence→route
pipeline (`ingest_fields`/`ingest_with_routing`), generic over any pydantic
schema and system prompt. `core/extraction.py` is a thin wrapper over it for
invoices; `PurchaseOrder`/`GoodsReceipt` (`core/match.py`) carry the same
confidence shape so a low-confidence PO or GRN flags
`po_unverified`/`grn_unverified` in `three_way_match` instead of being
silently compared against — one shared implementation instead of three
near-duplicates.

See [`docs/STATE_MACHINES.md`](docs/STATE_MACHINES.md) for the 4 implicit
state machines this system actually runs (invoice lifecycle, extraction
confidence routing, the review-action button, and the sequential audit-log
append invariant) — written before implementation so the code was built to
an explicit spec.

## Provider abstraction

Every LLM call goes through one `LLMClient` protocol ([`llm/llm_client.py`](llm/llm_client.py)),
so swapping the provider never touches extraction, matching, or explanation code:

| Client class | Use case | Mechanism |
|---|---|---|
| `FakeLLMClient` | Unit tests | Canned responses, no network ever |
| `FixtureLLMClient` | Offline demo | Exact-string lookup against golden-set text |
| `OllamaClient` | Local development | Real local inference via a local Ollama server |
| `OpenVINOClient` | **Production path, and the default** | Runs a local IR model in-process on CPU/GPU/NPU — **zero external network calls** |

There is no external-model-routing client in this module at all — every real
adapter talks to a server on this machine (Ollama) or runs the model
in-process (OpenVINO). The system runs the local Phi-4-mini model by default
with no configuration required; `LLM_PROVIDER` only ever picks *which* local
backend, never whether the call leaves the machine.

## Measured, not claimed

Every number below is a real measurement (`eval_results/`, Cloud Run's own
logs) — fixture mode's own scorecard refuses to show a computed figure it
didn't actually run, and this table holds the same bar.

| Metric | Value | What it means |
|---|---|---|
| Extraction latency, CPU (Phi-4-mini, INT4) | **4.98s p50** | In-process OpenVINO inference, no GPU |
| Extraction latency, Arc iGPU | **4.91s p50** | Near-parity with CPU (~1.2% delta) — no GPU tax to pay |
| Cold start, snapshot seed | **1.1s** | `SEED_SOURCE=snapshot` bypasses the live LLM reseed entirely |
| Cold start, old live reseed | **~110s** | What a cold start cost before the snapshot fix (15 real invoices, re-run every boot) |
| Memory, peak RSS | **~4.64GB** | 2.5GB model weights + 2.14GB KV-cache/activations on first generate |
| Container memory limit | **16Gi** | 8Gi OOMed on first real upload after RapidOCR moved to onnxruntime (8232 MiB used); 4 vCPU required above 8Gi |
| Test suite | **362 passed, 0 skipped** | Every test runs unconditionally — there's no external-network client left to skip without a key |

## Running it

Needs Python 3.11+. From the project root:

```bash
python -m venv .venv
source .venv/Scripts/activate      # Windows Git Bash; use .venv\Scripts\activate.bat on cmd
pip install -e ".[dev]"
```

With no configuration at all, the app runs the local OpenVINO Phi-4-mini
model on CPU — the same model and device the production deploy uses. There
is no external-model-routing path to fall back to; the only other choices
are a different local backend, or an explicit offline opt-in for the demo
(it will never silently fake an LLM response). Pick one:

```bash
# Option A: local mode, Ollama on this machine (no cloud key)
# Ollama must already be serving on 127.0.0.1:11434
# GPU acceleration is optional, not required — Ollama runs these models fine
# on CPU-only machines too, just slower. On a machine with an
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

# Option A3: local CPU mode, no GPU/NPU/network required -- this is both the
# deployed Cloud Run container's actual default (Dockerfile sets these same
# two env vars) AND this app's own default with no LLM_PROVIDER set at all,
# so a real submission never calls an external model, configured or not.
# Measured on this machine (Intel Core Ultra 5 225H, CPU only): 100% parse,
# 1.00 extraction, 14/14 match, 1.00 explanation quality, p50 4.98s / p95
# 6.50s (eval_results/20261223-214501.md) -- on par with the GPU-based
# phi4-mini result above, not the 30-90s a generic CPU-inference estimate
# would suggest. Cloud Run's own upload latency is confirmed separately
# below (Deployment section), since cloud vCPUs aren't the same silicon as
# this machine's.
export LLM_PROVIDER=openvino   # optional -- this is the default with no LLM_PROVIDER set
export LOCAL_DEVICE=CPU
export LOCAL_MODEL="models/openvino/Phi-4-mini-instruct-int4-gq-ov"
uvicorn app:app --reload

# Option B: fixture mode, fully offline, runs the real extract -> match ->
# explain pipeline against golden-set ground truth (never silently substituted
# for a live run — the UI always shows a "Fixture mode" banner when active)
export LLM_PROVIDER=fixture
# or: export DEMO_FIXTURE_MODE=1
uvicorn app:app --reload
```

A `.env` file is loaded at startup for missing keys only; values already set
in the environment always win. There is no external-model-routing provider
to configure — `LLM_PROVIDER` only ever picks a local backend.

Then open `http://127.0.0.1:8000/queue`.

## Local model evals

Scoring stays in `evaluation/eval_prompts.py` (per-field rupee/quantity/tax tolerances).
The sweep CLI reuses those scorers, freezes the judge on `qwen3.5:4b`, and
picks the smallest download that meets the bars:

```bash
python -m evaluation.eval_local --pull
python -m evaluation.eval_local --include-npu
```

`--include-npu` scores OpenVINO IR models on Intel AI Boost. Ollama cannot
target that NPU; it can use the Arc 130T iGPU after `OLLAMA_IGPU_ENABLE=1`.

That writes `eval_results/<timestamp>.json` and a markdown table. The
running score log, including runs whose raw reports are no longer on disk,
is [`docs/MODEL_EVAL_LOG.md`](docs/MODEL_EVAL_LOG.md). Bars on the
14 readable golden cases: 100% JSON parse, mean extraction >= 0.95, match
status 14/14, explanation quality >= 0.75, and every flagged note must repeat
the match-detail figures. `eval_hard_cases.json` is a harder wording slice
scored in the same run; 15/15 on the labeled golden text is not a production
invoice-accuracy claim.

If no single model passes every role, the CLI can recommend a split
extractor/explainer pair. If nothing passes, it reports the miss and does not
silently default to the tiniest model.

A separate ingestion eval scores five real template files in
`fixtures/real_samples/` through Docling OCR, extraction, and routing.
It does not use the golden-set 14/14 bars and does not match those
samples against `data/purchase_orders.csv`. Reports are written to
`eval_results/ingestion-<timestamp>.json` and `.md`:

```bash
python -m evaluation.eval_ingestion
```

## Testing

```bash
pytest
ruff check .
```

362 tests, TDD throughout (red confirmed before every implementation). Every
test runs unconditionally — the LLM client tests fake the transport (Ollama)
or the pipeline (OpenVINO) rather than skipping, since there's no real
network call to gate on a key anymore. The real invoice-image conversion
test runs Docling OCR; the rest of the Docling unit tests still mock the
converter.

## Prompt iteration

`prompts/explainer_v1.md` and `prompts/judge_v1.md` are still at v1. Per a
design-review decision (D6), prompt iteration only happens against **real**
rejections or defects, never synthetic or self-graded ones. A real review pass
has been conducted on the explainer (local mode, real model output): the
reviewer checked the match notes and AI explanations and found no defects —
`explainer_v1.md` needed no changes. That verdict is logged in
`prompts/CHANGELOG.md`, and is corroborated by an automated LLM-judge pass
(`eval_prompts.judge_explanation_quality`, run during local-mode startup)
scoring 100% on the 4-criteria rubric, now checked against the literal source
citation each explanation must contain (not just "sounds concrete enough").

`prompts/extraction_v1.md` has a real v2. Probing v1 against
`eval_hard_cases.json`'s harder-wording slice (on `phi4-mini`, this machine's
Arc iGPU) surfaced a genuine defect: an ambiguous "04-12-2026" date (no month
name) was read as MM-DD instead of the DD-MM convention these invoices
actually use, confirmed by calling the extractor directly on that exact case.
`extraction_v2.md` fixes it with one added sentence; re-verified fixed, golden
set unaffected (still 14/14).

`extraction_v2.md` has a real v3. Running real, non-synthetic invoice samples
through the live model (not golden-set cases — every golden/hard case always
states an explicit PO reference and tax rate, which real invoices don't
always do) surfaced three genuine defects: a missing tax rate got guessed
rather than reported absent, a date didn't always get normalized despite the
prompt's explicit instruction, and a multi-line invoice's blended unit price
came back with 14 decimal places. `extraction_v3.md` fixes the prompt side;
`InvoiceFields` (`core/extraction.py`) backs each fix with a code-level
guarantee that doesn't depend on the model's wording compliance (`tax_rate`
is now nullable and routes an incomplete extraction to manual_entry; dates
and prices are validated/rounded regardless of what the model returned).
Re-verified against the live model after the fix; golden set unaffected
(still 14/14).

`extraction_v3.md` has a real v4. The 2026-12-26 real-sample ingestion eval
converted 5/5 but mean labeled extraction was 0.41, because the model was
given flattened Docling text and had to invent vendors and multi-line
blends. `extraction_v4.md` (and `po_ingestion_v2.md` / `grn_ingestion_v2.md`)
read the Docling toolkit JSON, name letterhead versus customer-party roles,
and copy code-computed blended totals only when line math closes.
`extraction_v4.md` has a real v5. The snapshot regenerated with v4 returned
tax rates as fractions (0.12 for 12%) on two clean golden invoices, dropping
golden match to 12/14. `extraction_v5.md` restores the percentage convention
and is the live default in `core/extraction.py`. The snapshot regenerated
with v5 matches 14/14 again. Full story in `prompts/CHANGELOG.md`.

## Document intake

`/documents` is a real intake system, not a replay of fixed samples. Submit a
PDF, DOCX, or image (any type `docling` actually parses); `docling_adapter.py`
runs real Docling conversion on RapidOCR's onnxruntime backend (the torch
RapidOCR checkpoints fail to load on torch 2.16). A real invoice image
(`fixtures/real_samples/IN1.png`) converts in the regular pytest suite.
Conversion now keeps a toolkit JSON envelope: full text including furniture
and picture children, labeled blocks, tables, parsed line items,
code-computed totals, document-level confidence, and a consistency report.
The extractor reads that JSON. Blended quantity and unit price are computed
in code when line arithmetic closes; match still uses those two figures.
The converted document goes through
`document_ingestion.py`'s shared pipeline via `document_types.py`'s registry
(`doc_type -> schema, prompt, required_fields, merge_fn` — invoice/po/grn
today, a 4th real type is a registry entry, not new route code).

A **ready** result (confidence above threshold) really merges into live
state: a PO/GRN updates `app.state.pos`/`grns` so future invoice matching
sees it for real; an invoice runs the actual `three_way_match` and lands in
the real queue. An **unverified** result is shown but never merged — same
"never compare against an unverified number" principle as everywhere else in
this app. Routing priority is parse failure, then confidence unavailable,
then low confidence, then incomplete extraction, then inconsistent
extraction (line math or identity fields that disagree with the page).
This is a deliberate extension of the no-auth posture (D3): an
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
requires a paid plan. Cloud Run is the current host, deployed at **16Gi /
4 vCPU** on a scale-to-zero billing model with no local Docker daemon
required (`--source .` triggers a remote Cloud Build).

**What's different from a plain "pip install and run":**
- `Dockerfile` installs CPU-only torch first (PyTorch's own documented
  `--extra-index-url` pattern) — plain `pip install docling` on linux/amd64
  pulls ~2.5-3GB of unused CUDA wheels otherwise.
- Docling's layout/tableformer/rapidocr weights are pre-baked into the image
  at build time (`docling-tools models download`, RapidOCR onnxruntime
  checkpoints), so a cold-started container never reaches Hugging Face Hub
  on a reviewer's first upload.
- The 15-invoice demo seed runs from a **committed snapshot**
  (`SEED_SOURCE=snapshot`, the image's default), not a live LLM re-run on
  every cold start — see `config/seed_snapshot.py`'s module docstring and
  the mode banner at the top of every page. `/documents/submit` (real
  uploads) stays fully live regardless; the snapshot governs the demo seed
  only. This also closes the old "live-mode startup unsafe for a cold
  restart" risk outright rather than working around it.

**Deploy:**
```bash
gcloud auth login
gcloud config set project YOUR_PROJECT_ID
gcloud services enable run.googleapis.com cloudbuild.googleapis.com

# Mandatory first: bake the snapshot against the real local model, then
# commit it. No key of any kind is needed for this, and the deployed
# container itself needs no Secret Manager binding at all (see "CPU-only,
# no external model routing" below).
python -m config.seed_snapshot --write

gcloud run deploy invoice-exception-desk \
  --source . \
  --region=us-central1 \
  --allow-unauthenticated \
  --memory=16Gi --cpu=4 \
  --min-instances=0 --max-instances=2 --concurrency=8 \
  --timeout=600 --cpu-boost
```

No `--set-env-vars` / `--set-secrets`: the Dockerfile's own `ENV` defaults
(`LLM_PROVIDER=openvino`, `LOCAL_DEVICE=CPU`, `LOCAL_MODEL=/opt/models/
phi4-mini-ov`) are the deployed production config, and there is no external
provider left in the codebase for an env var to point at even if someone
tried. No `--no-cpu-throttling` (nothing runs outside request handling once seeding is
snapshot-based — it would only bill idle CPU against the scale-to-zero
choice). No `--min-instances=1` (the snapshot already makes a cold start
cheap enough that paying to stay warm isn't needed).

### CPU-only, no external model routing

A real `/documents/submit` upload is extracted entirely in-process by
`llm_client.OpenVINOClient` running `OpenVINO/Phi-4-mini-instruct-int4-gq-ov`
(baked into the image at build time, `Dockerfile`'s `huggingface_hub.
snapshot_download` step) — never routed to OpenRouter or any other external
model provider. `--memory` moved from 4Gi to **8Gi** when OpenVINO and
Docling first shared a process, then to **16Gi** (and `--cpu` from 2 to
**4**, Cloud Run's minimum for memory above 8Gi) after the 2026-12-26
onnxruntime OCR redeploy: revision `invoice-exception-desk-00005-j5f`
terminated the first `IN1.png` `/documents/submit` at **8232 MiB** against
the 8192 MiB cap. Measured locally on the same libraries (Intel Core
Ultra 5 225H, in-process), the OpenVINO pipeline alone peaks at **~4.64GB
RSS** after model load + first inference (model load: ~2.5GB; a further
~2.1GB during the first generate call, for KV-cache/activation buffers —
stable after that, confirmed by a second call showing no further growth).
That's before Docling's own torch/rapidocr pipeline is counted in the same
process, which is why 4Gi (the figure that worked for Docling alone)
wasn't going to hold.

<details>
<summary><b>Measured on the real redeploy (2026-12-23), not assumed from the local probe alone</b></summary>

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
  p50 of 4.98s for the same model — that revision's 2 vCPU was evidently
  weaker or more throttled for this workload than a dedicated Ultra 5 225H
  core; reported honestly rather than assumed to carry over from the local
  number, which is exactly why this step existed. The current deploy
  command is `--memory=16Gi --cpu=4`.
- 8Gi held with zero OOM on that 2026-12-23 revision: `gcloud logging read`
  over the test window shows **zero ERROR-severity entries** and no
  crash/restart. The later 2026-12-26 onnxruntime OCR redeploy OOMed at
  8Gi; the live limit is 16Gi.
- Confirmed no external model routing: the only log lines mentioning
  "openrouter" are Cloud Run's own historical audit-log snapshots of the
  *previous* revisions' now-removed config (`OPENROUTER_API_KEY` env/secret
  names) — there is no live request to `openrouter.ai` in the logs, and
  there's no key bound to the service for that path to use even if selected.

</details>

<details>
<summary><b>Measured, not predicted (2026-12-23, first real deploy)</b></summary>

- First build (fresh Artifact Registry repo + pre-baking Docling's weights):
  succeeded on the first attempt, no Dockerfile/dependency fixes needed. Combined
  Artifact Registry repo size across both builds: ~2.6GB.
- Cold start to first byte on `/queue` (fresh revision, nothing warm yet):
  **~1.1s** — this is the number the snapshot-seeding fix (Next Steps risk,
  TODOS.md) exists to produce; the old live-reseed path measured ~110s+.
- First real upload (`/documents/submit`) after a cold start: **~55s** —
  the one-time cost of lazily importing torch and loading Docling's
  layout/OCR models into memory (`docling_adapter._get_converter()`'s
  lazy-build, by design — see that module's docstring). Every upload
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
- One real deploy-time fix needed beyond what local testing caught on that
  first OpenRouter-era deploy: the Cloud Run service's default compute
  service account had no Secret Manager access until granted explicitly
  (`gcloud secrets add-iam-policy-binding ... --role=roles/secretmanager.secretAccessor`)
  — not obvious from local runs, where the key just came from `.env`.
  The current local-model deploy needs no Secret Manager binding.

</details>

Recording the demo video (Next Steps #10) still needs a human with a screen
recorder — not something done from here.

## Known gaps (honest, not hidden)

- `golden_cases.json`'s 15 seeded invoices still use simulated `raw_text`/
  `simulated_confidence`, not real Docling parsing — only a genuinely
  submitted document (`/documents`) goes through real Docling conversion.
  The seeded golden set is intentionally left alone so the documented
  "15 invoices" figure and existing test suite stay stable.
- The 2026-12-26 `extraction_v3` probe used hand-transcribed text from five
  real samples because Docling OCR could not run on this machine at the
  time. Those files now have a separate ingestion eval
  (`python -m evaluation.eval_ingestion`). On 2026-12-27, Phi-4-mini CPU
  with the toolkit JSON path and `extraction_v4` converted 5/5 and agreed
  with expected routing on 5/5; mean labeled extraction was 0.76 (up from
  0.41 on 2026-12-26). That eval has not been re-run on `extraction_v5`.
  PO1 still OCRs `001` as `00s` and PO2 still OCRs one amount as 5955.00;
  those two route unverified / inconsistent_extraction rather than ready.
  That is not a golden-set score.
- Real-upload confidence (`/documents/submit`) is Docling's real
  `ConfidenceReport.low_score`, but it is **document-level, never per-field**
  — Docling has no field-to-score mapping at all, so there is no way to show
  "the amount field was read at 0.6 confidence" for a real upload, only "this
  document was read at 0.6 confidence." The 15-invoice seed's
  `simulated_confidence` remains per-field and simulated for that reason —
  see "Document intake" above.
- Extraction accuracy and explanation-quality scorecard figures are real in
  local mode (Ollama or OpenVINO, any device); fixture mode shows
  "not computed"/"not yet computed," never a faked number — fixture mode
  deliberately never runs the judge against a canned placeholder explanation.
- A submitted PO/GRN/invoice that routes "ready" merges into live
  in-memory state for the rest of this server run, same no-persistence
  boundary as everything else — restarting the server resets it, same as the
  rest of the app's state.
- No demo video recorded yet (Next Steps #10) — still needs a human with a
  screen recorder, not something done from here.
- No CI workflow yet — `pytest`'s 362/0 is run and verified by hand before
  each push, not enforced automatically on every PR.
