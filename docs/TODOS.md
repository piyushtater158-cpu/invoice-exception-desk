# TODOS

## Open

### Torch-free Docling image (investigation, not started)

**What:** `docling` 2.159.1 is a thin wrapper over `docling-slim[standard]`,
which is what pulls in `torch`/`torchvision`. A torch-free image is
theoretically reachable via `docling-slim`'s finer-grained extras
(`convert-core,format-pdf,format-office,feat-ocr-rapidocr-onnx,models-onnxruntime,cli`)
with `LayoutOptions.engine_options.engine_type = ONNXRUNTIME` and
`do_table_structure=False` (TableFormer itself runs through
`docling-ibm-models`, which is torch — there is no documented ONNX path for
it in this version).

**Why not done now:** trades ~400MB of image size for an unverified ONNX
layout path and losing table structure on documents that are literally
tables (invoices/POs/GRNs) — not a clear win for this project's scale.
CPU-only torch (the Dockerfile's current approach) already avoids the real
cost (~2.5-3GB of unused CUDA wheels).

**Effort:** M to verify feasibility, uncertain to implement
**Priority:** P3

## Completed

### CPU-only, no external model routing — resolved, confirmed by the real redeploy

Was: every real `/documents/submit` upload called OpenRouter over the
network for extraction — the one remaining external-model dependency in
the deployed app.

**Resolution:** `llm_client.OpenVINOClient` (already built, already tested
for NPU/GPU) now also runs on CPU, serving `OpenVINO/Phi-4-mini-instruct-
int4-gq-ov` baked into the Cloud Run image at build time (`Dockerfile`'s
`huggingface_hub.snapshot_download` step, same idiom as Docling's
pre-baked weights). `LLM_PROVIDER=openvino`/`LOCAL_DEVICE=CPU` are the
image's own `ENV` defaults — no resolver code changed (`app.py:80-86`).
`--memory` moved 4Gi → 8Gi after a local measurement found the OpenVINO
pipeline alone peaks at ~4.64GB RSS, which wasn't going to fit alongside
Docling's own footprint.

**Confirmed by the real redeploy, 2026-12-23**: revision
`invoice-exception-desk-00004-vws` carries zero env vars (Dockerfile
defaults genuinely in control); three real submissions all extracted every
field correctly; zero ERROR-severity logs; the only "openrouter" strings
in logs are historical audit metadata from the now-removed previous
config, not live traffic. Real numbers, not predictions: first upload
after a cold start ~144s (two models' worth of one-time load now, not
one), warm ~22-24s per upload — notably slower than this machine's local
p50 of 4.98s for the same model, which is itself worth knowing: Cloud
Run's 2 vCPU is evidently weaker/more throttled for this workload than a
dedicated laptop core. See README's "CPU-only, no external model routing"
section for the full numbers.

### Render free-tier cold-start mitigation — no longer applicable

Was: add an uptime ping to keep a Render free-tier instance warm. Moot —
the deploy target moved to Google Cloud Run (Render's free tier can't run
Docling+torch at all), and the 15-invoice demo seed now boots from a
committed snapshot (`SEED_SOURCE=snapshot`, see `seed_snapshot.py`) rather
than a live LLM re-run, so a cold start is seconds, not the ~30-50s this
item existed to paper over. Nothing left to warm-ping.

### Live-mode startup time makes it unsafe for a cold restart — resolved

Was: `app.py`'s startup ran real extraction + explainer + judge LLM calls
against all 15 golden-set invoices sequentially (~110s+), unsafe against
Cloud Run's scale-to-zero (every cold start would re-run it and re-spend
real API credits) the same way it was unsafe against Render's free-tier
idle-instance recycling.

**Resolution:** `seed_snapshot.py` bakes a dated, real (non-fixture) run of
the pipeline once; `SEED_SOURCE=snapshot` (the Dockerfile's default) loads
it at boot instead of calling the LLM. `is_stale()` warns in the UI banner
if `golden_cases.json` or a tracked prompt file changes after the snapshot
was written, so this can't silently rot into serving stale numbers forever.
`/documents/submit` (real uploads) is untouched — always live, regardless
of `SEED_SOURCE`. Making `seed_all` itself concurrent (the alternative fix
considered previously) is no longer needed: the snapshot makes it moot for
the deployed instance, and local dev's `SEED_SOURCE=live` default (real,
recomputed every startup) is unaffected either way.

### Docling's install weight may break the build/runtime — resolved, confirmed by the real deploy

Was: `docling` pulls in `torch`/`transformers`/`accelerate` (confirmed: a
real multi-GB install) plus a real first-use model download from Hugging
Face Hub — untested against any real container build.

**Resolution:** `Dockerfile` installs CPU-only torch first (PyTorch's own
`--extra-index-url` pattern — avoids ~2.5-3GB of unused CUDA wheels that a
plain `pip install docling` pulls on linux/amd64) and pre-bakes Docling's
layout/tableformer/rapidocr weights at build time (`docling-tools models
download`, `DOCLING_ARTIFACTS_PATH` set so a wrong bake fails loudly at
first use rather than silently fetching from HF Hub). Chose option (1)
from the original 3 — accept the risk and build it properly — over gating
the feature off (2) or pre-warming the cache a different way (3), since the
real upload path working in production was the explicit goal, not a
fallback to avoid.

**Confirmed by the real deploy, 2026-12-23**: the build succeeded on the
first attempt — no Dockerfile or dependency fixes needed. Combined Artifact
Registry repo size: ~2.6GB. Cold start to first byte: ~1.1s. A real uploaded
PDF (`sample_purchase_order.pdf`) came back Ready at confidence 0.69; a
plain `.txt` came back Unverified/confidence_unavailable; a sparse scan
came back Unverified/low_confidence. Zero ERROR-severity logs. See
README's Deployment section for the full measured results. One thing
local testing didn't catch: the Cloud Run service's default compute
service account needed Secret Manager access granted explicitly before
the revision would start.
