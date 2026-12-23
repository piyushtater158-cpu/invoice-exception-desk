# TODOS

## Deployment

### Render free-tier cold-start mitigation

**What:** Add a lightweight uptime ping (e.g. a free cron service hitting the live URL every 10-14 minutes) to keep the Render free-tier instance warm, avoiding the ~30-50s cold-start delay on a reviewer's first click.

**Why:** A slow first load could read as "broken" to an impatient hiring-panel reviewer — this is first-impression risk on the one audience that matters for this project.

**Context:** Flagged three times across the design and engineering reviews (office-hours R1-8/R2-2/R3-2, carried into /plan-eng-review) without being decided. The core build (Next Steps #1-9 in the design doc) does not depend on this — it only matters once the app is actually deployed and the real cold-start delay can be felt. Start by picking a free uptime-ping service and pointing it at the deployed Render URL.

**Effort:** S
**Priority:** P3
**Depends on:** Render deployment (Next Steps #9) must exist first — there's no URL to ping before then.

### Live-mode startup time makes it unsafe for the free tier

**What:** `app.py`'s startup now runs real extraction + explainer + LLM-judge
calls against all 15 golden-set invoices sequentially when `OPENROUTER_API_KEY`
is set — measured at ~110s+. Combined with Render free-tier idle-instance
recycling, a cold restart risks the platform's health check killing the
process before it ever binds a port.

**Resolution (this session):** `render.yaml` deploys in `DEMO_FIXTURE_MODE=1`
by default — the user picked this explicitly after being shown the tradeoff
(fast/safe/honestly-labeled vs. a real-model demo with real cold-start risk
and real API cost per restart). Live mode remains available by flipping the
env var, at the user's own risk.

**If live mode is ever wanted on Render:** the real fix is making `seed_all`
concurrent (the 15 cases are independent until the duplicate-check/audit-log
step, which is the one part STATE_MACHINES.md #4 requires to stay sequential)
or moving seeding to a background task after the server starts accepting
requests, rather than blocking startup. Not done — out of scope unless the
user asks for live-mode deployment.

### Docling's install weight may break the Render build/runtime

**What:** `docling` (real document-intake conversion, added 2026-12-23) pulls
in `torch`, `transformers`, `accelerate`, and downloads OCR/layout model
weights from Hugging Face Hub on first real use — a multi-GB install plus a
real network fetch at runtime. Render's free tier has build-time and memory
limits this has not been tested against.

**Why:** Confirmed working locally (real PDF + real text-file conversion,
verified by hand), but "works on a dev machine with a cached model" and
"works in a fresh Render free-tier container" are different claims — this is
exactly the kind of untested assumption this project's evidence discipline
exists to catch.

**Options, not yet decided:** (1) accept the risk and try the Render build
as-is; (2) gate the `/documents/submit` route off entirely in the Render
deployment (env-var flag) while keeping it live locally; (3) pre-warm the
model cache into the deploy image. Needs an actual Render build attempt to
know which is necessary — can't be resolved from here.

**Effort:** S to test, M-L to fix depending on what breaks
**Priority:** P2 (blocks confidently claiming "it deploys" for the new feature)
**Depends on:** Render deployment (Next Steps #10) existing first — same dependency as the existing cold-start item above.

## Completed
