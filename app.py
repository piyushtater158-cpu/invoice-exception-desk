"""FastAPI review page. Seeds storage from golden_cases.json on startup by
running the real pipeline (extraction -> match -> explainer), then serves the
Exception Queue, invoice detail (with Approve/Reject/Comment), Stakeholder
Scorecard, and Runbook screens.

Unlisted-URL-only, no auth (decided: D3, /plan-eng-review). Real server-side
navigation (plain <a> links between /queue and /invoice/{id}) rather than the
wireframe's JS row-swapping — this is simpler and more accessible by
construction (a real link needs no tabindex/role shim to be keyboard-operable).
"""
from __future__ import annotations

import mimetypes
import os
import tempfile
from pathlib import Path

# StaticFiles resolves content-type via the OS's registered MIME types
# (mimetypes.guess_type) -- .woff2 isn't registered on every platform
# (verified missing on this dev machine's Windows mimetypes DB, serving the
# self-hosted fonts below as application/octet-stream instead). Registered
# explicitly so it's correct everywhere, not dependent on the deploy
# platform's own mimetypes database.
mimetypes.add_type("font/woff2", ".woff2")

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from config import seed_snapshot
from config.env_loader import load_project_env
from core.match import PRICE_TOLERANCE_PCT, TAX_TOLERANCE_PP
from core.pipeline import seed_all, build_fixture_responses
from core.storage import Storage
from evaluation.golden_set import load_golden_cases, load_purchase_orders, load_goods_receipts, load_seed_audit_log
from ingestion.docling_adapter import DocumentConversionError, convert_document
from ingestion.document_types import DOCUMENT_TYPES, ingest_and_merge
from ingestion.ingestion_demo import build_demo_fixture_responses, run_demo_ingestion
from llm.llm_client import OpenRouterClient, FixtureLLMClient, OllamaClient, OpenVINOClient, OLLAMA_BASE_URL
from paths import PROJECT_ROOT, TEMPLATES_DIR, STATIC_DIR, RUNTIME_STATE_DIR

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
load_project_env(PROJECT_ROOT)

ALLOWED_ACTIONS = {
    "flagged": {"approve", "reject", "comment"},
    "manual_entry": {"reject", "comment"},
    "pending_clarification": {"approve", "reject"},
}

EVAL_MODEL_DEFAULT = "openai/gpt-4o-mini"
# Smallest Ollama model that passed the golden-set bars. The overall smallest
# passer is the OpenVINO NPU model in OPENVINO_MODEL_DEFAULT.
LOCAL_MODEL_DEFAULT = "qwen2.5:1.5b"
OPENVINO_MODEL_DEFAULT = "models/openvino/Qwen2.5-Coder-1.5B-Instruct-int4-cw-ov"
OPENVINO_DEVICE_DEFAULT = "NPU"


def _build_fixture_llm() -> FixtureLLMClient:
    """One FixtureLLMClient shared by invoice seeding and the /documents demo
    ingestion -- its responses dict merges both, since the real app only
    builds one LLM client per run."""
    responses = build_fixture_responses(load_golden_cases())
    responses.update(build_demo_fixture_responses())
    return FixtureLLMClient(responses=responses)


def _is_local_phi4(model_name: str | None) -> bool:
    """True when a local provider (Ollama or OpenVINO) is actually running a
    Phi-4 variant -- the exact family baked into the Cloud Run image
    (Dockerfile's LOCAL_MODEL=/opt/models/phi4-mini-ov, name "phi4-mini-ov")
    and committed into seed_snapshot.json. Matches that bare container dir
    name, the full HuggingFace export name used in local dev
    ("Phi-4-mini-instruct-int4-gq-ov"), and Ollama's "phi4-mini" tag --
    never a different-family local model, which keeps showing "Local mode"."""
    if not model_name:
        return False
    normalized = model_name.lower().replace("-", "").replace(" ", "")
    return "phi4" in normalized


def _build_llm_and_mode():
    """Decide which LLM client to run with. LLM_PROVIDER is explicit when set.
    DEMO_FIXTURE_MODE remains an explicit opt-in. A missing provider never
    silently falls back to fixtures."""
    provider = (os.environ.get("LLM_PROVIDER") or "").strip().lower()

    if provider == "ollama":
        model = os.environ.get("LOCAL_MODEL") or os.environ.get("EVAL_MODEL") or LOCAL_MODEL_DEFAULT
        base_url = os.environ.get("OLLAMA_BASE_URL", OLLAMA_BASE_URL)
        return OllamaClient(model=model, base_url=base_url), "local", model

    if provider == "openvino":
        model = os.environ.get("LOCAL_MODEL") or OPENVINO_MODEL_DEFAULT
        model_path = Path(model)
        if not model_path.is_absolute():
            model_path = PROJECT_ROOT / model_path
        device = os.environ.get("LOCAL_DEVICE") or OPENVINO_DEVICE_DEFAULT
        return OpenVINOClient(model=str(model_path), device=device), "local", f"{model_path.name} on {device}"

    if provider == "openrouter":
        if not os.environ.get("OPENROUTER_API_KEY"):
            raise RuntimeError(
                "LLM_PROVIDER=openrouter requires OPENROUTER_API_KEY. "
                "Set the key, or choose LLM_PROVIDER=ollama / LLM_PROVIDER=openvino / LLM_PROVIDER=fixture."
            )
        model = os.environ.get("EVAL_MODEL", EVAL_MODEL_DEFAULT)
        return OpenRouterClient(model=model), "live", model

    if provider == "fixture" or (
        os.environ.get("DEMO_FIXTURE_MODE") == "1" and provider in ("", "fixture")
    ):
        return _build_fixture_llm(), "fixture", None

    if provider:
        raise RuntimeError(
            f"Unknown LLM_PROVIDER={provider!r}. Use ollama, openvino, openrouter, or fixture."
        )

    if os.environ.get("OPENROUTER_API_KEY"):
        model = os.environ.get("EVAL_MODEL", EVAL_MODEL_DEFAULT)
        return OpenRouterClient(model=model), "live", model
    if os.environ.get("DEMO_FIXTURE_MODE") == "1":
        return _build_fixture_llm(), "fixture", None
    raise RuntimeError(
        "Neither LLM_PROVIDER, OPENROUTER_API_KEY, nor DEMO_FIXTURE_MODE is set. "
        "Set LLM_PROVIDER=ollama or LLM_PROVIDER=openvino to run a local model, OPENROUTER_API_KEY for OpenRouter, "
        "or DEMO_FIXTURE_MODE=1 / LLM_PROVIDER=fixture to run offline against golden-set "
        "ground truth (clearly labeled, never a silent fallback)."
    )


def _build_app() -> FastAPI:
    fastapi_app = FastAPI(title="Invoice Exception Desk")
    fastapi_app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    llm, mode, model_name = _build_llm_and_mode()

    data_dir = RUNTIME_STATE_DIR
    data_dir.mkdir(exist_ok=True)
    storage = Storage(invoices_path=data_dir / "invoices.json", audit_log_path=data_dir / "audit_log.json")

    pos = {po.po_number: po for po in load_purchase_orders()}
    grns = {grn.po_number: grn for grn in load_goods_receipts()}

    # SEED_SOURCE=snapshot (the Dockerfile's default) loads a dated, real
    # run baked ahead of time instead of calling the LLM at every boot --
    # see seed_snapshot.py's module docstring for why. "live" (the local-dev
    # default, unchanged) re-runs the full pipeline every startup, same as
    # always. /documents/submit's LLM calls are untouched either way --
    # SEED_SOURCE governs only how the 15-invoice demo seed is produced.
    seed_source = os.environ.get("SEED_SOURCE", "live").strip().lower()
    snapshot_meta = None
    snapshot_stale_reason = None
    if seed_source == "snapshot":
        invoices, audit_log, ingestion_demo, snapshot_meta = seed_snapshot.load_snapshot()
        storage.seed(invoices=invoices, audit_log=audit_log)
        snapshot_stale_reason = seed_snapshot.is_stale(snapshot_meta)
    elif seed_source == "live":
        seed_log = [e.model_dump() for e in load_seed_audit_log()]
        storage.seed(invoices=[], audit_log=seed_log)
        seed_all(load_golden_cases(), llm=llm, pos=pos, grns=grns, storage=storage)
        ingestion_demo = run_demo_ingestion(llm)
    else:
        raise RuntimeError(f"Unknown SEED_SOURCE={seed_source!r}. Use 'live' or 'snapshot'.")

    fastapi_app.state.storage = storage
    fastapi_app.state.mode = mode
    fastapi_app.state.model_name = model_name
    fastapi_app.state.pos = pos
    fastapi_app.state.grns = grns
    fastapi_app.state.llm = llm
    fastapi_app.state.ingestion_demo = ingestion_demo
    fastapi_app.state.seed_source = seed_source
    fastapi_app.state.snapshot_meta = snapshot_meta
    fastapi_app.state.snapshot_stale_reason = snapshot_stale_reason
    return fastapi_app


def _build_comparison(invoice: dict, pos: dict, grns: dict) -> dict:
    """Looks up the PO/GRN an invoice's extracted po_reference points to, so the
    detail page can show a real three-way comparison (invoice vs PO vs goods
    receipt) for every invoice, not just flagged ones — a reviewer can't verify
    a 'clean' result just by being told it's clean. Per-field mismatch flags
    reuse match.py's own tolerance constants (never a re-derived duplicate —
    D2) so the comparison table's red highlighting always agrees with the
    match result that actually ran."""
    fields = invoice.get("fields")
    if not fields:
        return {"fields_missing": True, "po": None, "grn": None, "po_missing": False, "grn_missing": False}

    po_reference = fields.get("po_reference")
    po = pos.get(po_reference)
    grn = grns.get(po_reference) if po is not None else None

    price_mismatch = qty_mismatch = tax_mismatch = False
    if po is not None:
        price_mismatch = abs(fields["unit_price"] - po.unit_price) / po.unit_price > PRICE_TOLERANCE_PCT
        tax_mismatch = abs(fields["tax_rate"] - po.tax_rate) > TAX_TOLERANCE_PP
        received = grn.quantity_received if grn is not None else 0
        qty_mismatch = fields["quantity"] != received

    return {
        "fields_missing": False,
        "po_reference": po_reference,
        "po": po,
        "grn": grn,
        "po_missing": po is None,
        "grn_missing": po is not None and grn is None,
        "price_mismatch": price_mismatch,
        "qty_mismatch": qty_mismatch,
        "tax_mismatch": tax_mismatch,
    }


app = _build_app()


def _base_context() -> dict:
    """mode/model_name/seed_source/snapshot_meta/snapshot_stale_reason are
    needed by every template (base.html's mode banner is rendered on every
    page, outside any {% block %}), so every route's context dict needs
    them -- one shared helper instead of hand-copying the same 5 keys at
    every call site, the same "hand-synced list" anti-pattern D2 already
    fixed once for the required-field lists."""
    return {
        "mode": app.state.mode,
        "model_name": app.state.model_name,
        "is_local_phi4": app.state.mode == "local" and _is_local_phi4(app.state.model_name),
        "seed_source": app.state.seed_source,
        "snapshot_meta": app.state.snapshot_meta,
        "snapshot_stale_reason": app.state.snapshot_stale_reason,
    }


@app.get("/")
def root():
    return RedirectResponse(url="/queue")


@app.get("/queue", response_class=HTMLResponse)
def queue(request: Request):
    invoices = app.state.storage.list_invoices()
    return templates.TemplateResponse(
        request,
        "queue.html",
        {"invoices": invoices, **_base_context()},
    )


@app.get("/invoice/{invoice_id}", response_class=HTMLResponse)
def invoice_detail(request: Request, invoice_id: str):
    invoice = app.state.storage.get_invoice(invoice_id)
    if invoice is None:
        raise HTTPException(status_code=404, detail="No such invoice")
    allowed = ALLOWED_ACTIONS.get(invoice["status"], set())
    comparison = _build_comparison(invoice, app.state.pos, app.state.grns)
    return templates.TemplateResponse(
        request,
        "detail.html",
        {
            "invoice": invoice,
            "allowed_actions": allowed,
            "comparison": comparison,
            **_base_context(),
        },
    )


def _apply_action(invoice_id: str, action: str, new_status: str, comment_text: str | None = None) -> RedirectResponse:
    storage: Storage = app.state.storage
    invoice = storage.get_invoice(invoice_id)
    if invoice is None:
        raise HTTPException(status_code=404, detail="No such invoice")
    allowed = ALLOWED_ACTIONS.get(invoice["status"], set())
    if action not in allowed:
        raise HTTPException(status_code=409, detail=f"Cannot {action} an invoice with status {invoice['status']!r}")

    changes = {"status": new_status}
    if comment_text is not None:
        changes["comment"] = comment_text
    storage.update_invoice(invoice_id, changes)
    return RedirectResponse(url=f"/invoice/{invoice_id}", status_code=303)


@app.post("/invoice/{invoice_id}/approve")
def approve_invoice(invoice_id: str):
    return _apply_action(invoice_id, "approve", "approved")


@app.post("/invoice/{invoice_id}/reject")
def reject_invoice(invoice_id: str):
    return _apply_action(invoice_id, "reject", "rejected")


@app.post("/invoice/{invoice_id}/comment")
def comment_invoice(invoice_id: str, text: str = Form(...)):
    return _apply_action(invoice_id, "comment", "pending_clarification", comment_text=text)


@app.get("/scorecard", response_class=HTMLResponse)
def scorecard(request: Request):
    invoices = app.state.storage.list_invoices()
    total = len(invoices)
    clean = sum(1 for i in invoices if i["status"] in ("clean", "approved"))
    straight_through_rate = round(100 * clean / total) if total else 0

    extraction_accuracy = None
    if app.state.mode in ("live", "local"):
        from evaluation.eval_prompts import score_extraction_accuracy

        cases = {c.id: c for c in load_golden_cases()}
        scores = []
        for inv in invoices:
            case = cases.get(inv["id"])
            if case is not None and inv.get("fields"):
                scores.append(score_extraction_accuracy(inv["fields"], case.expected.model_dump()).overall_score)
        if scores:
            extraction_accuracy = round(100 * sum(scores) / len(scores))

    # Real per-invoice scores pipeline.py's judge step already computed (only
    # for non-fixture runs — fixture mode never populates this field, so this
    # naturally stays None there without any extra mode check here).
    quality_scores = [inv["explanation_quality_score"] for inv in invoices if inv.get("explanation_quality_score") is not None]
    explanation_quality = round(100 * sum(quality_scores) / len(quality_scores)) if quality_scores else None

    return templates.TemplateResponse(
        request,
        "scorecard.html",
        {
            "straight_through_rate": straight_through_rate,
            "extraction_accuracy": extraction_accuracy,
            "explanation_quality": explanation_quality,
            **_base_context(),
        },
    )


@app.get("/runbook", response_class=HTMLResponse)
def runbook(request: Request):
    return templates.TemplateResponse(request, "runbook.html", _base_context())


@app.get("/documents", response_class=HTMLResponse)
def documents(request: Request):
    return templates.TemplateResponse(
        request,
        "documents.html",
        {
            "records": app.state.ingestion_demo,
            "doc_types": list(DOCUMENT_TYPES.keys()),
            **_base_context(),
        },
    )


@app.post("/documents/submit", response_class=HTMLResponse)
async def submit_document(request: Request, doc_type: str = Form(...), file: UploadFile = File(...)):
    if doc_type not in DOCUMENT_TYPES:
        raise HTTPException(status_code=400, detail=f"Unknown document type: {doc_type!r}")

    suffix = Path(file.filename or "upload").suffix or ".bin"
    tmp_path = None
    submit_error = None
    submit_result = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        try:
            converted = convert_document(tmp_path)
        except DocumentConversionError as e:
            submit_error = f"Could not read {file.filename!r}: {e}"
        else:
            # Real Docling confidence (ConfidenceReport.low_score) -- a
            # document-level quality signal, never per-field (Docling has no
            # field-to-score mapping; see docling_adapter's module docstring).
            # One honest key, not a fan-out across required_fields pretending
            # to be per-field. confidence is None when Docling measured
            # nothing for this format (e.g. DOCX/TXT go through
            # SimplePipeline, which never populates ConfidenceReport) --
            # that case must route to "unverified", never default to "ready"
            # just because `average < threshold` is vacuously false on a
            # placeholder number.
            unavailable = converted.confidence is None
            confidence = {"document": converted.confidence if not unavailable else 0.0}
            submit_result = ingest_and_merge(
                doc_type,
                converted.text,
                llm=app.state.llm,
                confidence=confidence,
                app_state=app.state,
                confidence_unavailable=unavailable,
            )
            submit_result["submitted_filename"] = file.filename
            submit_result["docling_mean_confidence"] = converted.mean_confidence
            submit_result["docling_grade"] = converted.grade
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)

    return templates.TemplateResponse(
        request,
        "documents.html",
        {
            "records": app.state.ingestion_demo,
            "doc_types": list(DOCUMENT_TYPES.keys()),
            "submit_error": submit_error,
            "submit_result": submit_result,
            **_base_context(),
        },
    )
