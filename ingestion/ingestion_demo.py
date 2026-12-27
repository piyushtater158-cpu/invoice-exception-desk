"""Live demonstration of document_ingestion.py's shared pipeline (Approach C2
in the design doc) against sample purchase-order and goods-receipt documents.
Run once at startup, displayed on the /documents page.

Deliberately separate from the 15-invoice golden set/queue: wiring these into
the live invoice seed would mean either inflating the documented "15 invoices"
figure (README/STAKEHOLDER_SUMMARY/runbook/scorecard denominator) or adding
more LLM calls to every startup. See README's Known Gaps for the full
rationale. This module owns the demo fixtures the same way pipeline.py owns
the invoice pipeline's fixtures.
"""
from __future__ import annotations

import json

from pydantic import BaseModel

from core.match import GoodsReceipt, PurchaseOrder
from ingestion.document_ingestion import ingest_with_routing
from llm.llm_client import LLMClient
from llm.prompt_loader import load_prompt
from paths import DEMO_CASES_PATH

PO_SYSTEM_PROMPT = load_prompt("po_ingestion_v2")
GRN_SYSTEM_PROMPT = load_prompt("grn_ingestion_v2")

PO_REQUIRED_FIELDS = frozenset(PurchaseOrder.model_fields.keys()) - {"confidence"}
GRN_REQUIRED_FIELDS = frozenset(GoodsReceipt.model_fields.keys()) - {"confidence"}

# The one (schema, prompt, required_fields) mapping for the two demo doc
# types, looked up here and reused by ingestion/document_types.py's
# DOCUMENT_TYPES registry for its "po"/"grn" entries -- a 4th real doc type
# only ever means a new entry in document_types.py's own registry (which
# already owns "invoice", not a demo type), never a second edit here too.
PO_GRN_SCHEMAS: dict[str, tuple[type[BaseModel], str, frozenset[str]]] = {
    "po": (PurchaseOrder, PO_SYSTEM_PROMPT, PO_REQUIRED_FIELDS),
    "grn": (GoodsReceipt, GRN_SYSTEM_PROMPT, GRN_REQUIRED_FIELDS),
}


class DemoCase(BaseModel):
    id: str
    doc_type: str  # "po" | "grn"
    raw_text: str
    expected: dict
    simulated_confidence: dict[str, float]


def load_demo_cases() -> list[DemoCase]:
    data = json.loads(DEMO_CASES_PATH.read_text(encoding="utf-8"))
    return [DemoCase.model_validate(c) for c in data["cases"]]


def _schema_and_prompt(doc_type: str) -> tuple[type[BaseModel], str, frozenset[str]]:
    try:
        return PO_GRN_SCHEMAS[doc_type]
    except KeyError:
        raise ValueError(f"Unknown doc_type: {doc_type!r}") from None  # pragma: no cover - fixture data is fixed


def run_demo_ingestion(llm: LLMClient) -> list[dict]:
    """Ingests every sample document through the real shared pipeline and
    returns display-ready records for templates/documents.html."""
    records = []
    for case in load_demo_cases():
        schema, system_prompt, required_fields = _schema_and_prompt(case.doc_type)
        result = ingest_with_routing(
            case.raw_text,
            llm,
            schema,
            system_prompt,
            case.simulated_confidence,
            required_fields=required_fields,
        )
        records.append(
            {
                "id": case.id,
                "doc_type": case.doc_type,
                "status": result.status,
                "reason": result.reason,
                "confidence": result.confidence,
                "fields": result.fields.model_dump(exclude={"confidence"}) if result.fields else None,
            }
        )
    return records


def build_demo_fixture_responses() -> dict[str, str]:
    """Exact-match fixture responses for the demo documents' raw_text, the
    same pattern pipeline.py's build_fixture_responses uses for invoices."""
    return {case.raw_text: json.dumps(case.expected) for case in load_demo_cases()}
