"""Real-document ingestion eval: Docling convert -> extract/route.

Separate from eval_local.py's golden-set bars. These five template invoices
and POs are scored on conversion, labeled field extraction, and ingestion
routing. They are not three-way-matched against data/purchase_orders.csv,
and they are not part of the 15-invoice demo seed or the scorecard.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from core.extraction import invoice_is_complete
from evaluation.eval_prompts import (
    _currency_tolerance,
    _date_normalized_exact,
    _percentage_point_tolerance,
    _quantity_unit_tolerance,
    _text_exact_case_insensitive,
)
from ingestion.docling_adapter import DocumentConversionError, convert_document
from ingestion.document_types import extract_and_route
from llm.llm_client import OpenVINOClient
from paths import EVAL_RESULTS_DIR, REAL_SAMPLE_CASES_PATH, REAL_SAMPLES_DIR

OPENVINO_MODEL_DEFAULT = "models/openvino/Phi-4-mini-instruct-int4-gq-ov"
OPENVINO_DEVICE_DEFAULT = "CPU"


class RealSampleCase(BaseModel):
    id: str
    filename: str
    doc_type: str
    ocr_must_contain: list[str] = Field(default_factory=list)
    expected: dict[str, Any]
    expected_ingest_status: str
    expected_ingest_reason: str | None = None
    notes: str = ""


def load_real_sample_cases(path: Path | None = None) -> list[RealSampleCase]:
    data = json.loads((path or REAL_SAMPLE_CASES_PATH).read_text(encoding="utf-8"))
    return [RealSampleCase.model_validate(case) for case in data["cases"]]


def sample_path(case: RealSampleCase) -> Path:
    return REAL_SAMPLES_DIR / case.filename


def _values_match(field: str, extracted: Any, expected: Any) -> bool:
    if expected is None or extracted is None:
        return extracted == expected
    if field in {"vendor", "invoice_number", "po_reference", "po_number"}:
        return _text_exact_case_insensitive(extracted, expected)
    if field == "invoice_date":
        return _date_normalized_exact(extracted, expected)
    if field in {"unit_price"}:
        try:
            return _currency_tolerance(extracted, expected)
        except (TypeError, ValueError):
            return False
    if field in {"quantity"}:
        try:
            return _quantity_unit_tolerance(extracted, expected)
        except (TypeError, ValueError):
            return False
    if field == "tax_rate":
        try:
            return _percentage_point_tolerance(extracted, expected)
        except (TypeError, ValueError):
            return False
    return extracted == expected


def score_labeled_fields(extracted: dict | None, expected: dict[str, Any]) -> dict:
    if extracted is None:
        return {
            "field_correct": {name: False for name in expected},
            "overall_score": 0.0,
        }
    field_correct = {
        name: _values_match(name, extracted.get(name), value) for name, value in expected.items()
    }
    overall = (sum(field_correct.values()) / len(field_correct)) if field_correct else 0.0
    return {"field_correct": field_correct, "overall_score": overall}


def _ocr_hits(text: str, needles: list[str]) -> dict[str, bool]:
    haystack = text.lower()
    return {needle: needle.lower() in haystack for needle in needles}


def evaluate_sample(case: RealSampleCase, llm, convert=convert_document) -> dict:
    row: dict[str, Any] = {
        "id": case.id,
        "filename": case.filename,
        "doc_type": case.doc_type,
        "converted": False,
        "ocr_hits": {},
        "ocr_ok": False,
        "parsed": False,
        "ingest_status": None,
        "ingest_reason": None,
        "routing_agreed": False,
        "extraction_score": 0.0,
        "field_correct": {},
        "notes": case.notes,
    }
    path = sample_path(case)
    try:
        converted = convert(path)
    except DocumentConversionError as e:
        row["conversion_error"] = str(e)
        return row

    toolkit = getattr(converted, "toolkit", None) or {}
    plain = ((toolkit.get("text") or {}).get("plain") if toolkit else None) or converted.text
    row["converted"] = True
    row["docling_confidence"] = converted.confidence
    row["docling_grade"] = converted.grade
    row["ocr_hits"] = _ocr_hits(plain, case.ocr_must_contain)
    row["ocr_ok"] = all(row["ocr_hits"].values()) if case.ocr_must_contain else bool(plain.strip())
    row["recovered_chars"] = len(plain.strip())
    row["table_count"] = len(toolkit.get("tables") or [])
    row["line_item_count"] = len(toolkit.get("line_items") or [])
    row["totals"] = toolkit.get("totals")

    unavailable = converted.confidence is None
    confidence = {"document": converted.confidence if not unavailable else 0.0}
    routed = extract_and_route(
        case.doc_type,
        converted.text,
        llm,
        confidence,
        confidence_unavailable=unavailable,
        toolkit=toolkit or None,
    )
    status = routed["status"]
    reason = routed["reason"]
    fields = routed["fields"]

    extracted = fields.model_dump(exclude={"confidence"}) if fields is not None else None
    scored = score_labeled_fields(extracted, case.expected)
    row["parsed"] = extracted is not None
    row["fields"] = extracted
    row["ingest_status"] = status
    row["ingest_reason"] = reason
    row["routing_agreed"] = status == case.expected_ingest_status and reason == case.expected_ingest_reason
    row["extraction_score"] = scored["overall_score"]
    row["field_correct"] = scored["field_correct"]
    row["consistency_issues"] = routed.get("consistency_issues") or []
    if case.doc_type == "invoice" and fields is not None:
        row["invoice_complete"] = invoice_is_complete(fields)
    return row


def evaluate_cases(cases: list[RealSampleCase], llm, convert=convert_document) -> dict:
    rows = [evaluate_sample(case, llm=llm, convert=convert) for case in cases]
    n = len(rows)
    converted = sum(1 for row in rows if row["converted"])
    ocr_ok = sum(1 for row in rows if row["ocr_ok"])
    parsed = sum(1 for row in rows if row["parsed"])
    routing_hits = sum(1 for row in rows if row["routing_agreed"])
    scores = [row["extraction_score"] for row in rows if row["parsed"]]
    return {
        "n_cases": n,
        "converted": converted,
        "ocr_ok": ocr_ok,
        "parsed": parsed,
        "routing_hits": routing_hits,
        "mean_extraction": (sum(scores) / len(scores)) if scores else 0.0,
        "cases": rows,
    }


def render_markdown(report: dict) -> str:
    lines = [
        "# Real-document ingestion eval",
        "",
        f"Generated: {report['generated_at']}",
        f"Model: `{report['model']}`",
        "",
        "These scores are conversion + labeled extraction + ingestion routing.",
        "They are not golden-set 14/14 and not a three-way-match claim.",
        "",
        f"- Converted: {report['summary']['converted']}/{report['summary']['n_cases']}",
        f"- OCR anchors found: {report['summary']['ocr_ok']}/{report['summary']['n_cases']}",
        f"- Parsed: {report['summary']['parsed']}/{report['summary']['n_cases']}",
        f"- Routing agreed: {report['summary']['routing_hits']}/{report['summary']['n_cases']}",
        f"- Mean labeled extraction (parsed cases): {report['summary']['mean_extraction']:.2f}",
        "",
        "| Case | Converted | OCR | Extract | Routing | Status |",
        "|---|---|---|---:|---|---|",
    ]
    for row in report["summary"]["cases"]:
        status = row.get("ingest_status") or row.get("conversion_error") or "—"
        reason = row.get("ingest_reason")
        status_label = f"{status}/{reason}" if reason else str(status)
        lines.append(
            f"| `{row['id']}` | {'yes' if row['converted'] else 'no'} | "
            f"{'yes' if row['ocr_ok'] else 'no'} | {row['extraction_score']:.2f} | "
            f"{'yes' if row['routing_agreed'] else 'no'} | {status_label} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_eval(llm=None, convert=convert_document) -> dict:
    cases = load_real_sample_cases()
    if llm is None:
        llm = OpenVINOClient(model=OPENVINO_MODEL_DEFAULT, device=OPENVINO_DEVICE_DEFAULT)
        model_name = f"{Path(OPENVINO_MODEL_DEFAULT).name} on {OPENVINO_DEVICE_DEFAULT}"
    else:
        model_name = getattr(llm, "model", type(llm).__name__)
    summary = evaluate_cases(cases, llm=llm, convert=convert)
    return {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": model_name,
        "summary": summary,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score Docling+extraction on the five real sample documents.")
    parser.add_argument("--out-dir", default=str(EVAL_RESULTS_DIR))
    args = parser.parse_args(argv)
    try:
        report = run_eval()
    except Exception as e:
        print(f"eval_ingestion failed: {e}", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    json_path = out_dir / f"ingestion-{stamp}.json"
    md_path = out_dir / f"ingestion-{stamp}.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    markdown = render_markdown(report)
    md_path.write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    summary = report["summary"]
    return 0 if summary["converted"] == summary["n_cases"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
