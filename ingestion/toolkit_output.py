"""Toolkit JSON envelope assembled from one Docling conversion.

This is the retrieval contract for the rest of the app: full text blocks,
tables, parsed line items, code-computed totals, document-level confidence,
and a consistency report. Match still consumes one blended quantity and
unit price; those blended figures are computed here when line arithmetic
closes, rather than asked of the LLM.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any

from ingestion.table_recognition import extract_tables
from ingestion.text_recognition import export_plain_text, extract_text_blocks

_QTY_HEADERS = {
    "qty",
    "quantity",
    "qty.",
    "units",
    "unit",
    "hrs",
    "hours",
    "qnty",
}
_PRICE_HEADERS = {
    "unit cost",
    "unit price",
    "unit price (s)",
    "unit price ($)",
    "rate",
    "price",
    "unitprice",
}
_AMOUNT_HEADERS = {
    "amount",
    "amount ($)",
    "amount (s)",
    "extension",
    "line total",
    "total",
    "ext",
}
_DESC_HEADERS = {
    "description",
    "item",
    "item description",
    "product name",
    "product",
    "particulars",
    "details",
}
_SKIP_ROW = re.compile(
    r"\b(grand total|subtotal|sub total|discount|tax rate|sales tax|balance due|"
    r"amount due|fee summary|invoice total|total amount|taxable)\b",
    re.IGNORECASE,
)
_TOTAL_LABEL = re.compile(r"^(tax|total|vat|gst)$", re.IGNORECASE)
_NUMBER = re.compile(
    r"-?\$?\s*([0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?|[0-9]+(?:\.[0-9]+)?)"
)
_PERCENT = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*%")
_EMAIL_OR_DOMAIN = re.compile(r"@|www\.|\.com\b|\.net\b|\.org\b", re.IGNORECASE)
_PO_LIKE = re.compile(r"\b(?:P\.?O\.?|PO)[-/\s]?\w+", re.IGNORECASE)
_CUSTOMER_MARKERS = re.compile(
    r"\b(bill to|client information|customer|order to|order by|orderby|deliver to|ship to)\b",
    re.IGNORECASE,
)
_ROLE_LABEL_VENDOR = re.compile(
    r"^(order\s*by|orderby|order\s*to|orderto|bill to|customer|client information|"
    r"invoice|purchase order|created by|cheatrd by|terms and conditions|"
    r"template\s*lab)$",
    re.IGNORECASE,
)


def _norm_header(value: str) -> str:
    return re.sub(r"\s+", " ", (value or "").strip().lower())


def parse_number(text: str | None) -> float | None:
    if text is None:
        return None
    cleaned = str(text).strip()
    if not cleaned:
        return None
    match = _NUMBER.search(cleaned.replace(" ", ""))
    if match is None:
        match = _NUMBER.search(cleaned)
    if match is None:
        return None
    try:
        return float(match.group(1).replace(",", ""))
    except ValueError:
        return None


def _classify_header(header: str) -> str | None:
    n = _norm_header(header)
    if not n:
        return None
    if n in _DESC_HEADERS or any(tok in n for tok in ("desc", "product", "particular", "item name")):
        return "description"
    if n in _QTY_HEADERS or any(tok in n for tok in ("qty", "quantity", "ouantity", "qnty", "hrs", "hour")):
        return "quantity"
    if n in _PRICE_HEADERS or any(tok in n for tok in ("unit cost", "unit price", "price", "rate", "nate", "cost")):
        return "unit_price"
    if n in _AMOUNT_HEADERS or any(tok in n for tok in ("amount", "arnount", "extension", "extens", "exte")):
        return "amount"
    if n in {"total", "tatal"} or n.endswith(" total"):
        return "amount"
    if "item" in n and "description" not in n:
        return "description"
    return None


def _column_map(headers: list[str]) -> dict[str, int]:
    mapping: dict[str, int] = {}
    classified = [_classify_header(h) for h in headers]
    # Prefer a dedicated amount column over a generic total when both exist.
    for idx, kind in enumerate(classified):
        if kind and kind not in mapping:
            mapping[kind] = idx
    # Bare "Unit" is quantity on PO3 (alongside Unit Price) and a price
    # alias on some invoices that already have a QTY column.
    if "quantity" not in mapping:
        for idx, header in enumerate(headers):
            if _norm_header(header) in {"unit", "units"}:
                mapping["quantity"] = idx
                break
    elif "unit_price" not in mapping:
        for idx, header in enumerate(headers):
            if _norm_header(header) in {"unit", "units"}:
                mapping["unit_price"] = idx
                break
    if classified.count("amount") > 1:
        for idx, header in enumerate(headers):
            n = _norm_header(header)
            if "amount" in n or "extension" in n or "extens" in n:
                mapping["amount"] = idx
                break
    if "description" not in mapping and headers:
        mapping["description"] = 0
    return mapping


def _row_cells(table: dict[str, Any], row: int) -> dict[int, str]:
    found: dict[int, str] = {}
    for cell in table.get("cells") or []:
        if cell.get("row") == row and cell.get("col") not in found:
            found[int(cell["col"])] = cell.get("text") or ""
    return found


def _looks_like_header_row(table: dict[str, Any], row: int) -> bool:
    if row == int(table.get("header_row") or 0):
        return True
    cells = [cell for cell in table.get("cells") or [] if cell.get("row") == row]
    if any(cell.get("column_header") for cell in cells):
        return True
    headers = {_norm_header(h) for h in table.get("headers") or [] if h}
    texts = {_norm_header(cell.get("text") or "") for cell in cells}
    return bool(headers) and len(headers & texts) >= 2


def _looks_like_totals_row(texts: list[str]) -> bool:
    joined = " ".join(texts)
    if _SKIP_ROW.search(joined):
        return True
    labels = [t.strip() for t in texts if t.strip()]
    return any(_TOTAL_LABEL.match(label) for label in labels)


def parse_line_items(tables: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for table in tables:
        mapping = _column_map(table.get("headers") or [])
        if "quantity" not in mapping and "amount" not in mapping:
            continue
        header_row = int(table.get("header_row") or 0)
        table_items: list[dict[str, Any]] = []
        for row in range(int(table.get("num_rows") or 0)):
            if row <= header_row or _looks_like_header_row(table, row):
                continue
            cells = _row_cells(table, row)
            texts = [cells.get(col, "") for col in range(int(table.get("num_cols") or 0))]
            if not any(t.strip() for t in texts):
                continue
            if _looks_like_totals_row(texts):
                continue
            description = cells.get(mapping.get("description", 0), "")
            quantity = parse_number(cells.get(mapping["quantity"])) if "quantity" in mapping else None
            unit_price = parse_number(cells.get(mapping["unit_price"])) if "unit_price" in mapping else None
            amount = parse_number(cells.get(mapping["amount"])) if "amount" in mapping else None
            if quantity is None and amount is None:
                continue
            if not (description or "").strip() and quantity is None:
                continue
            table_items.append(
                {
                    "description": description,
                    "quantity": quantity,
                    "unit_price": unit_price,
                    "amount": amount,
                    "table_id": table.get("id"),
                    "row": row,
                    "raw": {
                        "quantity": cells.get(mapping["quantity"]) if "quantity" in mapping else None,
                        "unit_price": cells.get(mapping["unit_price"]) if "unit_price" in mapping else None,
                        "amount": cells.get(mapping["amount"]) if "amount" in mapping else None,
                    },
                }
            )
        # A fee-summary block with amounts but no quantities is not a
        # line-item table. IN1's professional-services hours sit under a
        # later, OCR-garbled header ("Has" for Hrs); without a quantity
        # column those rows must not become a fake blended total.
        if table_items and not any(item.get("quantity") is not None for item in table_items):
            continue
        items.extend(table_items)
    return items


def _scan_money_labels(plain: str, tables: list[dict[str, Any]]) -> dict[str, float | None]:
    blobs = [plain]
    for table in tables:
        for cell in table.get("cells") or []:
            blobs.append(cell.get("text") or "")
    haystack = "\n".join(blobs)
    found: dict[str, float | None] = {
        "subtotal": None,
        "discount_amount": None,
        "discount_pct": None,
        "tax_rate": None,
        "tax_amount": None,
        "grand_total": None,
    }

    def _after(label: str) -> float | None:
        pattern = re.compile(label + r"[^\n$0-9-]{0,24}(-?\$?\s*[0-9][0-9,]*(?:\.[0-9]+)?)", re.IGNORECASE)
        match = pattern.search(haystack)
        return parse_number(match.group(1)) if match else None

    found["subtotal"] = _after(r"sub\s*total")
    discount_pct = re.search(r"discount\s*\(?\s*([0-9]+(?:\.[0-9]+)?)\s*%", haystack, re.IGNORECASE)
    if discount_pct:
        found["discount_pct"] = float(discount_pct.group(1))
    discount_amt = re.search(r"discount[^\n]{0,24}(-\s*\$?\s*[0-9][0-9,]*(?:\.[0-9]+)?)", haystack, re.IGNORECASE)
    if discount_amt:
        found["discount_amount"] = abs(parse_number(discount_amt.group(1)) or 0.0)
    tax_rate = re.search(
        r"(?:tax rate|sales tax\s*\(%\)|sales tax|gst)\D{0,24}([0-9]+(?:\.[0-9]+)?)\s*%?",
        haystack,
        re.IGNORECASE,
    )
    if tax_rate:
        found["tax_rate"] = float(tax_rate.group(1))
    nearby = re.search(r"tax rate[^\n]{0,60}", haystack, re.IGNORECASE)
    if nearby:
        pct = _PERCENT.search(haystack[nearby.start() : nearby.end() + 20])
        if pct:
            found["tax_rate"] = float(pct.group(1))
    found["tax_amount"] = _after(r"(?:sales tax|gst amount|\btax\b)(?!\s*rate)")
    found["grand_total"] = _after(r"(?:grand total|total amount|balance due|total due)")
    return found


def compute_totals(
    line_items: list[dict[str, Any]],
    plain: str,
    tables: list[dict[str, Any]],
    doc_type: str | None = None,
) -> dict[str, Any]:
    quantities = [item["quantity"] for item in line_items if item.get("quantity") is not None]
    amounts = [item["amount"] for item in line_items if item.get("amount") is not None]
    labels = _scan_money_labels(plain, tables)
    quantity_sum = sum(quantities) if quantities else None
    line_amount_sum = round(sum(amounts), 2) if amounts else None
    subtotal = labels["subtotal"] if labels["subtotal"] is not None else line_amount_sum
    discount_amount = labels["discount_amount"]
    if discount_amount is None and labels["discount_pct"] is not None and subtotal is not None and doc_type == "invoice":
        discount_amount = round(subtotal * labels["discount_pct"] / 100.0, 2)
    taxable = subtotal
    if doc_type != "po" and discount_amount and subtotal is not None:
        taxable = round(subtotal - discount_amount, 2)
    blended = None
    quantity_is_whole = (
        quantity_sum is not None
        and abs(quantity_sum - round(quantity_sum)) < 1e-9
        and all(abs(q - round(q)) < 1e-9 for q in quantities)
    )
    if quantity_is_whole and taxable not in (None, 0) and quantity_sum:
        blended = round(float(taxable) / float(quantity_sum), 2)
    return {
        "quantity": int(round(quantity_sum)) if quantity_is_whole else None,
        "quantity_raw": quantity_sum,
        "line_amount_sum": line_amount_sum,
        "subtotal": subtotal,
        "discount_amount": discount_amount,
        "taxable_amount": taxable,
        "tax_rate": labels["tax_rate"],
        "tax_amount": labels["tax_amount"],
        "grand_total": labels["grand_total"],
        "blended_unit_price": blended,
        "line_count": len(line_items),
    }


def _line_math_issues(line_items: list[dict[str, Any]]) -> list[str]:
    issues: list[str] = []
    checked = 0
    failed = 0
    for item in line_items:
        qty, price, amount = item.get("quantity"), item.get("unit_price"), item.get("amount")
        if qty is None or price is None or amount is None:
            continue
        checked += 1
        expected = qty * price
        tolerance = max(1.0, 0.05 * abs(amount))
        if abs(expected - amount) > tolerance:
            failed += 1
            issues.append(
                f"line {item.get('row')} math mismatch: {qty} x {price} != {amount}"
            )
    if checked and failed:
        return issues
    return []


def assess_consistency(
    *,
    plain: str,
    line_items: list[dict[str, Any]],
    totals: dict[str, Any],
    tables: list[dict[str, Any]],
) -> dict[str, Any]:
    issues = _line_math_issues(line_items)
    if tables and not line_items and len(plain.strip()) >= 20:
        # Tables were detected but no line items parsed -- keep going; header
        # extraction can still succeed. Not an automatic fail.
        pass
    if totals.get("line_count") and totals.get("quantity") is None and totals.get("quantity_raw"):
        # Fractional quantities (IN1 hours) are recorded, not treated as a hard fail.
        pass
    return {"ok": not issues, "issues": issues}


def _clean_score(raw: Any) -> float | None:
    if raw is None:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if math.isnan(value):
        return None
    return min(1.0, max(0.0, value))


def confidence_breakdown(report: Any, low: float | None, mean: float | None, grade: str) -> dict[str, Any]:
    return {
        "ocr": _clean_score(getattr(report, "ocr_score", None) if report is not None else None),
        "layout": _clean_score(getattr(report, "layout_score", None) if report is not None else None),
        "parse": _clean_score(getattr(report, "parse_score", None) if report is not None else None),
        "table": _clean_score(getattr(report, "table_score", None) if report is not None else None),
        "low": low,
        "mean": mean,
        "grade": grade,
    }


def build_toolkit(
    document: Any,
    *,
    filename: str | None = None,
    report: Any = None,
    low: float | None = None,
    mean: float | None = None,
    grade: str = "unspecified",
    page_count: int | None = None,
    doc_type: str | None = None,
) -> dict[str, Any]:
    plain = export_plain_text(document)
    blocks = extract_text_blocks(document)
    tables = extract_tables(document)
    line_items = parse_line_items(tables)
    totals = compute_totals(line_items, plain, tables, doc_type=doc_type)
    pages = getattr(document, "pages", None)
    if page_count is None:
        if isinstance(pages, dict):
            page_count = len(pages)
        elif pages is not None:
            try:
                page_count = len(pages)
            except TypeError:
                page_count = None
    toolkit = {
        "source": {"filename": filename, "pages": page_count},
        "confidence": confidence_breakdown(report, low, mean, grade),
        "text": {"plain": plain, "blocks": blocks},
        "tables": tables,
        "line_items": line_items,
        "totals": totals,
        "consistency": assess_consistency(plain=plain, line_items=line_items, totals=totals, tables=tables),
    }
    return toolkit


def apply_doc_type(toolkit: dict[str, Any] | None, doc_type: str | None) -> dict[str, Any] | None:
    """Recompute totals with the document type. Conversion does not know
    whether the upload is an invoice (discount comes off the taxable amount)
    or a PO (blend uses the subtotal)."""
    if not toolkit:
        return toolkit
    tables = toolkit.get("tables") or []
    plain = (toolkit.get("text") or {}).get("plain") or ""
    line_items = toolkit.get("line_items") or parse_line_items(tables)
    updated = dict(toolkit)
    updated["line_items"] = line_items
    updated["totals"] = compute_totals(line_items, plain, tables, doc_type=doc_type)
    updated["consistency"] = assess_consistency(
        plain=plain, line_items=line_items, totals=updated["totals"], tables=tables
    )
    return updated


def _slim_tables(tables: list[dict[str, Any]]) -> list[dict[str, Any]]:
    slim = []
    for table in tables:
        rows: dict[int, dict[int, str]] = {}
        for cell in table.get("cells") or []:
            rows.setdefault(int(cell.get("row") or 0), {})[int(cell.get("col") or 0)] = cell.get("text") or ""
        grid = []
        for row_idx in range(int(table.get("num_rows") or 0)):
            grid.append([rows.get(row_idx, {}).get(col, "") for col in range(int(table.get("num_cols") or 0))])
        slim.append(
            {
                "id": table.get("id"),
                "headers": table.get("headers") or [],
                "rows": grid,
            }
        )
    return slim


def extraction_user_payload(raw_text: str, toolkit: dict[str, Any] | None) -> str:
    """LLM user message. Golden/demo fixtures still pass plain raw_text;
    a real upload passes a compact toolkit JSON (no cell boxes) so the
    model is not asked to rediscover tables from a Markdown dump, and so
    the payload stays inside the local model's prompt budget."""
    if not toolkit:
        return raw_text
    blocks = []
    for block in (toolkit.get("text") or {}).get("blocks") or []:
        text = (block.get("text") or "").strip()
        if text:
            blocks.append({"label": block.get("label"), "text": text})
    plain = (toolkit.get("text") or {}).get("plain") or raw_text
    consistency = toolkit.get("consistency") or {}
    totals = dict(toolkit.get("totals") or {})
    if not consistency.get("ok", True):
        # Don't invite the model to copy a blend computed from OCR-broken
        # line math (PO1's 80 x 10 != 110, PO2's 5955 amount).
        totals["quantity"] = None
        totals["blended_unit_price"] = None
    slim = {
        "text_blocks": blocks,
        "plain_text": plain,
        "tables": _slim_tables(toolkit.get("tables") or []),
        "line_items": [
            {
                "description": item.get("description"),
                "quantity": item.get("quantity"),
                "unit_price": item.get("unit_price"),
                "amount": item.get("amount"),
            }
            for item in (toolkit.get("line_items") or [])
        ],
        "totals": totals,
        "consistency": consistency,
    }
    return json.dumps(slim, ensure_ascii=False)


def _looks_like_email_or_domain(value: str) -> bool:
    return bool(value) and bool(_EMAIL_OR_DOMAIN.search(value))


def _header_vendor_candidate(toolkit: dict[str, Any]) -> str | None:
    skip = re.compile(
        r"^(bill to|invoice|purchase order|monthly invoice|customer|order to|order by|"
        r"client information|template\s*lab|o\.?\s*invoice|orderby|order by|"
        r"created by|cheatrd by|invoice\s*#|date of issue|terms and conditions|"
        r"additional nates|attachments|bank & payment details|authorized signature)$",
        re.IGNORECASE,
    )
    blocks = (toolkit.get("text") or {}).get("blocks") or []
    picture_bits = []
    for block in blocks:
        if str(block.get("label") or "") != "picture_text":
            continue
        text = (block.get("text") or "").strip()
        if re.search(r"\b(upi|scan|pay|qr)\b", text, re.IGNORECASE) or len(text) > 24:
            if picture_bits:
                break
            continue
        if text and not skip.match(text) and not _looks_like_email_or_domain(text):
            picture_bits.append(text)
    if picture_bits:
        joined = " ".join(picture_bits)
        if len(joined) <= 60:
            return joined
    for block in blocks:
        text = (block.get("text") or "").strip()
        if not text or skip.match(text) or _looks_like_email_or_domain(text):
            continue
        label = str(block.get("label") or "")
        if label in {"page_header", "section_header", "title"} and len(text) <= 60:
            return text
    for block in blocks:
        text = (block.get("text") or "").strip()
        if not text or skip.match(text) or _looks_like_email_or_domain(text):
            continue
        if _CUSTOMER_MARKERS.search(text):
            break
        if 2 <= len(text) <= 40 and not re.search(r"\d{3,}", text):
            return text
    # Split letterhead such as FOOBAR / LABS, stopping at the first form label.
    head = []
    for block in blocks[:6]:
        text = (block.get("text") or "").strip()
        if not text:
            continue
        if skip.match(text) or _CUSTOMER_MARKERS.search(text) or _ROLE_LABEL_VENDOR.match(text):
            if head:
                break
            continue
        if len(text) <= 24 and not re.search(r"\d{3,}", text):
            head.append(text)
        elif head:
            break
    joined = " ".join(head)
    if joined and len(joined) <= 60:
        return joined
    return None


def _fold_ws(value: str) -> str:
    return re.sub(r"\s+", " ", (value or "").strip().lower())


def _candidate_sits_above_customer(candidate: str, before: str) -> bool:
    """True when the letterhead name is above the customer block, including
    a split logo such as FOOBAR / LABS that is not one contiguous string."""
    cand = _fold_ws(candidate)
    head = _fold_ws(before)
    if not cand or not head:
        return False
    if cand in head:
        return True
    tokens = [tok for tok in cand.split() if tok]
    return bool(tokens) and all(tok in head for tok in tokens)


def _vendor_looks_like_customer(vendor: str, plain: str, candidate: str | None = None) -> bool:
    if not vendor or not plain:
        return False
    cleaned = re.sub(r"\S+@\S+|www\.\S+|\S+\.(?:com|net|org)\b", " ", plain, flags=re.IGNORECASE)
    match = _CUSTOMER_MARKERS.search(cleaned)
    if not match:
        return False
    after = cleaned[match.start() :]
    before = cleaned[: match.start()]
    vendor_l = _fold_ws(vendor)
    vendor_after_marker = vendor_l in _fold_ws(after) and vendor_l not in _fold_ws(before)
    if not vendor_after_marker:
        return False
    # Only swap when the letterhead candidate actually sits above the
    # customer block. IN2 prints BILL TO before CLEANING SERVICES, so a
    # later issuer name must not be treated as the customer.
    if candidate:
        return _candidate_sits_above_customer(candidate, before)
    return True


def _invoice_date_from_toolkit(toolkit: dict[str, Any]) -> str | None:
    from core.extraction import parse_flexible_date

    for table in toolkit.get("tables") or []:
        cells = table.get("cells") or []
        date_cols = {
            int(cell.get("col") or 0)
            for cell in cells
            if re.search(r"invoice\s*date", cell.get("text") or "", re.IGNORECASE)
        }
        due_cols = {
            int(cell.get("col") or 0)
            for cell in cells
            if re.search(r"due\s*date|payment\s*due", cell.get("text") or "", re.IGNORECASE)
        }
        if not date_cols:
            continue
        for cell in cells:
            col = int(cell.get("col") or 0)
            if col not in date_cols or col in due_cols:
                continue
            raw = (cell.get("text") or "").strip()
            if not raw or re.search(r"invoice\s*date", raw, re.IGNORECASE):
                continue
            try:
                return parse_flexible_date(raw).strftime("%Y-%m-%d")
            except ValueError:
                continue
    match = re.search(r"invoice date[:\s-]*([A-Za-z]{3,9}\.?\s+\d{1,2},?\s+\d{4}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2})", (toolkit.get("text") or {}).get("plain") or "", re.IGNORECASE)
    if match:
        try:
            return parse_flexible_date(match.group(1).replace(".", "")).strftime("%Y-%m-%d")
        except ValueError:
            return None
    return None


def sanitize_extracted_fields(doc_type: str, fields: Any, toolkit: dict[str, Any] | None) -> Any:
    """Correct identity-role mistakes the small model still makes on real
    pages, using labeled blocks rather than a second LLM call."""
    if fields is None or not toolkit:
        return fields
    updates: dict[str, Any] = {}
    vendor = getattr(fields, "vendor", None)
    candidate = _header_vendor_candidate(toolkit)
    plain = ((toolkit.get("text") or {}).get("plain") or "")
    if (
        isinstance(vendor, str)
        and candidate
        and vendor.strip().lower() != candidate.lower()
        and (
            _looks_like_email_or_domain(vendor)
            or _vendor_looks_like_customer(vendor, plain, candidate)
            or _ROLE_LABEL_VENDOR.match(vendor.strip())
            or (vendor.strip().lower() not in plain.lower() and candidate.lower() in plain.lower())
        )
    ):
        updates["vendor"] = candidate
    if doc_type == "invoice":
        po_reference = getattr(fields, "po_reference", None)
        if (
            isinstance(po_reference, str)
            and po_reference.strip()
            and (
                _looks_like_email_or_domain(po_reference)
                or (
                    re.search(r"project no", plain, re.IGNORECASE)
                    and po_reference.strip() in plain
                    and not _PO_LIKE.search(po_reference)
                )
            )
        ):
            updates["po_reference"] = ""
        labeled_date = _invoice_date_from_toolkit(toolkit)
        extracted_date = getattr(fields, "invoice_date", None)
        if labeled_date and extracted_date and labeled_date != extracted_date:
            updates["invoice_date"] = labeled_date
    if not updates:
        return fields
    return fields.model_copy(update=updates)


def overlay_code_totals(doc_type: str, fields: Any, toolkit: dict[str, Any] | None) -> Any:
    """Replace blended quantity/price with code totals when line items parsed
    as whole units and the blend is available. Leaves LLM values in place
    when the page has fractional quantities or no usable table."""
    if fields is None or not toolkit:
        return fields
    totals = toolkit.get("totals") or {}
    quantity = totals.get("quantity")
    blended = totals.get("blended_unit_price")
    updates: dict[str, Any] = {}
    if doc_type in {"invoice", "po"} and quantity is not None and blended is not None:
        updates["quantity"] = int(quantity)
        updates["unit_price"] = float(blended)
    if doc_type == "grn" and quantity is not None:
        updates["quantity_received"] = int(quantity)
    if not updates:
        return fields
    return fields.model_copy(update=updates)


def identity_issues(doc_type: str, fields: Any, toolkit: dict[str, Any] | None) -> list[str]:
    if fields is None:
        return []
    issues: list[str] = []
    vendor = getattr(fields, "vendor", None)
    if isinstance(vendor, str) and _looks_like_email_or_domain(vendor):
        issues.append("vendor looks like an email or domain, not the issuing party")
    if doc_type == "invoice":
        po_reference = getattr(fields, "po_reference", "") or ""
        if _looks_like_email_or_domain(po_reference):
            issues.append("po_reference looks like an email or domain")
    return issues


def finalize_extraction(doc_type: str, fields: Any, toolkit: dict[str, Any] | None) -> tuple[Any, list[str]]:
    if fields is None:
        return None, []
    fields = sanitize_extracted_fields(doc_type, fields, toolkit)
    issues = identity_issues(doc_type, fields, toolkit)
    if toolkit:
        issues.extend((toolkit.get("consistency") or {}).get("issues") or [])
    # Overlay blended totals only when line math closed. A garbled OCR
    # amount (PO2's 5955.00) must not rewrite quantity/price and then
    # still look internally consistent.
    if not issues:
        fields = overlay_code_totals(doc_type, fields, toolkit)
    return fields, issues
