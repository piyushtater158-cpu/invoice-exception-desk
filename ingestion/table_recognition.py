"""Table recognition over a converted DoclingDocument.

TableFormer already fills each cell with OCR/parse text. This module copies
that structure into the toolkit JSON contract: raw cell text, spans, header
flags, and boxes. Numeric parsing lives in toolkit_output.py.
"""
from __future__ import annotations

import re
from typing import Any

from ingestion.text_recognition import _bbox_dict, _page_and_bbox


def _cell_dict(cell: Any) -> dict[str, Any]:
    return {
        "row": int(getattr(cell, "start_row_offset_idx", 0)),
        "col": int(getattr(cell, "start_col_offset_idx", 0)),
        "row_span": int(getattr(cell, "row_span", 1) or 1),
        "col_span": int(getattr(cell, "col_span", 1) or 1),
        "text": getattr(cell, "text", "") or "",
        "column_header": bool(getattr(cell, "column_header", False)),
        "row_header": bool(getattr(cell, "row_header", False)),
        "row_section": bool(getattr(cell, "row_section", False)),
        "bbox": _bbox_dict(getattr(cell, "bbox", None)),
    }


_QTY_HINTS = ("qty", "quantity", "ouantity", "qnty", "hrs", "hours")
_MONEY_HINTS = ("amount", "arnount", "amourt", "price", "rate", "nate", "cost", "total", "tatal", "ext", "exz")
_DESC_HINTS = ("desc", "product", "item", "particular")


def _header_score(texts: list[str]) -> int:
    qty = any(text in {"unit", "units"} or any(hint in text for hint in _QTY_HINTS) for text in texts)
    money = any(any(hint in text for hint in _MONEY_HINTS) for text in texts)
    desc = any(any(hint in text for hint in _DESC_HINTS) for text in texts)
    if qty and money:
        return 10 + int(desc) + sum(1 for text in texts if text)
    return int(qty) + int(money) + int(desc)


def detect_header_row(num_rows: int, num_cols: int, cells: list[dict[str, Any]]) -> int:
    """Pick the row that looks most like a line-item header. Some pages
    (PO3, IN1) put a metadata banner in row 0 and the real column names
    a few rows down."""
    best_row = 0
    best_score = -1
    for row in range(max(num_rows, 0)):
        texts = []
        for cell in cells:
            if cell.get("row") == row:
                texts.append(_norm_header(cell.get("text") or ""))
        score = _header_score(texts)
        if any(cell.get("column_header") and cell.get("row") == row for cell in cells):
            score += 1
        if score > best_score:
            best_score = score
            best_row = row
    return best_row if best_score >= 2 else 0


def _norm_header(value: str) -> str:
    return re.sub(r"\s+", " ", (value or "").strip().lower())


def _headers_for_table(num_cols: int, cells: list[dict[str, Any]], header_row: int = 0) -> list[str]:
    """Header labels by column. Prefer Docling's column_header flag, then
    fall back to row 0 -- measured on IN2/PO2, the first header cell is
    often unflagged even when the rest of the row is flagged."""
    headers = [""] * max(num_cols, 0)
    flagged = [cell for cell in cells if cell["column_header"] and cell["row"] == header_row]
    source = flagged or [cell for cell in cells if cell["row"] == header_row]
    for cell in source:
        col = cell["col"]
        if 0 <= col < len(headers) and not headers[col]:
            headers[col] = cell["text"]
    for cell in cells:
        if cell["row"] != header_row:
            continue
        col = cell["col"]
        if 0 <= col < len(headers) and not headers[col]:
            headers[col] = cell["text"]
    return headers


def extract_tables(document: Any) -> list[dict[str, Any]]:
    tables: list[dict[str, Any]] = []
    for index, table in enumerate(getattr(document, "tables", None) or []):
        data = getattr(table, "data", None)
        raw_cells = list(getattr(data, "table_cells", None) or [])
        cells = [_cell_dict(cell) for cell in raw_cells]
        num_rows = int(getattr(data, "num_rows", 0) or 0)
        num_cols = int(getattr(data, "num_cols", 0) or 0)
        page, bbox = _page_and_bbox(table)
        header_row = detect_header_row(num_rows, num_cols, cells)
        tables.append(
            {
                "id": f"table-{index}",
                "page": page,
                "bbox": bbox,
                "num_rows": num_rows,
                "num_cols": num_cols,
                "header_row": header_row,
                "headers": _headers_for_table(num_cols, cells, header_row=header_row),
                "cells": cells,
            }
        )
    return tables
