"""Unit tests for the Docling toolkit JSON: full text export, table shape,
line-item parse, blended totals, and the consistency/role gates."""
from types import SimpleNamespace

from core.extraction import InvoiceFields
from core.match import PurchaseOrder
from ingestion.table_recognition import extract_tables
from ingestion.text_recognition import export_plain_text, extract_text_blocks
from ingestion.toolkit_output import (
    apply_doc_type,
    build_toolkit,
    compute_totals,
    extraction_user_payload,
    finalize_extraction,
    overlay_code_totals,
    parse_line_items,
    parse_number,
    sanitize_extracted_fields,
)


class _ExportDoc:
    def __init__(self, text="hello", texts=None, tables=None, pictures=None, pages=None):
        self._text = text
        self.texts = texts or []
        self.tables = tables or []
        self.pictures = pictures or []
        self.pages = pages or {1: object()}

    def export_to_text(self, **kwargs):
        layers = kwargs.get("included_content_layers")
        traverse = kwargs.get("traverse_pictures")
        if layers is not None or traverse:
            return self._text + " Fountainhead A+E FOOBAR LABS"
        return self._text


def test_export_plain_text_requests_furniture_and_picture_layers():
    doc = _ExportDoc("BODY ONLY")
    text = export_plain_text(doc)
    assert "Fountainhead A+E" in text
    assert "FOOBAR LABS" in text


def test_export_plain_text_falls_back_when_export_rejects_kwargs():
    class _Bare:
        def export_to_text(self):
            return "bare text"

    assert export_plain_text(_Bare()) == "bare text"


def test_extract_text_blocks_keeps_label_layer_and_picture_children():
    header = SimpleNamespace(
        text="Fountainhead A+E",
        label="page_header",
        content_layer="furniture",
        prov=[SimpleNamespace(page_no=1, bbox=SimpleNamespace(l=1, t=2, r=3, b=4, coord_origin="TOPLEFT"))],
    )
    child = SimpleNamespace(text="FOOBAR LABS", content_layer="body", prov=[])
    picture = SimpleNamespace(prov=[], children=[child])
    doc = _ExportDoc(texts=[header], pictures=[picture])
    blocks = extract_text_blocks(doc)
    assert blocks[0]["label"] == "page_header"
    assert blocks[0]["content_layer"] == "furniture"
    assert blocks[0]["page"] == 1
    assert any(block["label"] == "picture_text" and block["text"] == "FOOBAR LABS" for block in blocks)


def _cell(row, col, text, header=False):
    return SimpleNamespace(
        start_row_offset_idx=row,
        start_col_offset_idx=col,
        row_span=1,
        col_span=1,
        text=text,
        column_header=header,
        row_header=False,
        row_section=False,
        bbox=None,
    )


def test_extract_tables_fills_headers_from_row_zero_when_first_cell_is_unflagged():
    table = SimpleNamespace(
        data=SimpleNamespace(
            num_rows=2,
            num_cols=4,
            table_cells=[
                _cell(0, 0, "DESCRIPTION", header=False),
                _cell(0, 1, "QTY", header=True),
                _cell(0, 2, "Unit", header=True),
                _cell(0, 3, "Amount", header=True),
                _cell(1, 0, "Labor"),
                _cell(1, 1, "3"),
                _cell(1, 2, "$10.00"),
                _cell(1, 3, "$30.00"),
            ],
        ),
        prov=[SimpleNamespace(page_no=1, bbox=None)],
    )
    tables = extract_tables(SimpleNamespace(tables=[table]))
    assert tables[0]["id"] == "table-0"
    assert tables[0]["header_row"] == 0
    assert tables[0]["headers"] == ["DESCRIPTION", "QTY", "Unit", "Amount"]
    assert tables[0]["cells"][4]["text"] == "Labor"
    assert tables[0]["num_rows"] == 2


def test_extract_tables_finds_a_line_item_header_below_a_metadata_banner():
    table = SimpleNamespace(
        data=SimpleNamespace(
            num_rows=4,
            num_cols=4,
            table_cells=[
                _cell(0, 0, "START DATE", header=True),
                _cell(0, 1, "CANCEL DATE", header=True),
                _cell(0, 2, "ORDERED BY", header=True),
                _cell(0, 3, "TERMS", header=True),
                _cell(1, 0, "mm/dd/yyyy"),
                _cell(1, 1, "mm/dd/yyyy"),
                _cell(1, 2, "John Smith"),
                _cell(1, 3, "Net 30"),
                _cell(2, 0, "Unit"),
                _cell(2, 1, "Description"),
                _cell(2, 2, "Unit Price"),
                _cell(2, 3, "Amount"),
                _cell(3, 0, "150"),
                _cell(3, 1, "Tee"),
                _cell(3, 2, "3.50"),
                _cell(3, 3, "525.00"),
            ],
        ),
        prov=[],
    )
    tables = extract_tables(SimpleNamespace(tables=[table]))
    assert tables[0]["header_row"] == 2
    assert tables[0]["headers"][0] == "Unit"
    items = parse_line_items(tables)
    assert len(items) == 1
    assert items[0]["quantity"] == 150
    assert items[0]["amount"] == 525.0


def test_parse_number_strips_currency_and_commas():
    assert parse_number("$1,812.50") == 1812.50
    assert parse_number("  3 ") == 3.0
    assert parse_number("") is None


def test_parse_line_items_skips_totals_rows_and_keeps_qty_aliases():
    tables = [
        {
            "id": "table-0",
            "num_rows": 4,
            "num_cols": 4,
            "headers": ["Description", "QTY", "Unit", "Amount"],
            "cells": [
                {"row": 0, "col": 0, "text": "Description", "column_header": True},
                {"row": 0, "col": 1, "text": "QTY", "column_header": True},
                {"row": 0, "col": 2, "text": "Unit", "column_header": True},
                {"row": 0, "col": 3, "text": "Amount", "column_header": True},
                {"row": 1, "col": 0, "text": "Mop", "column_header": False},
                {"row": 1, "col": 1, "text": "3", "column_header": False},
                {"row": 1, "col": 2, "text": "$50.00", "column_header": False},
                {"row": 1, "col": 3, "text": "$150.00", "column_header": False},
                {"row": 2, "col": 0, "text": "Cloth", "column_header": False},
                {"row": 2, "col": 1, "text": "2", "column_header": False},
                {"row": 2, "col": 2, "text": "$20.00", "column_header": False},
                {"row": 2, "col": 3, "text": "$40.00", "column_header": False},
                {"row": 3, "col": 0, "text": "Subtotal", "column_header": False},
                {"row": 3, "col": 1, "text": "", "column_header": False},
                {"row": 3, "col": 2, "text": "", "column_header": False},
                {"row": 3, "col": 3, "text": "$190.00", "column_header": False},
            ],
        }
    ]
    items = parse_line_items(tables)
    assert len(items) == 2
    assert items[0]["quantity"] == 3
    assert items[0]["unit_price"] == 50.0
    assert items[1]["amount"] == 40.0


def test_invoice_blend_uses_taxable_amount_after_discount():
    items = [
        {"quantity": 3, "unit_price": 50.0, "amount": 150.0, "row": 1},
        {"quantity": 15, "unit_price": 49.666, "amount": 745.0, "row": 2},
    ]
    totals = compute_totals(
        items,
        "Subtotal $895.00\nDiscount (5%) -$50.00\nTax Rate 10%\n",
        [],
        doc_type="invoice",
    )
    assert totals["quantity"] == 18
    assert totals["taxable_amount"] == 845.0
    assert totals["blended_unit_price"] == 46.94


def test_po_blend_uses_subtotal_not_grand_total():
    items = [
        {"quantity": 1, "unit_price": 100.0, "amount": 100.0, "row": 1},
        {"quantity": 4, "unit_price": 866.25, "amount": 3465.0, "row": 2},
    ]
    totals = compute_totals(items, "Subtotal $3,565.00\nTaxes 10%\nTotal $3,921.50", [], doc_type="po")
    assert totals["quantity"] == 5
    assert totals["blended_unit_price"] == 713.0


def test_fractional_quantities_do_not_overlay_an_integer_blend():
    items = [{"quantity": 1.5, "unit_price": 100.0, "amount": 150.0, "row": 1}]
    totals = compute_totals(items, "", [], doc_type="invoice")
    assert totals["quantity"] is None
    assert totals["quantity_raw"] == 1.5
    fields = InvoiceFields(
        vendor="Fountainhead A+E",
        invoice_number="GALT-009",
        invoice_date="2013-08-31",
        po_reference="",
        quantity=1,
        unit_price=11812.50,
        tax_rate=None,
    )
    overlaid = overlay_code_totals("invoice", fields, {"totals": totals})
    assert overlaid.quantity == 1


def test_overlay_replaces_blended_quantity_and_unit_price():
    fields = InvoiceFields(
        vendor="CLEANING SERVICES",
        invoice_number="1000-15088",
        invoice_date="2023-06-12",
        po_reference="",
        quantity=3,
        unit_price=50.0,
        tax_rate=10.0,
    )
    toolkit = {"totals": {"quantity": 18, "blended_unit_price": 46.94}}
    overlaid = overlay_code_totals("invoice", fields, toolkit)
    assert overlaid.quantity == 18
    assert overlaid.unit_price == 46.94


def test_sanitize_replaces_email_vendor_with_header_block():
    fields = PurchaseOrder(po_number="001", vendor="sales@foobar.example", quantity=20, unit_price=10000.0, tax_rate=18.0)
    toolkit = {
        "text": {
            "plain": "FOOBAR LABS Purchase Order",
            "blocks": [{"label": "picture_text", "text": "FOOBAR LABS", "content_layer": "body"}],
        }
    }
    cleaned = sanitize_extracted_fields("po", fields, toolkit)
    assert cleaned.vendor == "FOOBAR LABS"


def test_invoice_date_prefers_labeled_invoice_date_over_due_date():
    fields = InvoiceFields(
        vendor="Fountainhead A+E",
        invoice_number="GALT-009",
        invoice_date="2013-09-30",
        po_reference="",
        quantity=1,
        unit_price=11812.50,
        tax_rate=None,
    )
    toolkit = {
        "text": {"plain": "INVOICE DATE Avg 31, 2013 PAYMENT DUE DATE Sep 30, 2013", "blocks": []},
        "tables": [
            {
                "header_row": 3,
                "headers": ["", "", "%"],
                "cells": [
                    {"row": 0, "col": 2, "text": "INVOICE DATE"},
                    {"row": 0, "col": 3, "text": "PAYMENT DUE DATE"},
                    {"row": 1, "col": 2, "text": "Avg 31, 2013"},
                    {"row": 1, "col": 3, "text": "Sep 30, 2013"},
                ],
            }
        ],
    }
    cleaned = sanitize_extracted_fields("invoice", fields, toolkit)
    assert cleaned.invoice_date == "2013-08-31"


def test_project_number_is_not_kept_as_invoice_po_reference():
    fields = InvoiceFields(
        vendor="Fountainhead A+E",
        invoice_number="GALT-009",
        invoice_date="2013-08-31",
        po_reference="2012-0001",
        quantity=1,
        unit_price=11812.50,
        tax_rate=None,
    )
    toolkit = {"text": {"plain": "OUR PROJECT NO. 2012-0001\nFountainhead A+E", "blocks": []}}
    cleaned = sanitize_extracted_fields("invoice", fields, toolkit)
    assert cleaned.po_reference == ""


def test_line_math_mismatch_is_an_inconsistency():
    items = [{"quantity": 3, "unit_price": 50.0, "amount": 10.0, "row": 1, "description": "bad"}]
    toolkit = build_toolkit(_ExportDoc("enough recovered text for a document"))
    toolkit["line_items"] = items
    toolkit["totals"] = compute_totals(items, "", [], doc_type="invoice")
    fields = InvoiceFields(
        vendor="Acme",
        invoice_number="INV-1",
        invoice_date="2026-01-01",
        po_reference="PO-1",
        quantity=3,
        unit_price=50.0,
        tax_rate=18.0,
    )
    _, issues = finalize_extraction("invoice", fields, apply_doc_type({**toolkit, "line_items": items, "consistency": {"ok": False, "issues": ["line 1 math mismatch: 3 x 50.0 != 10.0"]}}, "invoice"))
    assert any("math mismatch" in issue for issue in issues)


def test_extraction_user_payload_sends_toolkit_json_not_a_markdown_table():
    payload = extraction_user_payload(
        "plain",
        {"text": {"plain": "plain", "blocks": [{"text": "Vendor"}]}, "tables": [{"id": "table-0"}], "line_items": [], "totals": {}},
    )
    assert payload.startswith("{")
    assert "table-0" in payload
    assert "bbox" not in payload
    assert extraction_user_payload("plain", None) == "plain"


def test_customer_party_is_replaced_with_letterhead_vendor():
    fields = PurchaseOrder(
        po_number="123456/22",
        vendor="FASHION ITEMSINC",
        quantity=5,
        unit_price=713.0,
        tax_rate=10.0,
    )
    toolkit = {
        "text": {
            "plain": "FASHION QUEEN\nPurchase Order\nCLIENT INFORMATION\nFASHION ITEMSINC Attn. Sam Martin",
            "blocks": [
                {"label": "section_header", "text": "FASHION QUEEN"},
                {"label": "text", "text": "CLIENT INFORMATION"},
                {"label": "text", "text": "FASHION ITEMSINC"},
            ],
        }
    }
    cleaned = sanitize_extracted_fields("po", fields, toolkit)
    assert cleaned.vendor == "FASHION QUEEN"


def test_form_label_is_not_kept_as_po_vendor():
    fields = PurchaseOrder(po_number="001", vendor="OrderBy", quantity=20, unit_price=10000.0, tax_rate=18.0)
    toolkit = {
        "text": {
            "plain": "FOOBAR LABS Purchase Order OrderBy Studio Den",
            "blocks": [
                {"label": "picture_text", "text": "FOOBAR"},
                {"label": "picture_text", "text": "LABS"},
                {"label": "text", "text": "OrderBy"},
            ],
        }
    }
    cleaned = sanitize_extracted_fields("po", fields, toolkit)
    assert cleaned.vendor == "FOOBAR LABS"


def test_template_watermark_is_replaced_with_the_issuer_header():
    fields = InvoiceFields(
        vendor="TemplateLab",
        invoice_number="1000-15088",
        invoice_date="2023-06-12",
        po_reference="",
        quantity=18,
        unit_price=46.94,
        tax_rate=10.0,
    )
    toolkit = {
        "text": {
            "plain": "TemplateLAB\nINVOICE\nBILL TO\nClient Name\nCLEANING SERVICES",
            "blocks": [
                {"label": "text", "text": "TemplateLAB"},
                {"label": "section_header", "text": "BILL TO"},
                {"label": "section_header", "text": "CLEANING SERVICES"},
            ],
        }
    }
    cleaned = sanitize_extracted_fields("invoice", fields, toolkit)
    assert cleaned.vendor == "CLEANING SERVICES"


def test_split_letterhead_replaces_the_ocr_customer_party():
    fields = PurchaseOrder(
        po_number="00s",
        vendor="Foobar Lads",
        quantity=80,
        unit_price=10.0,
        tax_rate=2.0,
    )
    toolkit = {
        "text": {
            "plain": "FOOBAR\n\nLABS\n\nPurchase Order\n\nOrderBy\n\nOrder To\n\nFoobar Lads\n\nStudio Den",
            "blocks": [
                {"label": "picture_text", "text": "FOOBAR"},
                {"label": "picture_text", "text": "LABS"},
                {"label": "text", "text": "Purchase Order"},
                {"label": "text", "text": "OrderBy"},
                {"label": "text", "text": "Order To"},
                {"label": "text", "text": "Foobar Lads"},
            ],
        }
    }
    cleaned = sanitize_extracted_fields("po", fields, toolkit)
    assert cleaned.vendor == "FOOBAR LABS"


def test_invoice_issuer_after_bill_to_is_not_replaced_with_a_form_label():
    fields = InvoiceFields(
        vendor="CLEANING SERVICES",
        invoice_number="1000-15088",
        invoice_date="2023-06-12",
        po_reference="",
        quantity=18,
        unit_price=46.94,
        tax_rate=10.0,
    )
    toolkit = {
        "text": {
            "plain": "O. INVOICE\nBILL TO\nClient Name\nCHEATRD BY\nCLEANING SERVICES",
            "blocks": [
                {"label": "text", "text": "O. INVOICE"},
                {"label": "section_header", "text": "BILL TO"},
                {"label": "text", "text": "CHEATRD BY"},
                {"label": "section_header", "text": "CLEANING SERVICES"},
            ],
        }
    }
    cleaned = sanitize_extracted_fields("invoice", fields, toolkit)
    assert cleaned.vendor == "CLEANING SERVICES"


def test_build_toolkit_envelope_has_the_retrieval_contract_keys():
    toolkit = build_toolkit(_ExportDoc("INVOICE NUMBER GALT-009 extra recovered text"), filename="IN1.png")
    assert set(toolkit) >= {"source", "confidence", "text", "tables", "line_items", "totals", "consistency"}
    assert toolkit["source"]["filename"] == "IN1.png"
    assert toolkit["confidence"]["table"] is None
    assert "Fountainhead A+E" in toolkit["text"]["plain"]
