"""Text recognition over a converted DoclingDocument.

Docling's default export_to_text() keeps the BODY content layer only and does
not walk picture children. Invoice/PO logos and page headers often live in
those omitted places -- Fountainhead A+E on IN1.png and FOOBAR LABS on
PO1.jpg are the measured cases. This module is the one place the full
recovered text and labeled blocks are built.
"""
from __future__ import annotations

from typing import Any


def _bbox_dict(bbox: Any) -> dict[str, Any] | None:
    if bbox is None:
        return None
    coord = getattr(bbox, "coord_origin", None)
    return {
        "l": float(getattr(bbox, "l", 0.0)),
        "t": float(getattr(bbox, "t", 0.0)),
        "r": float(getattr(bbox, "r", 0.0)),
        "b": float(getattr(bbox, "b", 0.0)),
        "coord_origin": str(coord) if coord is not None else None,
    }


def _page_and_bbox(item: Any) -> tuple[int | None, dict[str, Any] | None]:
    prov = getattr(item, "prov", None) or []
    if not prov:
        return None, None
    first = prov[0]
    page = getattr(first, "page_no", None)
    return (int(page) if page is not None else None), _bbox_dict(getattr(first, "bbox", None))


def export_plain_text(document: Any) -> str:
    """Full recovered text: body + furniture + picture children.

    Falls back to a no-kwargs export so unit-test fakes that only implement
    export_to_text() keep working.
    """
    if document is None:
        return ""
    export = getattr(document, "export_to_text", None)
    if export is None:
        return ""
    try:
        from docling_core.types.doc.common.content_layer import ContentLayer

        return export(included_content_layers=set(ContentLayer), traverse_pictures=True) or ""
    except (TypeError, ImportError):
        return export() or ""


def extract_text_blocks(document: Any) -> list[dict[str, Any]]:
    """Labeled text blocks in document order, including picture children."""
    if document is None:
        return []
    blocks: list[dict[str, Any]] = []
    for item in getattr(document, "texts", None) or []:
        text = (getattr(item, "text", None) or "").strip()
        if not text:
            continue
        page, bbox = _page_and_bbox(item)
        blocks.append(
            {
                "label": str(getattr(item, "label", "text")),
                "content_layer": str(getattr(item, "content_layer", "body")),
                "text": text,
                "page": page,
                "bbox": bbox,
            }
        )
    for picture in getattr(document, "pictures", None) or []:
        page, bbox = _page_and_bbox(picture)
        for child in getattr(picture, "children", None) or []:
            resolved = child
            resolve = getattr(child, "resolve", None)
            if callable(resolve):
                try:
                    resolved = resolve(document)
                except Exception:
                    continue
            text = (getattr(resolved, "text", None) or "").strip()
            if not text:
                continue
            child_page, child_bbox = _page_and_bbox(resolved)
            blocks.append(
                {
                    "label": "picture_text",
                    "content_layer": str(getattr(resolved, "content_layer", "body")),
                    "text": text,
                    "page": child_page if child_page is not None else page,
                    "bbox": child_bbox or bbox,
                }
            )
    return blocks
