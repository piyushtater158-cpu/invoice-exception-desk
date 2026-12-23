"""Real Docling integration: converts an uploaded document (PDF, DOCX, image,
etc.) into plain text for the LLM extractor -- the one place in this app that
replaces simulated raw_text with a genuine document-parsing layer, closing
the "Docling isn't wired to real PDFs yet" gap noted in README's Known Gaps.

Verified by hand against a real PDF (Docling's layout/OCR model, downloaded
once from Hugging Face Hub and cached locally) and a real plain-text file
before this module was written -- see prompts/CHANGELOG.md-style evidence in
the design doc's Document Intake section.
"""
from __future__ import annotations

from pathlib import Path

from docling.document_converter import DocumentConverter


class DocumentConversionError(Exception):
    """Raised when Docling fails to convert a document -- corrupt file,
    unsupported format, a failed/partial conversion status, or no text at
    all. Caught by the /documents/submit route and shown as a clear error,
    never a raw 500 -- the same "never crash on one bad record" principle
    used throughout this app (extraction exceptions, PO/GRN CSV rows)."""


def convert_document_to_text(file_path: str | Path) -> str:
    try:
        result = DocumentConverter().convert(str(file_path))
    except Exception as e:
        raise DocumentConversionError(f"Docling could not read this file: {e}") from e

    if result.status.value != "success":
        raise DocumentConversionError(f"Docling conversion did not succeed (status: {result.status.value}).")

    text = result.document.export_to_text()
    if not text.strip():
        raise DocumentConversionError("Docling returned no readable text from this file.")
    return text
