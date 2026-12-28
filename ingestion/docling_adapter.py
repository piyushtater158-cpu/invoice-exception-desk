"""Real Docling integration: converts an uploaded document (PDF, DOCX, image,
etc.) into plain text for the LLM extractor -- the one place in this app that
replaces simulated raw_text with a genuine document-parsing layer, closing
the "Docling isn't wired to real PDFs yet" gap noted in README's Known Gaps.

Verified by hand against a real PDF (Docling's layout/OCR model, downloaded
once from Hugging Face Hub and cached locally) and a real plain-text file
before this module was written -- see prompts/CHANGELOG.md-style evidence in
the design doc's Document Intake section.

Docling itself (and its OCR/layout torch dependency) is imported lazily,
inside _build_converter(), not at module scope. `import docling_adapter`
stays cheap -- this keeps `import app` from hard-requiring torch, which
matters for fast local test runs and for a lean baseline before a container
ever touches a real file. OCR itself runs on RapidOCR's onnxruntime backend:
the torch RapidOCR checkpoints are legacy pickle files that torch 2.16
refuses to load with weights_only=True.

Confidence: Docling's ConfidenceReport (result.confidence) is a document/page
-level quality signal (OCR + layout + parse + table sub-scores), never a
per-field one -- there is no mapping from a score back to "this is the amount
field" anywhere in Docling's model. Real per-field confidence would need
value-to-cell provenance that neither Docling's extractor nor this app's LLM
call produces. So convert_document() reports one honest document-level
number, not a fabricated per-field dict. Non-PDF/image formats (DOCX, TXT,
HTML, ...) run through Docling's SimplePipeline, which populates no
confidence at all -- that case comes back as confidence=None ("unmeasured"),
explicitly, never silently coerced to 0 or to "trust it".
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

from ingestion.toolkit_output import build_toolkit

_CONVERTER = None  # built once, lazily -- see _get_converter()


@dataclass(frozen=True)
class ConvertedDocument:
    """Result of a real Docling conversion.

    confidence/mean_confidence are Docling's own document-level
    ConfidenceReport.low_score / .mean_score, clamped to [0, 1] -- or None
    when Docling reported nothing for this format (SimplePipeline formats:
    DOCX, TXT, HTML, ...; see module docstring). grade mirrors Docling's own
    QualityGrade name ("poor"/"fair"/"good"/"excellent"/"unspecified").
    """

    text: str
    confidence: float | None
    mean_confidence: float | None
    grade: str
    toolkit: dict = field(default_factory=dict)


MIN_RECOVERED_TEXT_CHARS = 20
# Docling's ConfidenceReport measures how CLEARLY what it found was read --
# OCR/layout/parse quality -- never how much was found. Verified by hand:
# a 3-character sparse scan ("PO?") scored low_score=0.87 ("good") because
# OCR read those 3 characters with high recognition confidence -- there's
# simply nothing in Docling's model that represents "not enough content
# exists to extract real fields from." Below this floor, confidence is
# capped to 0.0 (not None -- Docling DID measure something, it's just
# insufficient) so a short-but-clearly-read scan can never slip past the
# 0.5 routing gate on a technicality.


class DocumentConversionError(Exception):
    """Raised when Docling fails to convert a document -- corrupt file,
    unsupported format, a failed/partial conversion status, or no text at
    all. Caught by the /documents/submit route and shown as a clear error,
    never a raw 500 -- the same "never crash on one bad record" principle
    used throughout this app (extraction exceptions, PO/GRN CSV rows)."""


def _build_converter():
    """Constructs the real DocumentConverter. Imported here, not at module
    scope, so docling/torch are only ever loaded on first actual use."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
    from docling.document_converter import DocumentConverter, ImageFormatOption, PdfFormatOption

    # Pin the OCR engine and backend explicitly rather than relying on
    # docling's "auto" engine selection, which silently falls through to
    # no-OCR-at-all if nothing on the auto-detection list resolves (see
    # auto_ocr_model.py) -- a document that looks converted but was never
    # actually OCR'd is exactly the kind of silent failure this app's
    # confidence gate exists to catch. onnxruntime is RapidOCR/Docling's
    # default engine and loads ONNX weights; the torch backend's published
    # .pth files fail on torch 2.16 (legacy pickle + weights_only=True).
    pdf_opts = PdfPipelineOptions(
        do_ocr=True,
        do_table_structure=True,  # invoices/POs/GRNs are tabular by nature
        generate_page_images=False,
        ocr_options=RapidOcrOptions(backend="onnxruntime"),
    )
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_opts),
            # Docling's own deprecation warning: PdfFormatOption's default
            # backend for IMAGE is being phased out in favor of
            # ImageFormatOption's dedicated ImageDocumentBackend.
            InputFormat.IMAGE: ImageFormatOption(pipeline_options=pdf_opts),
        }
    )


def _get_converter():
    """Returns the shared converter, building it once. Docling's layout/OCR
    models are expensive to initialize -- re-building per call (as an
    earlier version of this module did) re-loads them on every upload."""
    global _CONVERTER
    if _CONVERTER is None:
        _CONVERTER = _build_converter()
    return _CONVERTER


def _score_to_grade(score: float | None) -> str:
    """Mirrors docling's own PageConfidenceScores._score_to_grade boundaries
    (base_models.py) so this app's label always matches Docling's own
    judgment of the same number, rather than inventing separate thresholds."""
    if score is None or math.isnan(score):
        return "unspecified"
    if score < 0.5:
        return "poor"
    if score < 0.8:
        return "fair"
    if score < 0.9:
        return "good"
    return "excellent"


def _clean_confidence_score(raw: float | None) -> float | None:
    """NaN and None both mean "Docling measured nothing for this format" (see
    module docstring) and both become None -- never coerced to 0.0 ("fail")
    or 1.0 ("trust it"); callers must branch on confidence is None. A real
    number is clamped to [0, 1]."""
    if raw is None:
        return None
    value = float(raw)
    if math.isnan(value):
        return None
    return min(1.0, max(0.0, value))


def convert_document(file_path: str | Path) -> ConvertedDocument:
    try:
        result = _get_converter().convert(str(file_path))
    except Exception as e:
        raise DocumentConversionError(f"Docling could not read this file: {e}") from e

    status = result.status.value
    if status not in {"success", "partial_success"}:
        raise DocumentConversionError(f"Docling conversion did not succeed (status: {status}).")

    report = getattr(result, "confidence", None)
    low_raw = getattr(report, "low_score", None) if report is not None else None
    mean_raw = getattr(report, "mean_score", None) if report is not None else None

    confidence = _clean_confidence_score(low_raw)
    mean_confidence = _clean_confidence_score(mean_raw)
    grade = _score_to_grade(confidence)

    try:
        toolkit = build_toolkit(
            result.document,
            filename=Path(file_path).name,
            report=report,
            low=confidence,
            mean=mean_confidence,
            grade=grade,
        )
    except Exception as e:
        raise DocumentConversionError(f"Docling could not read this file: {e}") from e
    text = (toolkit.get("text") or {}).get("plain") or ""
    if not text.strip():
        raise DocumentConversionError("Docling returned no readable text from this file.")

    if len(text.strip()) < MIN_RECOVERED_TEXT_CHARS:
        # See MIN_RECOVERED_TEXT_CHARS docstring above -- a high OCR-quality
        # score on too little recovered text must never read as trustworthy.
        confidence = 0.0 if confidence is not None else None
        mean_confidence = 0.0 if mean_confidence is not None else None
        grade = _score_to_grade(confidence)
        toolkit["confidence"] = {
            **(toolkit.get("confidence") or {}),
            "low": confidence,
            "mean": mean_confidence,
            "grade": grade,
        }

    return ConvertedDocument(
        text=text,
        confidence=confidence,
        mean_confidence=mean_confidence,
        grade=grade,
        toolkit=toolkit,
    )
