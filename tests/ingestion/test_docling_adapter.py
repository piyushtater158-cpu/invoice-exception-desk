"""Tests for docling_adapter.py -- the real Docling integration that converts
an uploaded document into plain text (plus a real confidence signal) for the
LLM extractor. Written before the implementation (TDD).

Most tests mock the converter (via docling_adapter._get_converter, patched at
module scope -- docling itself is imported lazily inside _build_converter, so
there is no top-level DocumentConverter attribute to patch anymore) so the
suite stays fast. Two real integration tests exercise genuine Docling
conversion: a plain-text file (SimplePipeline, no OCR) and a real invoice
image (RapidOCR onnxruntime). The image path is the regression for the
torch 2.16 / legacy-.pth OCR load failure.
"""
import sys

import pytest

from ingestion import docling_adapter
from ingestion.docling_adapter import DocumentConversionError, _clean_confidence_score, convert_document


def test_clean_confidence_score_passes_none_through():
    assert _clean_confidence_score(None) is None


def test_clean_confidence_score_turns_nan_into_none():
    assert _clean_confidence_score(float("nan")) is None


def test_clean_confidence_score_clamps_to_zero_one():
    assert _clean_confidence_score(1.5) == 1.0
    assert _clean_confidence_score(-0.1) == 0.0


class _FakeDoc:
    def __init__(self, text):
        self._text = text

    def export_to_text(self, **kwargs):
        return self._text


class _FakeStatus:
    def __init__(self, value):
        self.value = value


class _FakeConfidence:
    def __init__(self, low_score=float("nan"), mean_score=float("nan")):
        self.low_score = low_score
        self.mean_score = mean_score


class _FakeResult:
    def __init__(self, status_value, text, confidence=None, pages=None):
        self.status = _FakeStatus(status_value)
        self.document = _FakeDoc(text)
        self.confidence = confidence if confidence is not None else _FakeConfidence()
        self.pages = pages if pages is not None else [object()]


class _FakeConverter:
    def __init__(self, status_value="success", text="hello", raise_error=None, confidence=None, pages=None):
        self._status_value = status_value
        self._text = text
        self._raise_error = raise_error
        self._confidence = confidence
        self._pages = pages

    def convert(self, path):
        if self._raise_error is not None:
            raise self._raise_error
        return _FakeResult(self._status_value, self._text, confidence=self._confidence, pages=self._pages)


@pytest.fixture(autouse=True)
def _reset_converter_cache(monkeypatch):
    # _CONVERTER is module-level and lazily built -- reset between tests so
    # one test's fake converter can't leak into the next.
    monkeypatch.setattr(docling_adapter, "_CONVERTER", None)


def test_convert_document_returns_real_docling_output(monkeypatch):
    monkeypatch.setattr(docling_adapter, "_get_converter", lambda: _FakeConverter(text="PO Number: PO-1"))
    result = convert_document("whatever.pdf")
    assert result.text == "PO Number: PO-1"
    assert result.toolkit
    assert result.toolkit["text"]["plain"] == "PO Number: PO-1"


def test_convert_document_accepts_partial_success_when_text_was_recovered(monkeypatch):
    monkeypatch.setattr(
        docling_adapter,
        "_get_converter",
        lambda: _FakeConverter(status_value="partial_success", text="PO Number: PO-1", confidence=_FakeConfidence(0.8, 0.9)),
    )
    result = convert_document("whatever.pdf")
    assert result.text == "PO Number: PO-1"


def test_convert_document_raises_on_failure_status(monkeypatch):
    monkeypatch.setattr(docling_adapter, "_get_converter", lambda: _FakeConverter(status_value="failure"))
    with pytest.raises(DocumentConversionError):
        convert_document("whatever.pdf")


def test_convert_document_wraps_a_toolkit_failure(monkeypatch):
    monkeypatch.setattr(docling_adapter, "_get_converter", lambda: _FakeConverter())

    def broken_toolkit(*args, **kwargs):
        raise RuntimeError("bad table")

    monkeypatch.setattr(docling_adapter, "build_toolkit", broken_toolkit)
    with pytest.raises(DocumentConversionError, match="bad table"):
        convert_document("whatever.pdf")


def test_convert_document_raises_when_docling_itself_raises(monkeypatch):
    monkeypatch.setattr(docling_adapter, "_get_converter", lambda: _FakeConverter(raise_error=RuntimeError("corrupt file")))
    with pytest.raises(DocumentConversionError):
        convert_document("whatever.pdf")


def test_convert_document_raises_on_blank_output(monkeypatch):
    monkeypatch.setattr(docling_adapter, "_get_converter", lambda: _FakeConverter(text="   "))
    with pytest.raises(DocumentConversionError):
        convert_document("whatever.pdf")


def test_confidence_comes_from_doclings_low_score_not_mean_score(monkeypatch):
    # Pins the low_score decision (match.py-style asymmetry: a false "ready"
    # is worse than a false "unverified") -- a regression here would mean
    # someone quietly swapped it for the friendlier-looking mean.
    fake_confidence = _FakeConfidence(low_score=0.42, mean_score=0.88)
    monkeypatch.setattr(
        docling_adapter, "_get_converter", lambda: _FakeConverter(text="a sufficiently long recovered text body", confidence=fake_confidence)
    )
    result = convert_document("whatever.pdf")
    assert result.confidence == pytest.approx(0.42)
    assert result.mean_confidence == pytest.approx(0.88)


def test_nan_confidence_is_reported_as_unmeasured_not_as_zero_and_not_as_ready(monkeypatch):
    # Docling's SimplePipeline (DOCX/TXT/HTML/...) never populates
    # ConfidenceReport -- both sub-scores are NaN. Must come back as None,
    # the explicit "unmeasured" signal, never silently coerced to 0.0.
    fake_confidence = _FakeConfidence(low_score=float("nan"), mean_score=float("nan"))
    monkeypatch.setattr(
        docling_adapter, "_get_converter", lambda: _FakeConverter(text="x", confidence=fake_confidence)
    )
    result = convert_document("whatever.docx")
    assert result.confidence is None
    assert result.mean_confidence is None
    assert result.grade == "unspecified"


def test_none_confidence_attribute_is_reported_as_unmeasured(monkeypatch):
    """Distinct from the NaN case above: here Docling's report object has no
    low_score/mean_score value at all (None, not NaN) -- a different shape
    the SimplePipeline path can also return. Must still come back None."""
    fake_confidence = _FakeConfidence(low_score=None, mean_score=None)
    monkeypatch.setattr(
        docling_adapter, "_get_converter", lambda: _FakeConverter(text="x", confidence=fake_confidence)
    )
    result = convert_document("whatever.docx")
    assert result.confidence is None
    assert result.mean_confidence is None


def test_confidence_is_clamped_to_zero_one(monkeypatch):
    fake_confidence = _FakeConfidence(low_score=1.5, mean_score=-0.1)
    monkeypatch.setattr(
        docling_adapter, "_get_converter", lambda: _FakeConverter(text="a sufficiently long recovered text body", confidence=fake_confidence)
    )
    result = convert_document("whatever.pdf")
    assert result.confidence == 1.0
    assert result.mean_confidence == 0.0


def test_grade_matches_doclings_own_poor_fair_good_excellent_boundaries(monkeypatch):
    for score, expected_grade in [(0.2, "poor"), (0.6, "fair"), (0.85, "good"), (0.95, "excellent")]:
        fake_confidence = _FakeConfidence(low_score=score, mean_score=score)
        monkeypatch.setattr(
            docling_adapter, "_get_converter", lambda fc=fake_confidence: _FakeConverter(text="a sufficiently long recovered text body", confidence=fc)
        )
        result = convert_document("whatever.pdf")
        assert result.grade == expected_grade, f"score={score}"


def test_short_recovered_text_caps_confidence_to_zero_even_with_high_ocr_score(monkeypatch):
    # Real-world finding (verified by hand against an actual sparse scan
    # PDF): Docling's ConfidenceReport measures how clearly what it found
    # was read, never how much was found. A 3-character scan OCR'd with
    # high recognition confidence must still never pass the routing gate --
    # there's nothing to extract real fields from.
    fake_confidence = _FakeConfidence(low_score=0.87, mean_score=0.93)
    monkeypatch.setattr(
        docling_adapter, "_get_converter", lambda: _FakeConverter(text="PO?", confidence=fake_confidence)
    )
    result = convert_document("sparse.pdf")
    assert result.confidence == 0.0
    assert result.mean_confidence == 0.0
    assert result.grade == "poor"


def test_short_recovered_text_with_unmeasured_confidence_stays_none_not_zero(monkeypatch):
    # The two "insufficient" signals are distinct and must stay that way:
    # short text + a real (if low) Docling score -> 0.0 ("measured, and it's
    # bad"). Short text + no Docling score at all (SimplePipeline format)
    # -> still None ("unmeasured"), so confidence_unavailable routing still
    # fires instead of a merely-low-confidence one.
    fake_confidence = _FakeConfidence(low_score=float("nan"), mean_score=float("nan"))
    monkeypatch.setattr(
        docling_adapter, "_get_converter", lambda: _FakeConverter(text="hi", confidence=fake_confidence)
    )
    result = convert_document("sparse.txt")
    assert result.confidence is None
    assert result.mean_confidence is None


def test_converter_is_built_once_and_reused_across_calls(monkeypatch):
    build_calls = {"count": 0}

    def _counting_build():
        build_calls["count"] += 1
        return _FakeConverter(text="hi")

    monkeypatch.setattr(docling_adapter, "_build_converter", _counting_build)
    convert_document("one.pdf")
    convert_document("two.pdf")
    assert build_calls["count"] == 1


def test_importing_docling_adapter_does_not_import_docling():
    # The lazy-import requirement: `import docling_adapter` alone must not
    # pull in docling (and transitively torch). Run in a subprocess so a
    # prior test's real-docling import elsewhere in the suite can't make
    # this pass by accident.
    import subprocess

    code = "import sys; import ingestion.docling_adapter; print('docling' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=".")
    assert out.stdout.strip() == "False", out.stderr


def test_convert_document_real_docling_on_a_real_text_file(tmp_path):
    # Genuine integration test, no mocking -- verified by hand this session
    # that Docling also really converts a real PDF (OCR model download, slow
    # on first run); this one stays in the regular suite since the plain-text
    # backend needs no model download and runs fast. A .txt file goes through
    # Docling's SimplePipeline, which never populates ConfidenceReport -- this
    # is the live proof of the "unmeasured" branch, backed by real Docling,
    # not a fake.
    sample = tmp_path / "sample_po.txt"
    sample.write_text("PURCHASE ORDER\nPO Number: PO-REAL-01\nVendor: Real Docling Test\n", encoding="utf-8")
    result = convert_document(sample)
    assert "PO-REAL-01" in result.text
    assert "Real Docling Test" in result.text
    assert result.confidence is None
    assert result.grade == "unspecified"


def test_ocr_backend_is_pinned_to_onnxruntime():
    # Torch RapidOCR weights fail to load on torch 2.16. The adapter must
    # keep an explicit onnxruntime pin rather than "auto" or "torch".
    import inspect

    source = inspect.getsource(docling_adapter._build_converter)
    assert 'backend="onnxruntime"' in source
    assert 'backend="torch"' not in source


def test_convert_document_real_docling_on_a_real_invoice_image():
    # Genuine OCR integration: IN1.png is the upload that previously died
    # with torch.load weights_only / non-zipfile. Recovered text must include
    # a labeled invoice number, and image conversion must report a numeric
    # Docling confidence rather than SimplePipeline's unmeasured None.
    from paths import REAL_SAMPLES_DIR

    result = convert_document(REAL_SAMPLES_DIR / "IN1.png")
    assert "GALT-009" in result.text.replace(" ", "")
    assert result.confidence is not None
    assert 0.0 <= result.confidence <= 1.0
    assert result.grade != "unspecified"
    assert result.toolkit
    assert "Fountainhead" in (result.toolkit.get("text") or {}).get("plain", "")
    assert result.toolkit.get("tables")
