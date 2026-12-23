"""Tests for docling_adapter.py -- the real Docling integration that converts
an uploaded document into plain text for the LLM extractor. Written before
the implementation (TDD).

Most tests mock docling.document_converter.DocumentConverter so the suite
stays fast; one real integration test exercises genuine Docling conversion
against a real plain-text file (fast backend, no OCR model download needed --
the PDF/OCR path was independently verified by hand this session and is slow
on a cold cache, so it stays out of the regular suite).
"""
from pathlib import Path

import pytest

import docling_adapter
from docling_adapter import DocumentConversionError, convert_document_to_text


class _FakeDoc:
    def __init__(self, text):
        self._text = text

    def export_to_text(self):
        return self._text


class _FakeStatus:
    def __init__(self, value):
        self.value = value


class _FakeResult:
    def __init__(self, status_value, text):
        self.status = _FakeStatus(status_value)
        self.document = _FakeDoc(text)


class _FakeConverter:
    def __init__(self, status_value="success", text="hello", raise_error=None):
        self._status_value = status_value
        self._text = text
        self._raise_error = raise_error

    def convert(self, path):
        if self._raise_error is not None:
            raise self._raise_error
        return _FakeResult(self._status_value, self._text)


def test_convert_document_to_text_returns_real_docling_output(monkeypatch):
    monkeypatch.setattr(docling_adapter, "DocumentConverter", lambda: _FakeConverter(text="PO Number: PO-1"))
    assert convert_document_to_text("whatever.pdf") == "PO Number: PO-1"


def test_convert_document_to_text_raises_on_failure_status(monkeypatch):
    monkeypatch.setattr(docling_adapter, "DocumentConverter", lambda: _FakeConverter(status_value="failure"))
    with pytest.raises(DocumentConversionError):
        convert_document_to_text("whatever.pdf")


def test_convert_document_to_text_raises_when_docling_itself_raises(monkeypatch):
    monkeypatch.setattr(docling_adapter, "DocumentConverter", lambda: _FakeConverter(raise_error=RuntimeError("corrupt file")))
    with pytest.raises(DocumentConversionError):
        convert_document_to_text("whatever.pdf")


def test_convert_document_to_text_raises_on_blank_output(monkeypatch):
    monkeypatch.setattr(docling_adapter, "DocumentConverter", lambda: _FakeConverter(text="   "))
    with pytest.raises(DocumentConversionError):
        convert_document_to_text("whatever.pdf")


def test_convert_document_to_text_real_docling_on_a_real_text_file(tmp_path):
    # Genuine integration test, no mocking -- verified by hand this session
    # that Docling also really converts a real PDF (OCR model download, slow
    # on first run); this one stays in the regular suite since the plain-text
    # backend needs no model download and runs fast.
    sample = tmp_path / "sample_po.txt"
    sample.write_text("PURCHASE ORDER\nPO Number: PO-REAL-01\nVendor: Real Docling Test\n", encoding="utf-8")
    text = convert_document_to_text(sample)
    assert "PO-REAL-01" in text
    assert "Real Docling Test" in text
