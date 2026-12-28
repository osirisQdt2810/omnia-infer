"""A fake reader and a fake page, for the OCR worker's tests (no engine packages needed)."""

from __future__ import annotations

from pathlib import Path

import pytest

from omnia_infer.engines.ocr.worker import reading
from omnia_infer.engines.ocr.worker.base import PageReader
from omnia_infer.engines.ocr.worker.document import DocumentError, DocumentPage
from omnia_infer.engines.ocr.worker.layout.geometry import Box, TextLine, Word


class FakeImage:
    size = (850, 1100)


class FakeReader(PageReader):
    name = "fake"
    loaded = True

    def __init__(self) -> None:
        super().__init__("pp-ocrv6-small", Path("."))
        self.read_with: list[tuple[object, str]] = []

    def load(self) -> None: ...

    def read(self, image, language):
        self.read_with.append((image, language))
        box = Box(10, 20, 60, 40)
        return (TextLine((Word("Hello", box, 0.98),), box, 0.98),)


@pytest.fixture
def opened(monkeypatch):
    """``DocumentPage.open`` without Pillow: the arguments it was given, and a fake page."""
    calls = []

    def fake_open(data, page=0, dpi=200):
        calls.append((data, page, dpi))
        if data == b"bad":
            raise DocumentError("not an image this worker reads")
        return DocumentPage(FakeImage(), page, 3, dpi)

    monkeypatch.setattr(reading.DocumentPage, "open", staticmethod(fake_open))
    return calls


@pytest.fixture
def fake_reader() -> FakeReader:
    return FakeReader()
