"""A fake reader and a fake page, for the OCR worker's tests (no engine packages needed)."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import pytest

from omnia_infer.engines.ocr.worker import reading
from omnia_infer.engines.ocr.worker.document import DocumentError, DocumentPage
from omnia_infer.engines.ocr.worker.layout.geometry import Box, TextLine, Word
from omnia_infer.engines.ocr.worker.readers.base import Reader


class FakeImage:
    size = (850, 1100)


class FakeReader(Reader):
    name = "fake"
    languages: ClassVar[tuple[str, ...]] = ("en",)

    def __init__(self) -> None:
        super().__init__(Path("."))
        self.done = False
        self.read_with: list[tuple[object, str]] = []

    @property
    def loaded(self) -> bool:
        return self.done

    def load(self) -> None:
        self.done = True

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
