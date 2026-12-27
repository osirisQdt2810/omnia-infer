"""``ReaderSelector``: ``auto`` and ``native`` take the platform's native reader where it runs,
``model`` (or no native reader) the model; a ``native`` it cannot have says so."""

from __future__ import annotations

from pathlib import Path

import pytest

from omnia_infer.engines.ocr.worker.readers.apple.backend import AppleVisionReader
from omnia_infer.engines.ocr.worker.readers.base import CHOICES, READERS, ReaderSelector
from omnia_infer.engines.ocr.worker.readers.ppocr.backend import RapidOcrReader


def test_every_reader_is_registered_by_its_name():
    assert {"apple_vision": AppleVisionReader, "rapidocr": RapidOcrReader} == READERS
    assert [cls.native for cls in (AppleVisionReader, RapidOcrReader)] == [True, False]
    assert CHOICES == ("auto", "native", "model")


@pytest.mark.parametrize("choice, native_runs, expected", [
    ("auto", True, AppleVisionReader), ("native", True, AppleVisionReader),
    ("model", True, RapidOcrReader), ("auto", False, RapidOcrReader),
    ("model", False, RapidOcrReader),
])
def test_the_choice(monkeypatch, choice, native_runs, expected):
    monkeypatch.setattr(AppleVisionReader, "available", classmethod(lambda cls: native_runs))
    reader = ReaderSelector(choice, Path("/w")).select()
    assert type(reader) is expected and reader.model_dir == Path("/w")


def test_native_where_none_runs_says_so_and_reads_with_the_model(monkeypatch, capsys):
    monkeypatch.setattr(AppleVisionReader, "available", classmethod(lambda cls: False))
    assert isinstance(ReaderSelector("native", Path("/w")).select(), RapidOcrReader)
    assert "no native reader runs here" in capsys.readouterr().err
