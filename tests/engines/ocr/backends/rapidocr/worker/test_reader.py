"""``MachineReader``: ``auto`` and ``native`` take the platform's own reader where it runs,
``model`` (or no such reader) the model; a ``native`` it cannot have says so."""

from __future__ import annotations

from pathlib import Path

import pytest

from omnia_infer.engines.ocr.backends.rapidocr.worker.apple.reader import AppleVisionReader
from omnia_infer.engines.ocr.backends.rapidocr.worker.ppocr.reader import RapidOcrReader
from omnia_infer.engines.ocr.backends.rapidocr.worker.reader import MachineReader, ReaderSettings


def _made(monkeypatch, choice: str, native_runs: bool) -> MachineReader:
    monkeypatch.setattr(AppleVisionReader, "available", staticmethod(lambda: native_runs))
    return MachineReader("pp-ocrv6-small", Path("/w"), ReaderSettings(choice))


@pytest.mark.parametrize("choice, native_runs, expected", [
    ("auto", True, AppleVisionReader), ("native", True, AppleVisionReader),
    ("model", True, RapidOcrReader), ("auto", False, RapidOcrReader),
    ("model", False, RapidOcrReader),
])
def test_the_choice(monkeypatch, capsys, choice, native_runs, expected):
    made = _made(monkeypatch, choice, native_runs)
    assert type(made.reader) is expected and made.reader.model_dir == Path("/w")
    assert capsys.readouterr().err == ""


def test_native_where_none_runs_says_so_and_reads_with_the_model(monkeypatch, capsys):
    assert isinstance(_made(monkeypatch, "native", False).reader, RapidOcrReader)
    assert "no native reader runs here" in capsys.readouterr().err


@pytest.mark.parametrize("native_runs, name, languages", [
    (True, "apple_vision", ("en", "vi")), (False, "rapidocr", ("en",))])
def test_it_answers_as_the_one_it_picked(monkeypatch, native_runs, name, languages):
    made = _made(monkeypatch, "auto", native_runs)
    assert (made.name, made.languages, made.describe()) == (name, languages, name)

    asked = []
    for method in ("load", "read"):
        monkeypatch.setattr(made.reader, method, lambda *said, m=method: asked.append((m, said)))
    assert made.loaded is made.reader.loaded is False
    made.load()
    made.read("a page", "en")
    assert asked == [("load", ()), ("read", ("a page", "en"))]
