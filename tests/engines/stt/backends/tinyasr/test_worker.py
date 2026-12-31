"""``TinyAsrRecogniser`` against a fake ``omnia_infer_tinyasr``: the files it is given, and what is
made of what it hears."""

from __future__ import annotations

import gzip
import os
import sys
import types

import numpy
import pytest

from omnia_infer.engines.stt.backends.tinyasr.worker.recogniser import TinyAsrRecogniser
from omnia_infer.engines.stt.worker.base import Recognition
from omnia_infer.engines.stt.worker.transcription import RecognitionRequest
from omnia_infer.engines.worker.server import RequestError
from tests.engines.stt.recognisers import made

ASR, VAD = "en-es-it-pt.tzf.gz", "silero_vad.onnx.gz"


class _FakeModel:
    """``omnia_infer_tinyasr.Recogniser``: hears ``pieces``, and only its own languages."""

    languages = ["en", "es"]
    pieces: list = []

    def __init__(self, asr: bytes, vad: bytes, threads: int) -> None:
        self.files, self.threads = (asr, vad), threads
        self.asked: list[tuple] = []

    def transcribe(self, samples: bytes, language: str, context: str) -> list:
        if language not in self.languages:
            raise ValueError("the library's own words")
        self.asked.append((numpy.frombuffer(samples, "<f4").tolist(), language, context))
        return self.pieces


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "omnia_infer_tinyasr",
                        types.SimpleNamespace(Recogniser=_FakeModel))
    (tmp_path / ASR).write_bytes(gzip.compress(b"model"))
    (tmp_path / VAD).write_bytes(gzip.compress(b"vad"))
    return tmp_path


def _loaded(folder, **options) -> TinyAsrRecogniser:
    recogniser = made(TinyAsrRecogniser, folder, **options)
    recogniser.load()
    return recogniser


def test_it_loads_the_model_s_two_files_unpacked(folder):
    recogniser = _loaded(folder, cpu_threads=2)

    assert (recogniser._model.files, recogniser._model.threads) == ((b"model", b"vad"), 2)
    assert recogniser.describe() == "cpu, en, es, 2 threads"
    assert made(TinyAsrRecogniser).threads == max(1, min(4, os.cpu_count() or 1))


@pytest.mark.parametrize("name, there", [(ASR, 0), ("another.tzf.gz", 2)])
def test_a_folder_without_its_one_model_says_so(folder, name, there):
    (folder / name).unlink() if there == 0 else (folder / name).write_bytes(b"")

    with pytest.raises(FileNotFoundError, match=rf"one \*\.tzf\.gz, not {there}"):
        _loaded(folder)


def test_each_piece_is_a_segment_of_words_with_times_and_no_confidence(folder, monkeypatch):
    monkeypatch.setattr(_FakeModel, "pieces", [
        [("Good", 0.5, 0.75, False), ("morning.", 0.75, 1.5, False)], [],
        [("你", 2.0, 2.25, False), ("好", 2.25, 2.5, True)]])

    found = _loaded(folder).recognise(numpy.zeros(4, numpy.float32), RecognitionRequest())

    assert [(s.text, s.start, s.end, s.avg_logprob) for s in found.segments] == [
        ("Good morning.", 0.5, 1.5, None), ("你好", 2.0, 2.5, None)]
    assert [w.word for w in found.segments[0].words] == [" Good", " morning."]
    assert found.text == "Good morning. 你好"


def test_silence_is_an_empty_transcript(folder):
    assert _loaded(folder).recognise(numpy.zeros(4, numpy.float32), RecognitionRequest()) == \
        Recognition((), "en")


@pytest.mark.parametrize("asked, heard_in", [(None, "en"), ("es", "es")])
def test_a_request_s_language_or_the_model_s_first_and_its_prompt(folder, asked, heard_in):
    recogniser = _loaded(folder)
    assert recogniser.accepts_prompt

    found = recogniser.recognise([0.5, -0.5], RecognitionRequest(language=asked,
                                                                 initial_prompt="ubiquitous"))

    assert recogniser._model.asked == [([0.5, -0.5], heard_in, "ubiquitous")]
    assert found.language == heard_in


def test_a_language_it_does_not_hear_is_the_request_s_error(folder):
    with pytest.raises(RequestError, match="this model hears en, es, not 'vi'"):
        _loaded(folder).recognise([0.0], RecognitionRequest(language="vi"))
