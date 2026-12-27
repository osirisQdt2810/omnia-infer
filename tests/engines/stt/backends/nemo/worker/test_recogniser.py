"""``NemoRecogniser`` against a fake ``torch``/``nemo``: the archive found, restored on the GPU
and warmed up; a whole clip at the widest window, its words timed."""

from __future__ import annotations

import numpy
import pytest

from omnia_infer.engines.stt.backends.nemo.worker.recogniser import NemoRecogniser
from omnia_infer.engines.stt.worker.transcription import RecognitionRequest
from tests.engines.stt.backends.nemo.worker.fakes import FakeNemo
from tests.engines.stt.recognisers import made

REQUEST = RecognitionRequest(language=None, initial_prompt="ignored", word_timestamps=True,
                             temperature=None, vad=True)


def test_the_archive_is_the_folder_s_only_one(tmp_path):
    recogniser = made(NemoRecogniser, tmp_path)
    for name, found in (("", "found 0"), ("m.nemo", ""), ("n.nemo", "found 2")):
        if name:
            (tmp_path / name).write_bytes(b"")
        if found:
            with pytest.raises(FileNotFoundError, match=f"expected one .nemo archive.*{found}"):
                recogniser.archive()
        else:
            assert recogniser.archive() == tmp_path / name


def test_it_restores_on_the_gpu_and_decodes_whole_at_the_widest_window(monkeypatch, tmp_path):
    (tmp_path / "m.nemo").write_bytes(b"")
    fake = FakeNemo(monkeypatch)
    recogniser = made(NemoRecogniser, tmp_path)
    recogniser.load()

    recognition = recogniser.recognise(numpy.zeros(32000, numpy.float32), REQUEST)

    assert fake.restored == [(str(tmp_path / "m.nemo"), "cuda")]
    assert recogniser.loaded and "live window [70, 1]" in recogniser.describe()
    (segment,) = recognition.segments
    assert segment.text == "how do i"
    assert [(w.word, w.start, w.end) for w in segment.words] == [("how", 0.1, 0.3),
                                                                ("do", 0.3, 0.5),
                                                                ("i", 0.5, 0.6)]
    assert fake.model.encoder.contexts[-1] == [70, 13]
    assert fake.model.transcribed[-1] == {"timestamps": True}


def test_it_streams_with_its_own_decoder_and_takes_no_prompt():
    assert NemoRecogniser.auto_streamer == "native" and not NemoRecogniser.accepts_prompt
