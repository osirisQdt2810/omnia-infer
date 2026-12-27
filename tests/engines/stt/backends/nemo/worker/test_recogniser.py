"""``NemoRecogniser`` against a fake ``torch``/``nemo``: the archive found, restored on the GPU
and warmed up; a whole clip at the widest window, its words timed; built from the command line."""

from __future__ import annotations

import argparse

import numpy
import pytest

from omnia_infer.engines.stt.backends.nemo.worker.recogniser import NemoRecogniser
from omnia_infer.engines.stt.worker.transcription import RecognitionRequest
from tests.engines.stt.backends.nemo.worker.fakes import FakeNemo

REQUEST = RecognitionRequest(language=None, initial_prompt="ignored", word_timestamps=True,
                             temperature=None, vad=True)


def test_the_archive_is_the_folder_s_only_one_or_the_table_s(tmp_path):
    (tmp_path / "m.nemo").write_bytes(b"")
    assert NemoRecogniser(str(tmp_path)).archive() == str(tmp_path / "m.nemo")
    (tmp_path / "n.nemo").write_bytes(b"")
    with pytest.raises(SystemExit, match="expected one .nemo"):
        NemoRecogniser(str(tmp_path)).archive()
    named = NemoRecogniser(str(tmp_path), tables={"stt.nemo": {"file": "n.nemo"}})
    assert named.archive() == str(tmp_path / "n.nemo")


def test_it_restores_on_the_gpu_and_decodes_whole_at_the_widest_window(monkeypatch, tmp_path):
    (tmp_path / "m.nemo").write_bytes(b"")
    fake = FakeNemo(monkeypatch)
    recogniser = NemoRecogniser(str(tmp_path))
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


def test_it_is_built_from_the_command_line():
    namespace = argparse.Namespace(model_dir="/w", device="cuda", additional_config=(
        '{"stt.nemo": {"stream_context": [70, 6]}}'))
    recogniser = NemoRecogniser.from_args(namespace)
    assert recogniser.stream_context == (70, 6) and recogniser.device == "cuda"
    assert NemoRecogniser.auto_streamer == "native" and not NemoRecogniser.accepts_prompt
