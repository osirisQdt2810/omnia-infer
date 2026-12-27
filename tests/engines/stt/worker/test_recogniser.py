"""The ``Recogniser`` ABC: its registry, its default decoder and its own ``additional_config``
table (each backend reads only ``stt.<name>`` and warns about keys it does not know)."""

from __future__ import annotations

import pytest

from omnia_infer.engines.stt.worker.audio import PcmDecoder
from omnia_infer.engines.stt.worker.recogniser import (
    RECOGNISERS,
    Recogniser,
    Recognition,
    register_recogniser,
)


class _Probe(Recogniser):
    name = "probe"
    table_keys = frozenset({"chunk_seconds"})

    @classmethod
    def from_args(cls, namespace):
        return cls(namespace.model_dir, cls.tables_from(namespace))

    @property
    def loaded(self):
        return True

    def load(self):
        pass

    def describe(self):
        return "probe"

    def recognise(self, samples, request):
        return Recognition((), None)


def test_every_whisper_engine_has_a_recogniser():
    assert {"faster_whisper", "mlx_whisper"} <= set(RECOGNISERS)
    assert all(cls.name == name for name, cls in RECOGNISERS.items())


def test_a_name_is_taken_once(monkeypatch):
    monkeypatch.setattr("omnia_infer.engines.stt.worker.recogniser.RECOGNISERS", {})
    from omnia_infer.engines.stt.worker import recogniser as base

    first = type("First", (_Probe,), {})
    register_recogniser("x")(first)
    register_recogniser("x")(first)  # the same class again is fine
    assert {"x": first} == base.RECOGNISERS and first.name == "x"
    with pytest.raises(ValueError, match="already registered"):
        register_recogniser("x")(type("Second", (_Probe,), {}))


def test_it_reads_only_its_own_table_and_warns_about_unknown_keys(capsys):
    recogniser = _Probe("/m", {"stt.probe": {"chunk_seconds": 30, "typo": 1},
                               "stt.other": {"anything": True}})

    assert recogniser.own_table() == {"chunk_seconds": 30}
    assert "unknown additional_config keys ignored: typo" in capsys.readouterr().err


def test_no_table_is_an_empty_one_and_a_non_table_is_ignored(capsys):
    assert _Probe("/m").own_table() == {}
    assert _Probe("/m", {"stt.probe": [1]}).own_table() == {}
    assert "is not a table" in capsys.readouterr().err


def test_audio_is_decoded_by_pyav_unless_a_backend_says_otherwise(monkeypatch):
    monkeypatch.setattr(PcmDecoder, "decode", staticmethod(lambda audio: ("pcm", audio)))
    assert _Probe("/m").decode(b"wav") == ("pcm", b"wav")


def test_a_backend_scores_only_when_it_says_it_can():
    from omnia_infer.engines.stt.worker.transcription import RequestError, ScoringRequest

    assert {name for name, cls in RECOGNISERS.items() if cls.scores} == {
        "faster_whisper", "mlx_whisper", "wav2vec2_onnx"}
    with pytest.raises(RequestError, match="cannot score"):
        _Probe("/m").score([0.0], ScoringRequest(("a",), "en"))
    with pytest.raises(RequestError, match="cannot score phonemes"):
        _Probe("/m").score_sounds([0.0], ScoringRequest(("a",), "en", (("a",),)))
