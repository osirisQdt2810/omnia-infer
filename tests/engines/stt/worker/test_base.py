"""``Recogniser``: what every engine's has, and which engines do more."""

from __future__ import annotations

import pytest

from omnia_infer.engines.registry import ENGINES
from omnia_infer.engines.stt.worker.audio import PcmDecoder
from omnia_infer.engines.stt.worker.base import Recogniser, SpeechSettings
from omnia_infer.engines.worker.run import worker_class
from omnia_infer.engines.worker.server import RequestError
from omnia_infer.library.catalog.models import ModelCatalog
from tests.engines.stt.recognisers import FakeRecogniser

ENGINES_OF_SPEECH = {name: engine for name, engine in ENGINES.items()
                     if engine.kind.value == "stt"}


@pytest.mark.parametrize("name", sorted(ENGINES_OF_SPEECH))
def test_every_speech_engine_s_worker_is_a_recogniser_with_nothing_left_abstract(name):
    cls = worker_class(ENGINES_OF_SPEECH[name].worker_path())
    assert issubclass(cls, Recogniser) and not cls.__abstractmethods__
    assert issubclass(cls.Settings, SpeechSettings)


def test_an_engine_scores_exactly_where_the_catalog_says_its_models_do():
    said = {variant.engine for spec in ModelCatalog().models() for variant in spec.variants
            if "score" in spec.capabilities and spec.kind.value == "stt"}
    can = {name for name, engine in ENGINES_OF_SPEECH.items()
           if worker_class(engine.worker_path()).scores}
    assert can and can == said


@pytest.mark.parametrize("model_id, forced, asked, spoken", [
    ("whisper-small", "", "vi", "vi"), ("whisper-small", "", "", None),
    ("whisper-small.en", "", "fr", "en"), ("distil-whisper-large-v3", "en", "fr", "en")])
def test_a_model_of_one_language_speaks_it_whatever_is_asked(model_id, forced, asked, spoken):
    assert FakeRecogniser(model_id, language=forced).language_for(asked) == spoken


def test_audio_is_decoded_by_pyav_unless_an_engine_says_otherwise(monkeypatch):
    monkeypatch.setattr(PcmDecoder, "decode", staticmethod(lambda audio: ("pcm", audio)))
    assert Recogniser.decode(FakeRecogniser(), b"wav") == ("pcm", b"wav")


def test_what_a_decoder_cannot_read_is_refused_and_says_why(monkeypatch):
    monkeypatch.setattr(PcmDecoder, "decode", staticmethod(lambda audio: 1 / 0))
    with pytest.raises(RequestError, match="not audio this server can decode: division by zero"):
        Recogniser.decode(FakeRecogniser(), b"wav")


def test_a_package_that_is_missing_is_not_the_recording_s_fault(monkeypatch):
    def decode(audio):
        raise ModuleNotFoundError("No module named 'av'")

    monkeypatch.setattr(PcmDecoder, "decode", staticmethod(decode))
    with pytest.raises(ModuleNotFoundError):
        Recogniser.decode(FakeRecogniser(), b"wav")
