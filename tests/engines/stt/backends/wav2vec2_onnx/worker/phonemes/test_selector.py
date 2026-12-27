"""``PhonemizerSelector``: auto, espeak and cmudict, a broken espeak (the dictionary, with one
warning), and the choice read at run time."""

from __future__ import annotations

import pytest

from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.phonemes import (
    CmudictPhonemizer,
    EspeakPhonemizer,
    PhonemizerSelector,
)


@pytest.fixture
def espeak_works(monkeypatch):
    def set_to(works: bool):
        monkeypatch.setattr(EspeakPhonemizer, "available", lambda self: works)
        monkeypatch.setattr(EspeakPhonemizer, "error", property(lambda self: "no library"))
    return set_to


@pytest.mark.parametrize("choice", ["auto", "espeak"])
def test_espeak_when_it_loads(choice, espeak_works, tmp_path):
    espeak_works(True)
    assert isinstance(PhonemizerSelector(choice, tmp_path).select(), EspeakPhonemizer)


@pytest.mark.parametrize("choice, said", [("auto", ""), ("espeak", "OMNIA_INFER_G2P=espeak")])
def test_the_dictionary_with_one_warning_when_espeak_will_not_load(choice, said, espeak_works,
                                                                 tmp_path, capsys):
    espeak_works(False)
    chosen = PhonemizerSelector(choice, tmp_path).select()

    assert isinstance(chosen, CmudictPhonemizer)
    assert chosen.path == tmp_path / "cmudict.dict"
    err = capsys.readouterr().err
    assert err.count("espeak-ng cannot be used") == 1 and "no library" in err and said in err


def test_cmudict_is_forced_without_trying_espeak(monkeypatch, tmp_path):
    monkeypatch.setattr(EspeakPhonemizer, "available",
                        lambda self: pytest.fail("espeak was tried"))
    assert isinstance(PhonemizerSelector("cmudict", tmp_path).select(), CmudictPhonemizer)


def test_an_unknown_choice_is_auto(espeak_works, tmp_path):
    espeak_works(True)
    assert PhonemizerSelector("nope", tmp_path).choice == "auto"


def test_the_voices_reach_espeak(espeak_works, tmp_path):
    espeak_works(True)
    chosen = PhonemizerSelector("auto", tmp_path, {"en": "en-gb"}).select()
    assert chosen.voices["en"] == "en-gb"
