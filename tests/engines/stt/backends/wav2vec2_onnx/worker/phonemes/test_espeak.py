"""``EspeakPhonemizer`` against a fake library: IPA per word, the voice per language, and a
library that will not load."""

from __future__ import annotations

import ctypes
import sys
import types

import pytest

from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.phonemes import EspeakPhonemizer


class _FakeLib:
    """``espeak_TextToPhonemes`` answering ``table[word]`` once, then ending the text."""

    def __init__(self, table, bad_voices=()):
        self.table, self.bad_voices = table, set(bad_voices)
        self.voices: list[bytes] = []
        self.espeak_Initialize = types.SimpleNamespace(argtypes=None)
        self.espeak_SetVoiceByName = types.SimpleNamespace(argtypes=None)
        self.espeak_TextToPhonemes = types.SimpleNamespace(argtypes=None, restype=None)

    def set_voice(self, name):
        self.voices.append(name)
        return 1 if name.decode() in self.bad_voices else 0

    def to_phonemes(self, pointer, _mode, _phonemes):
        word = pointer.contents.value.decode()
        pointer.contents.value = None
        return self.table.get(word, "").encode()


def _phonemizer(monkeypatch, lib, voices=None):
    g2p = EspeakPhonemizer(voices)
    lib.espeak_SetVoiceByName = lib.set_voice
    lib.espeak_TextToPhonemes = lib.to_phonemes
    g2p._lib = lib  # loaded: the ctypes path is the fake's
    return g2p


def test_a_word_is_its_spaced_ipa(monkeypatch):
    lib = _FakeLib({"surf": "s ˈɜː f", "serve": "s ˈɜː v"})
    g2p = _phonemizer(monkeypatch, lib)

    assert g2p.word("surf", "en") == ("s", "ˈɜː", "f")
    assert g2p.word("serve", "en-US") == ("s", "ˈɜː", "v")
    assert lib.voices == [b"en-us"]  # set once, kept while the language stays
    assert g2p.inventory == "espeak-ipa" and g2p.available()


def test_a_library_that_does_not_move_the_text_on_ends_the_word(monkeypatch):
    lib = _FakeLib({"surf": "s ˈɜː f"})
    lib.to_phonemes = lambda pointer, _mode, _phonemes: b"s"  # never advances the pointer
    g2p = _phonemizer(monkeypatch, lib)

    assert g2p.word("surf", "en") == ("s",)


def test_a_language_takes_its_voice_and_an_unknown_one_falls_back_to_english(monkeypatch):
    lib = _FakeLib({"chat": "ʃ a"}, bad_voices=["xx"])
    g2p = _phonemizer(monkeypatch, lib, voices={"fr": "fr-fr"})

    g2p.word("chat", "fr")
    g2p.word("chat", "xx")
    assert lib.voices == [b"fr-fr", b"xx", b"en-us"]


def test_a_library_that_will_not_load_is_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "espeakng_loader", types.SimpleNamespace(
        get_library_path=lambda: "/nowhere/libespeak-ng.dylib", get_data_path=lambda: "/x"))
    monkeypatch.setattr(ctypes.cdll, "LoadLibrary", lambda path: (_ for _ in ()).throw(
        OSError("not found")))
    g2p = EspeakPhonemizer()

    assert not g2p.available()
    assert "not found" in g2p.error
    assert g2p.word("surf", "en") == ()


@pytest.mark.skipif(sys.platform != "darwin", reason="the real library is tried where it is")
def test_the_real_library_where_it_is_installed():
    pytest.importorskip("espeakng_loader")
    assert EspeakPhonemizer().word("serve", "en")[-1] == "v"
