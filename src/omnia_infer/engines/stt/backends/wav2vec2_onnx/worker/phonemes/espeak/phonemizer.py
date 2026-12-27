"""espeak-ng through ctypes: the reference phonemes in the alphabet the lv-60 recogniser was
trained on (D46).

The library and its data come from ``espeakng-loader`` in the engine's own venv (the same pin as
Kokoro's). espeak-ng is GPL-3.0-or-later: it is loaded at run time in the worker's own process,
from a venv the user installs; omnia-infer ships no part of it and imports no GPL Python code
(phonemizer is GPL, so this adapter is our own). ``espeak_TextToPhonemes`` is asked for IPA with
a space between phonemes, one word at a time, so each word keeps its own phonemes; a stress mark
stays on the vowel it marks (``ˈɜː``).
"""

from __future__ import annotations

import ctypes
import threading
from pathlib import Path
from typing import Any, Mapping, Optional

from omnia_infer.engines.stt.backends.wav2vec2_onnx.worker.phonemes.base import Phonemizer

#: ``espeak_Initialize``'s output mode: synchronous, no sound device.
AUDIO_OUTPUT_SYNCHRONOUS = 0x02
#: ``espeak_TextToPhonemes``'s text mode: UTF-8.
CHARS_UTF8 = 1
#: Its phoneme mode: IPA (bit 1), a space between phonemes (bits 8-23).
PHONEMES_IPA_SPACED = 0x02 | (ord(" ") << 8)


class EspeakPhonemizer(Phonemizer):
    """espeak-ng's IPA, one word at a time; a language's voice from ``voices`` (``en`` ->
    ``en-us`` unless it says otherwise), else the language's code itself."""

    inventory = "espeak-ipa"
    DEFAULT_VOICES: Mapping[str, str] = {"en": "en-us"}

    def __init__(self, voices: Optional[Mapping[str, str]] = None) -> None:
        self.voices = {**self.DEFAULT_VOICES, **dict(voices or {})}
        self._lib: Any = None
        self._voice = ""
        self._error = ""
        self._lock = threading.Lock()

    def available(self) -> bool:
        return self._library() is not None

    @property
    def error(self) -> str:
        """Why the library could not be used ("" when it could, or was not tried yet)."""
        return self._error

    def _library(self) -> Any:
        """The initialised library, loaded once; None when it cannot be (``error`` says why)."""
        if self._lib is not None or self._error:
            return self._lib
        try:
            import espeakng_loader

            from omnia_infer.engines.worker.assets.espeak import EspeakDataPath

            lib = ctypes.cdll.LoadLibrary(espeakng_loader.get_library_path())
            lib.espeak_Initialize.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p,
                                              ctypes.c_int]
            lib.espeak_SetVoiceByName.argtypes = [ctypes.c_char_p]
            lib.espeak_TextToPhonemes.restype = ctypes.c_char_p
            lib.espeak_TextToPhonemes.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_int,
                                                  ctypes.c_int]
            data = EspeakDataPath().short(Path(espeakng_loader.get_data_path()))
            if lib.espeak_Initialize(AUDIO_OUTPUT_SYNCHRONOUS, 0, str(data).encode(), 0) <= 0:
                raise OSError("espeak_Initialize failed")
        except Exception as exc:  # noqa: BLE001 - any failure means "use the fallback"
            self._error = f"{type(exc).__name__}: {exc}"
            return None
        self._lib = lib
        return lib

    def word(self, word: str, language: str) -> tuple[str, ...]:
        lib = self._library()
        if lib is None or not word:
            return ()
        language = (language or "en").lower()
        voice = self.voices.get(language) or self.voices.get(language.split("-")[0]) or language
        with self._lock:
            if voice != self._voice:
                if lib.espeak_SetVoiceByName(voice.encode()) != 0:
                    voice = self.voices["en"]
                    lib.espeak_SetVoiceByName(voice.encode())
                self._voice = voice
            text = ctypes.c_char_p(word.encode("utf-8"))
            pointer = ctypes.pointer(text)
            parts = []
            while text.value:
                before = text.value
                out = lib.espeak_TextToPhonemes(pointer, CHARS_UTF8, PHONEMES_IPA_SPACED)
                if not out:
                    break
                parts.append(out.decode("utf-8", "replace"))
                if text.value == before:  # a library that did not move the pointer on
                    break
        return tuple(" ".join(parts).split())
