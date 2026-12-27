"""Each speech engine's own class behind the front all of them have: what a request asks reaches the
package that speaks, and its samples come back. The packages are stood in for at their border."""

from __future__ import annotations

import io
import json
import sys
import types
import wave
from pathlib import Path

import numpy
import pytest

from omnia_infer.engines.registry import ENGINES
from omnia_infer.engines.tts.backends.kokoro.worker.synthesizer import KokoroSynthesizer
from omnia_infer.engines.worker.assets.pinned_files import PinnedFiles
from omnia_infer.engines.worker.run import worker_class
from omnia_infer.engines.worker.server import RequestError

#: Two samples, as the packages give them: as numbers from -1 to 1, or as 16-bit integers.
SAMPLES, INTEGERS = numpy.array([0.5, -0.5], "float32"), b"\xff\x3f\x01\xc0"


def _piper(install, folder: Path, said: list) -> None:
    class PiperVoice:
        config = types.SimpleNamespace(sample_rate=16000, length_scale=1.2)

        @classmethod
        def load(cls, path, espeak_data_dir):
            assert Path(path) == folder / "x.onnx"
            return cls()

        def synthesize(self, text, syn_config=None):
            said.append((text, None, getattr(syn_config, "length_scale", 1.2)))
            for at in (0, 2):  # in two pieces
                yield types.SimpleNamespace(audio_int16_bytes=INTEGERS[at:at + 2])

    (folder / "x.onnx").write_bytes(b"onnx")
    (folder / "espeak").mkdir()
    install("piper", PiperVoice=PiperVoice)
    install("piper.config", SynthesisConfig=lambda **kw: types.SimpleNamespace(**kw))
    install("piper.phonemize_espeak", ESPEAK_DATA_DIR=folder / "espeak")


def _kokoro(install, _folder: Path, said: list) -> None:
    class KModel:
        def __init__(self, **files):
            pass

        def to(self, device):
            self.device = device
            return self

        def eval(self):
            return self

    class KPipeline:
        def __init__(self, lang_code, **_kw):
            self.accent = lang_code

        def __call__(self, text, voice, speed, model):
            said.append((text, (Path(voice).name, self.accent, model.device), speed))
            tensor = types.SimpleNamespace(numpy=lambda: SAMPLES)
            tensor.detach = tensor.cpu = lambda: tensor
            yield types.SimpleNamespace(audio=None)
            yield types.SimpleNamespace(audio=tensor)

    install("kokoro", KModel=KModel, KPipeline=KPipeline)
    install("torch", cuda=types.SimpleNamespace(is_available=lambda: True),
            backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)))


def _viet_tts(install, folder: Path, said: list) -> None:
    class TTS:
        def __init__(self, model_dir):
            assert Path(model_dir) == folder

        def tts(self, text, voice, speed):
            said.append((text, voice, speed))
            return SAMPLES

    install("viettts")
    install("viettts.tts", TTS=TTS)


#: Engine -> its package, and what the package hears of "Hello" with no voice named, then with a
#: voice of its own at one and a half times the pace; the rate of what comes back.
PACKAGES = {
    "piper": (_piper, "piper-x", "any", [("Hello", None, 1.2),
                                         ("Hello", None, pytest.approx(0.8))], 16000),
    "kokoro": (_kokoro, "kokoro-82m", "bf_emma", [
        ("Hello", ("af_heart.pt", "a", "cuda"), 1.0),
        ("Hello", ("bf_emma.pt", "b", "cuda"), 1.5)], 24000),
    "viet_tts": (_viet_tts, "viet-tts", "cdteam", [("Hello", "nu-nhe-nhang", 1.0),
                                                   ("Hello", "cdteam", 1.5)], 24000)}


def test_every_speech_engine_is_here():
    assert set(PACKAGES) == {name for name, e in ENGINES.items() if e.kind.value == "tts"}


@pytest.fixture
def front(request, tmp_path, monkeypatch):
    """``(front, what its package was asked)`` of one engine, loaded."""
    stand_in, model_id, *_ = PACKAGES[request.param]
    said: list = []

    def install(name: str, **holds) -> None:
        module = types.ModuleType(name)
        module.__dict__.update(holds)
        monkeypatch.setitem(sys.modules, name, module)

    stand_in(install, tmp_path, said)
    monkeypatch.setattr(PinnedFiles, "verify", lambda files, pins: None)
    monkeypatch.setattr(KokoroSynthesizer, "shorten_espeak_data", staticmethod(lambda: None))
    worker = worker_class(ENGINES.get(request.param).worker_path())(model_id, tmp_path)
    assert not worker.front().ready()
    worker.load()
    assert worker.front().ready()
    return worker.front(), said


def _ask(front, **asked) -> tuple[int, bytes, str]:
    return front.handle("POST", "/v1/audio/speech", {}, json.dumps(asked).encode())


@pytest.mark.parametrize("front, name", [(n, n) for n in PACKAGES], indirect=["front"])
def test_a_request_reaches_the_engine_s_own_package_and_comes_back_as_sound(front, name):
    speaking, said = front
    _, _, voice, heard, rate = PACKAGES[name]

    status, sound, kind = _ask(speaking, input="Hello", response_format="wav")
    assert (status, kind) == (200, "audio/wav")
    with wave.open(io.BytesIO(sound)) as clip:
        assert (clip.getframerate(), clip.getnchannels(), clip.getsampwidth()) == (rate, 1, 2)
        assert clip.readframes(2) == INTEGERS

    asked = {"input": "Hello", "voice": voice, "speed": 1.5, "response_format": "pcm"}
    assert _ask(speaking, **asked) == (200, INTEGERS, "audio/pcm")
    assert said == heard


@pytest.mark.parametrize("front", ["kokoro"], indirect=True)
def test_a_voice_the_model_does_not_have_is_refused(front):
    with pytest.raises(RequestError, match="unknown Kokoro voice 'nobody'"):
        _ask(front[0], input="Hello", voice="nobody")
