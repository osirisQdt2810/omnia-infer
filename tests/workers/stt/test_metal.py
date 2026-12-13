"""``MlxRecogniser`` against a fake ``mlx_whisper``/``mlx.core``/``numpy`` (no MLX on CI), and
``PcmDecoder`` on a real 16 kHz clip where PyAV and numpy are installed."""

from __future__ import annotations

import io
import struct
import sys
import types
import wave

import pytest

from omnia_infer.workers.stt import MlxRecogniser, PcmDecoder, RecognisedSegment, RequestError
from omnia_infer.workers.stt.whisper import SAMPLE_RATE, RecognitionRequest

MIB = 1024 * 1024


def _request(**overrides) -> RecognitionRequest:
    fields = {"language": None, "initial_prompt": None, "word_timestamps": False,
              "temperature": None, "vad": True}
    return RecognitionRequest(**{**fields, **overrides})


class _FakeMlx:
    """The fake ``mlx.core``, ``mlx_whisper`` (with ``timing``) and ``numpy`` in ``sys.modules``."""

    def __init__(self, monkeypatch, result: dict) -> None:
        self.calls: list[tuple[str, object]] = []
        core = types.ModuleType("mlx.core")
        core.set_cache_limit = lambda limit: self.calls.append(("cache_limit", limit))
        core.get_peak_memory = lambda: 1234 * MIB
        mlx = types.ModuleType("mlx")
        mlx.core = core
        timing = types.ModuleType("mlx_whisper.timing")
        timing.dtw = lambda matrix: self.calls.append(("dtw", matrix))
        whisper = types.ModuleType("mlx_whisper")
        whisper.timing = timing

        def transcribe(audio, **kwargs):
            self.calls.append(("transcribe", (len(audio), kwargs)))
            return result

        whisper.transcribe = transcribe
        numpy = types.ModuleType("numpy")
        numpy.float32 = "float32"
        numpy.zeros = lambda shape, dtype=None: (
            [0.0] * shape if isinstance(shape, int) else ("zeros", shape, dtype))
        for name, module in (("mlx", mlx), ("mlx.core", core), ("mlx_whisper", whisper),
                             ("mlx_whisper.timing", timing), ("numpy", numpy)):
            monkeypatch.setitem(sys.modules, name, module)


class TestKwargs:
    def test_no_beam_size_and_no_vad_and_no_conditioning(self):
        options = MlxRecogniser("/models/stt/whisper-medium/mlx").kwargs(
            _request(language="en", initial_prompt="Anki"))

        assert options == {"path_or_hf_repo": "/models/stt/whisper-medium/mlx", "verbose": None,
                           "language": "en", "initial_prompt": "Anki",
                           "word_timestamps": False, "condition_on_previous_text": False}

    def test_words_skip_hallucinated_silence_and_a_temperature_is_passed_on(self):
        options = MlxRecogniser("m").kwargs(_request(word_timestamps=True, temperature=0.2))

        assert options["hallucination_silence_threshold"] == 2.0
        assert options["temperature"] == 0.2
        assert "beam_size" not in options and "vad_filter" not in options


class TestRecognise:
    def test_openai_whisper_s_dicts_become_segments_and_the_duration_is_the_samples(
            self, monkeypatch):
        rows = [{"id": 0, "seek": 0, "start": 0.0, "end": 1.2, "text": " Paris.",
                 "tokens": [1, 2], "temperature": 0.0, "avg_logprob": -0.2,
                 "compression_ratio": 0.8, "no_speech_prob": 0.01}]
        fake = _FakeMlx(monkeypatch, {"text": " Paris.", "segments": rows, "language": "fr"})

        segments, info = MlxRecogniser("m").recognise([0.0] * (SAMPLE_RATE * 2), _request())

        assert segments == [RecognisedSegment.from_dict(rows[0])]
        assert (info.language, info.duration) == ("fr", 2.0)
        assert fake.calls[0][1][0] == SAMPLE_RATE * 2

    def test_no_segments_is_an_empty_transcript(self, monkeypatch):
        _FakeMlx(monkeypatch, {"text": "", "segments": [], "language": "en"})

        segments, info = MlxRecogniser("m").recognise([0.0], _request())

        assert (segments, info.language) == ([], "en")


class TestLoad:
    def test_the_cache_is_capped_then_it_warms_up_on_silence_with_words(self, monkeypatch):
        fake = _FakeMlx(monkeypatch, {"text": "", "segments": [], "language": "en"})
        recogniser = MlxRecogniser("/m", cache_limit_mib=128)
        assert not recogniser.loaded

        recogniser.load()

        assert recogniser.loaded
        assert fake.calls[0] == ("cache_limit", 128 * MIB)
        name, (samples, kwargs) = fake.calls[1]
        assert (name, samples, kwargs["word_timestamps"], kwargs["path_or_hf_repo"]) == (
            "transcribe", SAMPLE_RATE, True, "/m")
        assert fake.calls[2] == ("dtw", ("zeros", (2, 2), "float32"))
        assert recogniser.describe() == "metal, peak 1234 MiB, greedy decoding"


class TestPcmDecoder:
    @staticmethod
    def _wav(samples: list[int], rate: int = SAMPLE_RATE) -> bytes:
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as clip:
            clip.setnchannels(1)
            clip.setsampwidth(2)
            clip.setframerate(rate)
            clip.writeframes(struct.pack(f"<{len(samples)}h", *samples))
        return buffer.getvalue()

    def test_a_16_khz_clip_decodes_to_float_samples(self):
        pytest.importorskip("av")
        numpy = pytest.importorskip("numpy")
        samples = [0, 16384, -16384, 32767] * 4000

        decoded = PcmDecoder.decode(self._wav(samples))

        assert decoded.dtype == numpy.float32
        assert len(decoded) == len(samples)
        assert decoded[:4].tolist() == pytest.approx([0.0, 0.5, -0.5, 32767 / 32768])

    def test_bytes_that_are_not_audio_are_refused(self):
        pytest.importorskip("av")
        pytest.importorskip("numpy")
        with pytest.raises(RequestError, match="decode"):
            PcmDecoder.decode(b"not audio at all")
