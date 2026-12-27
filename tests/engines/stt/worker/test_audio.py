"""``PcmDecoder`` on a real 16 kHz clip where PyAV and numpy are installed, and faster-whisper's
``av.open(..., metadata_errors=...)`` on a PyAV that dropped the keyword (``PyAvCompat``)."""

from __future__ import annotations

import io
import struct
import types
import wave

import pytest

from omnia_infer.engines.stt.worker.audio import (
    SAMPLE_RATE,
    PcmDecoder,
    PyAvCompat,
    SilenceSplitter,
)
from omnia_infer.engines.worker.server import RequestError


class TestPyAvCompat:
    def test_metadata_errors_is_dropped_only_when_pyav_refuses_it(self):
        calls = []

        def strict_open(*args, **kwargs):
            calls.append(kwargs)
            if "metadata_errors" in kwargs:
                raise TypeError("open() got an unexpected keyword argument 'metadata_errors'")
            return "container"

        av = types.SimpleNamespace(open=strict_open)
        PyAvCompat.patch(av)
        PyAvCompat.patch(av)  # idempotent
        assert av.open("a.wav", metadata_errors="ignore") == "container"
        assert calls == [{"metadata_errors": "ignore"}, {}]

    def test_another_type_error_propagates(self):
        def broken(*args, **kwargs):
            raise TypeError("something else")

        av = types.SimpleNamespace(open=broken)
        PyAvCompat.patch(av)
        with pytest.raises(TypeError, match="something else"):
            av.open("a.wav", metadata_errors="ignore")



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


class TestSilenceSplitter:
    def test_a_short_take_is_one_piece(self):
        numpy = pytest.importorskip("numpy")
        samples = numpy.ones(SAMPLE_RATE * 3, numpy.float32)
        assert [(o, len(p)) for o, p in SilenceSplitter(10).pieces(samples)] == [
            (0, SAMPLE_RATE * 3)]

    def test_an_empty_take_is_one_empty_piece(self):
        numpy = pytest.importorskip("numpy")
        assert [len(p) for _, p in SilenceSplitter(10).pieces(numpy.zeros(0))] == [0]

    def test_a_long_take_is_cut_at_its_quietest_moment_before_the_limit(self):
        numpy = pytest.importorskip("numpy")
        samples = numpy.ones(SAMPLE_RATE * 25, numpy.float32)
        quiet = int(SAMPLE_RATE * 8.5)
        samples[quiet:quiet + 320] = 0.0  # 20 ms of silence, 1.5 s before the 10 s limit

        pieces = list(SilenceSplitter(10, search_seconds=5).pieces(samples))

        assert pieces[0][0] == 0 and quiet <= len(pieces[0][1]) <= quiet + 320
        assert all(len(p) <= SAMPLE_RATE * 10 for _, p in pieces)
        assert sum(len(p) for _, p in pieces) == len(samples)
        assert [o for o, _ in pieces] == [0, len(pieces[0][1]),
                                          len(pieces[0][1]) + len(pieces[1][1])]

    def test_the_limit_must_be_positive(self):
        with pytest.raises(ValueError, match="max_seconds"):
            SilenceSplitter(0)
