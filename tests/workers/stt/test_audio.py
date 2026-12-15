"""``PcmDecoder`` on a real 16 kHz clip where PyAV and numpy are installed, and faster-whisper's
``av.open(..., metadata_errors=...)`` on a PyAV that dropped the keyword (``PyAvCompat``)."""

from __future__ import annotations

import io
import struct
import types
import wave

import pytest

from omnia_infer.workers.stt import PcmDecoder, PyAvCompat, RequestError
from omnia_infer.workers.stt.transcription import SAMPLE_RATE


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
